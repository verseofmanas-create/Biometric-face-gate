import base64
import csv
import datetime
from email.message import EmailMessage
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import smtplib
import shutil
import ssl
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from cryptography.fernet import Fernet, InvalidToken
from data_protection import (
    email_lookup_hash,
    encrypt_face_photo,
    name_lookup_hash,
    roll_number_lookup_hash,
)
from sqlalchemy import or_
from sqlalchemy.exc import SQLAlchemyError
from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename
from werkzeug.middleware.proxy_fix import ProxyFix

from models import (
    Attendance,
    DATA_DIR,
    FACIAL_DATA_DIR,
    User,
    UserDb,
    close_user_session,
    get_main_session,
    get_user_session,
    init_db,
    make_user_engine,
)


app = Flask(__name__)
is_production = os.environ.get("FACE_GATE_ENV", "").lower() == "production"
secret_key = os.environ.get("FACE_GATE_SECRET")
if is_production and not secret_key:
    raise RuntimeError("Set FACE_GATE_SECRET to a unique random value in production.")
app.secret_key = secret_key or secrets.token_hex(32)
app.config.update(
    MAX_CONTENT_LENGTH=5 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=is_production,
    TEMPLATES_AUTO_RELOAD=not is_production,
)
if is_production:
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = Path(
    os.environ.get("FACE_GATE_MODEL_FILE", BASE_DIR / "eigenface_model.npz")
).expanduser().resolve()
IMAGE_SIZE = (64, 64)
SUPPORTED_IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}

init_db()


def create_template_cipher():
    if is_production:
        template_key = os.environ.get("FACE_TEMPLATE_KEY")
        if not template_key:
            raise RuntimeError("Set FACE_TEMPLATE_KEY to a Fernet key in production.")
        return Fernet(template_key.encode("ascii"))

    key_directory = Path(
        os.environ.get("LOCALAPPDATA", str(Path.home() / ".face-gate"))
    ) / "FaceGate"
    key_directory.mkdir(parents=True, exist_ok=True)
    key_path = key_directory / "face-template.key"
    legacy_key_path = BASE_DIR / "instance" / ".face-template.key"
    if not key_path.exists() and legacy_key_path.exists():
        os.replace(legacy_key_path, key_path)
    if not key_path.exists():
        try:
            with key_path.open("xb") as key_file:
                key_file.write(Fernet.generate_key())
        except FileExistsError:
            pass
    if os.name != "nt":
        key_path.chmod(0o600)
    return Fernet(key_path.read_bytes().strip())


TEMPLATE_CIPHER = create_template_cipher()


def encrypt_face_template(weights):
    payload = json.dumps(np.asarray(weights, dtype=np.float32).tolist()).encode("utf-8")
    return "f1:" + TEMPLATE_CIPHER.encrypt(payload).decode("ascii")


def safe_csv_cell(value):
    text = str(value)
    if text.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + text
    return text


def decrypt_face_template(value):
    is_legacy = not value.startswith("f1:")
    payload = (
        TEMPLATE_CIPHER.decrypt(value[3:].encode("ascii"))
        if not is_legacy
        else value.encode("utf-8")
    )
    weights = np.asarray(json.loads(payload), dtype=np.float32)
    if weights.ndim != 1 or not np.isfinite(weights).all():
        raise ValueError("Stored face template is invalid.")
    return weights, is_legacy


def migrate_legacy_main_templates():
    db_session = get_main_session()
    try:
        users = db_session.query(User).filter(User.face_weights_json.isnot(None)).all()
        for user in users:
            if user.face_weights_json.startswith("f1:"):
                continue
            try:
                weights, _ = decrypt_face_template(user.face_weights_json)
            except (InvalidToken, json.JSONDecodeError, TypeError, ValueError) as error:
                raise RuntimeError(
                    f"Cannot safely migrate the saved face template for user {user.id}."
                ) from error
            user.face_weights_json = encrypt_face_template(weights)
        db_session.commit()
    finally:
        db_session.close()


migrate_legacy_main_templates()


@app.context_processor
def inject_csrf_token():
    def get_csrf_token():
        token = session.get("_csrf_token")
        if token is None:
            token = secrets.token_urlsafe(32)
            session["_csrf_token"] = token
        return token

    return {"csrf_token": get_csrf_token}


@app.before_request
def protect_state_changes():
    session.pop("username", None)
    if request.method not in {"POST", "PUT", "PATCH", "DELETE"}:
        return None
    expected = session.get("_csrf_token", "")
    supplied = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token", "")
    if not expected or not supplied or not hmac.compare_digest(expected, supplied):
        return jsonify({"status": "error", "error": "Invalid or missing CSRF token."}), 400
    return None


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(self), microphone=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "media-src 'self' blob:; connect-src 'self'; object-src 'none'; "
        "base-uri 'self'; frame-ancestors 'none'; form-action 'self'"
    )
    if request.endpoint != "static":
        response.headers["Cache-Control"] = "no-store"
    if request.is_secure:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


@app.errorhandler(413)
def request_entity_too_large(_error):
    return jsonify({
        "status": "error",
        "error": "Uploaded request exceeds the 5 MB limit.",
    }), 413


def is_password_strong(password):
    return (
        len(password) >= 8
        and re.search(r"[A-Z]", password)
        and re.search(r"[a-z]", password)
        and re.search(r"[0-9]", password)
        and re.search(r"[^A-Za-z0-9]", password)
    )


def require_admin():
    user = get_authenticated_user()
    if not user or user.role != "admin":
        abort(403)
    session["role"] = user.role


def get_authenticated_user():
    user_id = session.get("user_id")
    if user_id is None:
        return None

    main_session = get_main_session()
    try:
        user = main_session.query(User).filter_by(id=user_id).first()
        if user:
            return user
    finally:
        main_session.close()

    session.clear()
    return None


def decode_image(image_b64=None, uploaded=None):
    uploaded = uploaded or request.files.get("image")
    if uploaded:
        data = uploaded.read()
    else:
        if not image_b64:
            json_data = request.get_json(silent=True) or {}
            image_b64 = json_data.get("image")
        if not isinstance(image_b64, str) or not image_b64:
            return None
        if "," in image_b64:
            image_b64 = image_b64.split(",", 1)[1]
        try:
            data = base64.b64decode(image_b64, validate=True)
        except (ValueError, TypeError):
            return None

    if not data:
        return None
    try:
        with Image.open(io.BytesIO(data)) as decoded:
            width, height = decoded.size
            if width < 64 or height < 64 or width > 4096 or height > 4096:
                return None
            if width * height > 12_000_000:
                return None
            decoded.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return None

    try:
        return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def student_face_directory(user_id):
    return FACIAL_DATA_DIR / f"student_{user_id}"


def save_student_face_photos(user_id, photo_payloads):
    if not photo_payloads:
        raise ValueError("No enrollment photos were provided.")

    FACIAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    target_directory = student_face_directory(user_id)
    if target_directory.is_symlink():
        raise RuntimeError("The student's face-data path is not a safe directory.")
    if target_directory.exists():
        raise RuntimeError("The student's face-data folder already exists.")

    with tempfile.TemporaryDirectory(
        prefix=f".student_{user_id}-",
        dir=FACIAL_DATA_DIR,
    ) as temporary_directory:
        staging_directory = Path(temporary_directory)
        for index, payload in enumerate(photo_payloads, start=1):
            image = decode_image(uploaded=io.BytesIO(payload))
            if image is None:
                raise ValueError("An enrollment photo could not be decoded.")
            encoded_ok, encoded_image = cv2.imencode(
                ".jpg",
                image,
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )
            if not encoded_ok:
                raise RuntimeError("An enrollment photo could not be saved.")
            (staging_directory / f"enrollment_{index}.jpg.enc").write_bytes(
                encrypt_face_photo(encoded_image.tobytes())
            )

        if target_directory.exists() or target_directory.is_symlink():
            raise RuntimeError("The student's face-data path already exists.")
        os.rename(staging_directory, target_directory)


def delete_student_face_photos(user_id):
    directory = student_face_directory(user_id)
    if directory.is_symlink() or directory.is_file():
        directory.unlink()
    elif directory.is_dir():
        shutil.rmtree(directory)


def load_face_model():
    if not MODEL_FILE.is_file():
        raise RuntimeError("Face model is unavailable. An administrator must train it first.")

    try:
        with np.load(MODEL_FILE, allow_pickle=False) as model:
            mean_face = np.asarray(model["mean_face"], dtype=np.float32)
            components = np.asarray(model["components"], dtype=np.float32)
            threshold = float(model["threshold"].item())
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        raise RuntimeError("Face model is invalid. An administrator must retrain it.") from error

    if (
        mean_face.shape != (IMAGE_SIZE[0] * IMAGE_SIZE[1],)
        or components.ndim != 2
        or components.shape[0] != mean_face.size
        or components.shape[1] == 0
        or not np.isfinite(mean_face).all()
        or not np.isfinite(components).all()
        or not np.isfinite(threshold)
        or not 0.0 <= threshold <= 1.0
    ):
        raise RuntimeError("Face model is invalid. An administrator must retrain it.")
    return mean_face, components, threshold


def project_face(image_b64=None, uploaded=None):
    image = decode_image(image_b64, uploaded=uploaded)
    if image is None:
        raise ValueError("Image could not be decoded.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face = cv2.resize(gray, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    face = cv2.equalizeHist(face)
    vector = face.astype(np.float32).reshape(-1) / 255.0
    mean_face, components, _ = load_face_model()
    embedding = components.T @ (vector - mean_face)
    norm = np.linalg.norm(embedding)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Could not produce a valid face template from this image.")
    return embedding / max(float(norm), 1e-12)


def get_similarity_threshold():
    return load_face_model()[2]


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html")

    def registration_response(status, message, user_id=None):
        if request.accept_mimetypes.accept_html > request.accept_mimetypes.accept_json:
            if status == "registered":
                session.clear()
                session["user_id"] = user_id
                session["role"] = "student"
                session["face_verified"] = False
                flash(message, "success")
                return redirect(url_for("verify_face"))
            category = "success" if status == "registered" else "error"
            flash(message, category)
            return redirect(url_for("register"))
        return jsonify({"status": status, "msg": message}), (
            400 if status == "error" else 200
        )

    name = request.form.get("name", "").strip()
    roll_number = request.form.get("roll_number", "").strip().upper()
    branch_choice = request.form.get("branch", "").strip()
    other_branch = request.form.get("other_branch", "").strip()
    academic_year = request.form.get("academic_year", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    email_index = email_lookup_hash(email)
    roll_index = roll_number_lookup_hash(roll_number)
    allowed_branches = {
        "AIAGAI",
        "AIDE",
        "AIML",
        "CSE",
        "CSE (Data Science)",
        "Full Stack",
        "QE",
        "GAI",
        "CSE (AI & ML)",
        "IT",
        "ECE",
        "EEE",
        "Mechanical",
        "Civil",
        "Other",
    }
    allowed_years = {"1st year", "2nd year", "3rd year", "4th year"}

    if not all((name, roll_number, branch_choice, academic_year, email, password)):
        return registration_response("error", "All fields are required.")
    if len(name) > 120 or len(email) > 120 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return registration_response("error", "Enter a valid name and email address.")
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9./_-]{0,49}", roll_number):
        return registration_response(
            "error",
            "Enter a valid roll number using letters, numbers, dots, slashes, dashes, or underscores.",
        )
    if branch_choice not in allowed_branches or academic_year not in allowed_years:
        return registration_response("error", "Choose a valid branch and year.")
    branch = other_branch if branch_choice == "Other" and other_branch else branch_choice
    if len(branch) > 80:
        return registration_response("error", "Branch must be 80 characters or fewer.")
    if not is_password_strong(password):
        return registration_response(
            "error",
            "Password must be at least 8 characters and include uppercase, "
            "lowercase, digit, and special characters.",
        )
    if request.form.get("biometric_consent") != "yes":
        return registration_response(
            "error",
            "Consent is required before storing face photos for verification.",
        )

    main_session = get_main_session()
    try:
        if main_session.query(User).filter_by(email_lookup_hash=email_index).first():
            return registration_response("error", "Email already registered.")
        if main_session.query(User).filter_by(roll_number_lookup_hash=roll_index).first():
            return registration_response("error", "Roll number already registered.")

        consented_at = utcnow()
        user = User(
            name=name,
            email=email,
            roll_number=roll_number,
            branch=branch,
            academic_year=academic_year,
            name_lookup_hash=name_lookup_hash(name),
            email_lookup_hash=email_index,
            roll_number_lookup_hash=roll_index,
            password_hash=generate_password_hash(password),
            face_weights_json=None,
            face_verified=False,
            role="student",
            biometric_consent_at=consented_at,
        )
        main_session.add(user)
        main_session.commit()

        make_user_engine(user.id)
        user_db_path = os.path.join("instance", f"user_{user.id}.db")
        user.user_db_path = user_db_path
        main_session.add(UserDb(user_id=user.id, db_path=user_db_path))
        main_session.commit()

        user_session = get_user_session(user.id)
        try:
            user_session.add(User(
                id=user.id,
                name=name,
                email=email,
                roll_number=roll_number,
                branch=branch,
                academic_year=academic_year,
                name_lookup_hash=name_lookup_hash(name),
                email_lookup_hash=email_index,
                roll_number_lookup_hash=roll_index,
                password_hash="",
                face_weights_json=None,
                face_verified=False,
                role="student",
                biometric_consent_at=consented_at,
                user_db_path=user_db_path,
            ))
            user_session.commit()
        finally:
            close_user_session(user_session)
    finally:
        main_session.close()

    return registration_response(
        "registered",
        "Account created. If Google Password Manager is enabled in your browser, "
        "it may offer to save your email and password.",
        user_id=user.id,
    )


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    username = (
        request.form.get("email")
        or request.form.get("username")
        or ""
    ).strip().lower()
    password = request.form.get("password", "")
    email_index = email_lookup_hash(username)
    name_index = name_lookup_hash(username)

    main_session = get_main_session()
    try:
        user = main_session.query(User).filter(or_(
            User.email_lookup_hash == email_index,
            User.name_lookup_hash == name_index,
        )).first()
        if user:
            user_id = user.id
            password_hash = user.password_hash
            role = user.role
        else:
            user_id = None
            password_hash = None
            role = None
    finally:
        main_session.close()

    if user_id is not None and check_password_hash(password_hash, password):
        session.clear()
        session["user_id"] = user_id
        session["role"] = role
        session["face_verified"] = False
        return redirect(url_for("verify_face"))

    if request.mimetype in {"application/x-www-form-urlencoded", "multipart/form-data"}:
        flash("Invalid username or password. Please try again.", "invalid_login")
        return redirect(url_for("login"))
    return jsonify({"status": "error", "msg": "Invalid credentials"})


@app.route("/account/password", methods=["GET", "POST"])
def change_password():
    user = get_authenticated_user()
    if not user:
        return redirect(url_for("login"))
    if request.method == "GET":
        return render_template("change_password.html")

    current_password = request.form.get("current_password", "")
    new_password = request.form.get("new_password", "")
    confirmation = request.form.get("confirm_password", "")

    main_session = get_main_session()
    try:
        account = main_session.query(User).filter_by(id=user.id).first()
        if not account or not check_password_hash(account.password_hash, current_password):
            return render_template(
                "change_password.html",
                error="Current password is incorrect.",
            ), 400
        if not is_password_strong(new_password):
            return render_template(
                "change_password.html",
                error=(
                    "New password must be at least 8 characters and include "
                    "uppercase, lowercase, digit, and special characters."
                ),
            ), 400
        if new_password != confirmation:
            return render_template(
                "change_password.html",
                error="The new passwords do not match.",
            ), 400
        if check_password_hash(account.password_hash, new_password):
            return render_template(
                "change_password.html",
                error="Choose a password different from your current one.",
            ), 400

        account.password_hash = generate_password_hash(new_password)
        account.password_reset_token_hash = None
        account.password_reset_expires_at = None
        account.password_reset_requested_at = None
        main_session.commit()
    finally:
        main_session.close()

    session.clear()
    flash("Password changed. Sign in again with your new password.", "success")
    return redirect(url_for("login"))


def password_reset_token_digest(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def send_password_reset_email(recipient, reset_url):
    smtp_host = os.environ.get("FACE_GATE_SMTP_HOST", "").strip()
    smtp_username = os.environ.get("FACE_GATE_SMTP_USERNAME", "").strip()
    smtp_password = os.environ.get("FACE_GATE_SMTP_PASSWORD", "")
    sender = os.environ.get("FACE_GATE_SMTP_FROM", "").strip()
    public_url = os.environ.get("FACE_GATE_PUBLIC_URL", "").strip().rstrip("/")

    if not smtp_host or not sender or not public_url:
        raise RuntimeError(
            "Password reset requires FACE_GATE_SMTP_HOST, "
            "FACE_GATE_SMTP_FROM, and FACE_GATE_PUBLIC_URL."
        )
    if bool(smtp_username) != bool(smtp_password):
        raise RuntimeError(
            "Set both FACE_GATE_SMTP_USERNAME and FACE_GATE_SMTP_PASSWORD."
        )

    parsed_public_url = urlsplit(public_url)
    allowed_schemes = {"https"} if is_production else {"http", "https"}
    if (
        parsed_public_url.scheme not in allowed_schemes
        or not parsed_public_url.netloc
        or parsed_public_url.username
        or parsed_public_url.password
        or parsed_public_url.query
        or parsed_public_url.fragment
    ):
        raise RuntimeError("FACE_GATE_PUBLIC_URL must be a valid public web URL.")

    message = EmailMessage()
    message["Subject"] = "Reset your Biometric Face Gate password"
    message["From"] = sender
    message["To"] = recipient
    message.set_content(
        "A password reset was requested for your Biometric Face Gate account.\n\n"
        f"Use this link within 30 minutes:\n{reset_url}\n\n"
        "If you did not request this, you can ignore this email."
    )

    try:
        smtp_port = int(os.environ.get("FACE_GATE_SMTP_PORT", "587"))
    except ValueError as error:
        raise RuntimeError("FACE_GATE_SMTP_PORT must be a valid port number.") from error

    with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as smtp:
        smtp.ehlo()
        smtp.starttls(context=ssl.create_default_context())
        smtp.ehlo()
        if smtp_username:
            smtp.login(smtp_username, smtp_password)
        smtp.send_message(message)


def get_valid_password_reset_user(db_session, token):
    if not re.fullmatch(r"[A-Za-z0-9_-]{20,128}", token):
        return None

    token_hash = password_reset_token_digest(token)
    user = db_session.query(User).filter_by(
        password_reset_token_hash=token_hash,
    ).first()
    if (
        user is None
        or user.password_reset_expires_at is None
        or user.password_reset_expires_at <= utcnow()
    ):
        return None
    return user


@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "GET":
        return render_template("forgot_password.html")

    email = request.form.get("email", "").strip().lower()
    recipient = None
    reset_url = None
    token_hash = None
    now = utcnow()

    if re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        main_session = get_main_session()
        try:
            user = main_session.query(User).filter_by(
                email_lookup_hash=email_lookup_hash(email)
            ).first()
            cooldown = datetime.timedelta(seconds=60)
            can_send = (
                user is not None
                and (
                    user.password_reset_requested_at is None
                    or user.password_reset_requested_at <= now - cooldown
                )
            )
            if can_send:
                token = secrets.token_urlsafe(32)
                token_hash = password_reset_token_digest(token)
                user.password_reset_token_hash = token_hash
                user.password_reset_expires_at = now + datetime.timedelta(minutes=30)
                user.password_reset_requested_at = now
                main_session.commit()
                recipient = user.email
                public_url = os.environ.get("FACE_GATE_PUBLIC_URL", "").strip().rstrip("/")
                reset_url = (
                    f"{public_url}{url_for('reset_password', token=token)}"
                    if public_url
                    else ""
                )
        finally:
            main_session.close()

    if recipient:
        try:
            send_password_reset_email(recipient, reset_url)
        except (OSError, RuntimeError, smtplib.SMTPException, ValueError):
            app.logger.exception("Password reset email delivery failed.")
            main_session = get_main_session()
            try:
                user = main_session.query(User).filter_by(
                    password_reset_token_hash=token_hash,
                ).first()
                if user:
                    user.password_reset_token_hash = None
                    user.password_reset_expires_at = None
                    user.password_reset_requested_at = None
                    main_session.commit()
            finally:
                main_session.close()

    return render_template(
        "forgot_password.html",
        submitted=True,
        message=(
            "If an account exists for that email, password reset instructions "
            "will be sent."
        ),
    )


@app.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token):
    main_session = get_main_session()
    try:
        user = get_valid_password_reset_user(main_session, token)
        if user is None:
            return render_template(
                "reset_password.html",
                valid_token=False,
                error="This reset link is invalid or has expired. Request a new one.",
            ), 400

        if request.method == "GET":
            return render_template("reset_password.html", valid_token=True, token=token)

        password = request.form.get("password", "")
        confirmation = request.form.get("confirm_password", "")
        if not is_password_strong(password):
            return render_template(
                "reset_password.html",
                valid_token=True,
                token=token,
                error=(
                    "Password must be at least 8 characters and include uppercase, "
                    "lowercase, digit, and special characters."
                ),
            ), 400
        if password != confirmation:
            return render_template(
                "reset_password.html",
                valid_token=True,
                token=token,
                error="The passwords do not match.",
            ), 400

        token_hash = password_reset_token_digest(token)
        updated_rows = main_session.query(User).filter(
            User.id == user.id,
            User.password_reset_token_hash == token_hash,
            User.password_reset_expires_at > utcnow(),
        ).update({
            User.password_hash: generate_password_hash(password),
            User.password_reset_token_hash: None,
            User.password_reset_expires_at: None,
            User.password_reset_requested_at: None,
        }, synchronize_session=False)
        if updated_rows != 1:
            main_session.rollback()
            return render_template(
                "reset_password.html",
                valid_token=False,
                error="This reset link is invalid or has expired. Request a new one.",
            ), 400
        main_session.commit()
    finally:
        main_session.close()

    session.clear()
    flash("Your password was reset. Sign in with your new password.", "success")
    return redirect(url_for("login"))


@app.route("/verify", methods=["GET", "POST"])
@app.route("/verify_face", methods=["GET", "POST"])
def verify_face():
    if request.method == "POST":
        if "user_id" not in session:
            return jsonify({"status": "error", "error": "Please log in first."}), 401

        if session.get("face_verified"):
            return jsonify({
                "status": "grant",
                "verified": True,
                "message": "Face already verified for this session.",
            })

        user_id = session["user_id"]
        main_session = get_main_session()
        try:
            db_user = main_session.query(User).filter_by(id=user_id).first()
            if not db_user:
                session.clear()
                return jsonify({"status": "error", "error": "Account not found."}), 401
            if request.form.get("biometric_consent") != "yes":
                return jsonify({
                    "status": "error",
                    "error": "Consent is required before biometric processing.",
                }), 400
            user_name = db_user.name
            user_email = db_user.email
            user_roll_number = db_user.roll_number
            user_branch = db_user.branch
            user_academic_year = db_user.academic_year
            user_roll_number_lookup_hash = db_user.roll_number_lookup_hash
            user_db_path = db_user.user_db_path
        finally:
            main_session.close()

        uploaded_images = request.files.getlist("images")
        if not uploaded_images:
            single_upload = request.files.get("image")
            if single_upload:
                uploaded_images = [single_upload]
        if len(uploaded_images) > 5:
            return jsonify({
                "status": "error",
                "error": "Submit no more than five face photos at a time.",
            }), 400
        enrollment_photo_payloads = []

        user_session = get_user_session(user_id)
        try:
            user_row = user_session.query(User).filter_by(id=user_id).first()
            has_template = bool(user_row and user_row.face_weights_json)
        finally:
            close_user_session(user_session)

        if not has_template and len(uploaded_images) < 3:
            return jsonify({
                "status": "error",
                "error": "Initial enrollment requires three camera photos.",
            }), 400

        try:
            threshold = get_similarity_threshold()
            if uploaded_images:
                enrollment_photo_payloads = [
                    uploaded.read()
                    for uploaded in uploaded_images
                ]
                samples = [
                    project_face(uploaded=io.BytesIO(payload))
                    for payload in enrollment_photo_payloads
                ]
            else:
                samples = [project_face(request.form.get("image"))]
        except ValueError as error:
            return jsonify({
                "status": "error",
                "error": str(error),
                "msg": str(error),
            }), 400
        except RuntimeError as error:
            return jsonify({
                "status": "error",
                "error": str(error),
                "msg": str(error),
            }), 503

        new_weights = np.mean(np.stack(samples), axis=0)
        new_weights_norm = np.linalg.norm(new_weights)
        if not np.isfinite(new_weights_norm) or new_weights_norm <= 1e-12:
            return jsonify({
                "status": "error",
                "error": "Could not produce a valid face template from these photos.",
            }), 400
        new_weights = new_weights / new_weights_norm

        user_session = get_user_session(user_id)
        try:
            user_row = user_session.query(User).filter_by(id=user_id).first()
            if not user_row:
                user_row = User(
                    id=user_id,
                    name=user_name,
                    email=user_email,
                    roll_number=user_roll_number,
                    branch=user_branch,
                    academic_year=user_academic_year,
                    name_lookup_hash=name_lookup_hash(user_name),
                    email_lookup_hash=email_lookup_hash(user_email),
                    roll_number_lookup_hash=user_roll_number_lookup_hash,
                    password_hash="",
                    face_verified=False,
                    biometric_consent_at=utcnow(),
                    user_db_path=user_db_path,
                )
                user_session.add(user_row)

            if not user_row.face_weights_json:
                try:
                    save_student_face_photos(user_id, enrollment_photo_payloads)
                except (OSError, RuntimeError, ValueError) as error:
                    return jsonify({
                        "status": "error",
                        "error": f"Could not save your enrollment photos: {error}",
                    }), 500
                user_row.face_weights_json = encrypt_face_template(new_weights)
                try:
                    user_session.commit()
                except SQLAlchemyError:
                    user_session.rollback()
                    delete_student_face_photos(user_id)
                    raise
                enrollment_response = jsonify({
                    "status": "enrolled",
                    "verified": False,
                    "message": "Face profile and enrollment photos saved. Capture once more to verify.",
                })
                enrollment_status = True
            else:
                enrollment_response = None
                enrollment_status = False

            if enrollment_status:
                stored_weights = None
            else:
                stored_weights_json = user_row.face_weights_json
                try:
                    stored_weights, is_legacy_template = decrypt_face_template(stored_weights_json)
                except (InvalidToken, json.JSONDecodeError, TypeError, ValueError):
                    return jsonify({
                        "status": "deny",
                        "verified": False,
                        "error": "Stored face data cannot be read. Delete and enroll again.",
                    }), 409
                if is_legacy_template:
                    user_row.face_weights_json = encrypt_face_template(stored_weights)
                    user_session.commit()
        finally:
            close_user_session(user_session)

        if enrollment_status:
            main_session = get_main_session()
            try:
                db_user = main_session.query(User).filter_by(id=user_id).first()
                if db_user and db_user.biometric_consent_at is None:
                    db_user.biometric_consent_at = utcnow()
                    main_session.commit()
            finally:
                main_session.close()
            return enrollment_response

        if (
            stored_weights.ndim != 1
            or not np.isfinite(stored_weights).all()
            or np.linalg.norm(stored_weights) <= 1e-12
            or len(new_weights) != len(stored_weights)
        ):
            return jsonify({
                "status": "deny",
                "verified": False,
                "error": "The face model changed. Please retrain the model.",
            })

        similarity = float(
            np.dot(new_weights, stored_weights)
            / max(np.linalg.norm(new_weights) * np.linalg.norm(stored_weights), 1e-12)
        )
        verified = similarity >= threshold

        if verified:
            main_session = get_main_session()
            try:
                db_user = main_session.query(User).filter_by(id=user_id).first()
                if db_user:
                    db_user.face_verified = True
                    if db_user.biometric_consent_at is None:
                        db_user.biometric_consent_at = utcnow()
                today = utcnow().date()
                start_of_day = datetime.datetime.combine(today, datetime.time.min)
                end_of_day = start_of_day + datetime.timedelta(days=1)
                already_marked = (
                    main_session.query(Attendance)
                    .filter(
                        Attendance.user_id == user_id,
                        Attendance.status == "present",
                        Attendance.timestamp >= start_of_day,
                        Attendance.timestamp < end_of_day,
                    )
                    .first()
                )
                if not already_marked:
                    main_session.add(Attendance(
                        user_id=user_id,
                        status="present",
                        timestamp=utcnow(),
                    ))
                main_session.commit()
            finally:
                main_session.close()
            session["face_verified"] = True
            return jsonify({
                "status": "grant",
                "verified": True,
                "message": "Face verified - access granted!",
                "similarity": round(similarity, 4),
            })

        return jsonify({
            "status": "deny",
            "verified": False,
            "error": (
                f"Similarity {similarity:.2f} is below threshold "
                f"{threshold:.2f}. Try again."
            ),
            "similarity": round(similarity, 4),
        })

    if "user_id" not in session:
        return redirect(url_for("login"))
    user = get_authenticated_user()
    if not user:
        return redirect(url_for("login"))
    if session.get("face_verified"):
        return redirect(url_for("index"))

    user_session = get_user_session(user.id)
    try:
        user_row = user_session.query(User).filter_by(id=user.id).first()
        has_face_template = bool(user_row and user_row.face_weights_json)
    finally:
        close_user_session(user_session)

    return render_template(
        "gate.html",
        username=user.name,
        face_verified=False,
        has_face_template=has_face_template,
    )


@app.route("/")
def index():
    if "user_id" not in session:
        return redirect(url_for("login"))

    user = get_authenticated_user()
    if not user:
        return redirect(url_for("login"))

    name = user.name
    email = user.email
    role = user.role
    today = utcnow().date()
    main_session = get_main_session()
    try:
        attendance_today = (
            main_session.query(Attendance)
            .filter(
                Attendance.user_id == user.id,
                Attendance.status == "present",
                Attendance.timestamp >= datetime.datetime.combine(today, datetime.time.min),
            )
            .count()
        )
    finally:
        main_session.close()
    if not session.get("face_verified"):
        return redirect(url_for("verify_face"))

    return render_template(
        "index.html",
        face_verified=True,
        name=name,
        email=email,
        role=role,
        attendance_today=attendance_today,
    )


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/account/biometrics/delete", methods=["POST"])
def delete_biometrics():
    user = get_authenticated_user()
    if not user:
        return redirect(url_for("login"))

    user_id = user.id
    delete_student_face_photos(user_id)
    user_session = get_user_session(user_id)
    try:
        user_row = user_session.query(User).filter_by(id=user_id).first()
        if user_row:
            user_row.face_weights_json = None
            user_row.face_verified = False
            user_row.biometric_consent_at = None
            user_session.commit()
    finally:
        close_user_session(user_session)

    main_session = get_main_session()
    try:
        user = main_session.query(User).filter_by(id=user_id).first()
        if user:
            user.face_weights_json = None
            user.face_verified = False
            user.biometric_consent_at = None
            main_session.commit()
    finally:
        main_session.close()

    session["face_verified"] = False
    flash("Your face template and retained enrollment photos were deleted.", "success")
    return redirect(url_for("verify_face"))


@app.route("/api/attendance/<int:user_id>")
def attendance_json(user_id):
    current_user = get_authenticated_user()
    if not current_user:
        abort(401)
    if current_user.id != user_id:
        require_admin()

    main_session = get_main_session()
    try:
        records = (
            main_session.query(Attendance)
            .filter_by(user_id=user_id)
            .order_by(Attendance.timestamp.desc())
            .limit(30)
            .all()
        )
        output = [
            {"timestamp": record.timestamp.isoformat(), "status": record.status}
            for record in records
        ]
    finally:
        main_session.close()
    return jsonify(output)


@app.route("/admin")
@app.route("/admin/dbs")
def admin():
    require_admin()
    main_session = get_main_session()
    try:
        users = main_session.query(User).all()
    finally:
        main_session.close()
    return render_template("admin.html", users=users)


@app.route("/admin/delete_db/<int:user_id>", methods=["POST"])
def admin_delete_db(user_id):
    require_admin()
    delete_student_face_photos(user_id)
    main_session = get_main_session()
    try:
        catalog = main_session.query(UserDb).filter_by(user_id=user_id).first()
        if catalog:
            db_path = DATA_DIR / "instance" / f"user_{user_id}.db"
            if db_path.exists():
                db_path.unlink()
            main_session.delete(catalog)
            user = main_session.query(User).filter_by(id=user_id).first()
            if user:
                user.face_weights_json = None
                user.face_verified = False
                user.biometric_consent_at = None
            main_session.commit()
    finally:
        main_session.close()
    return redirect(url_for("admin"))


@app.route("/admin/attendance")
def admin_attendance():
    require_admin()
    main_session = get_main_session()
    try:
        users = main_session.query(User).all()
        data = {}
        for user in users:
            records = (
                main_session.query(Attendance)
                .filter_by(user_id=user.id)
                .all()
            )
            present = sum(record.status == "present" for record in records)
            data[user.name] = {
                "total": len(records),
                "present": present,
                "rate": present / max(len(records), 1) * 100,
            }
    finally:
        main_session.close()
    return render_template("dashboard.html", data=data)


@app.route("/admin/reset-face/<int:user_id>", methods=["POST"])
def reset_face(user_id):
    require_admin()
    delete_student_face_photos(user_id)
    user_session = get_user_session(user_id)
    try:
        user_row = user_session.query(User).filter_by(id=user_id).first()
        if user_row:
            user_row.face_weights_json = None
            user_session.commit()
    finally:
        close_user_session(user_session)

    main_session = get_main_session()
    try:
        user = main_session.query(User).filter_by(id=user_id).first()
        if user:
            user.face_weights_json = None
            user.face_verified = False
            user.biometric_consent_at = None
            main_session.commit()
    finally:
        main_session.close()
    return redirect(url_for("admin"))


@app.route("/admin/training", methods=["GET", "POST"])
def admin_training():
    require_admin()

    import train

    faces_dir = train.FACES_DIR
    faces_dir.mkdir(parents=True, exist_ok=True)
    message = None
    error = None

    if request.method == "POST":
        raw_label = request.form.get("label", "").strip()
        label = secure_filename(raw_label)
        components = request.form.get("components", "15")
        threshold = request.form.get("threshold", "0.80")

        if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", raw_label) or label != raw_label:
            error = "Enter a non-identifying reference ID using letters, numbers, dashes, or underscores."
        else:
            try:
                components = int(components)
                threshold = float(threshold)
                if components < 1:
                    raise ValueError("Components must be at least 1.")
                if not 0.0 <= threshold <= 1.0:
                    raise ValueError("Threshold must be between 0 and 1.")
            except ValueError as validation_error:
                error = str(validation_error)

        if not error:
            uploaded_files = request.files.getlist("images")
            label_dir = faces_dir / label
            if label_dir.resolve().parent != faces_dir.resolve():
                error = f"Training folder must be inside {faces_dir.name}."

            if uploaded_files and not error:
                label_dir.mkdir(parents=True, exist_ok=True)
                saved = 0
                for uploaded in uploaded_files:
                    if not uploaded or not uploaded.filename:
                        continue
                    filename = secure_filename(uploaded.filename)
                    suffix = Path(filename).suffix.lower()
                    if suffix not in {".jpg", ".jpeg", ".png", ".bmp"}:
                        continue
                    image = decode_image(uploaded=io.BytesIO(uploaded.read()))
                    if image is None:
                        error = "One or more uploaded photos are invalid."
                        break
                    encoded_ok, encoded_image = cv2.imencode(
                        ".jpg",
                        image,
                        [cv2.IMWRITE_JPEG_QUALITY, 90],
                    )
                    if not encoded_ok:
                        error = "An uploaded photo could not be processed."
                        break
                    encrypted_name = f"{label}_{secrets.token_hex(4)}.jpg.enc"
                    (label_dir / encrypted_name).write_bytes(
                        encrypt_face_photo(encoded_image.tobytes())
                    )
                    saved += 1
                if saved == 0 and not error:
                    error = "No supported JPG, PNG, or BMP images were uploaded."

            if not error:
                try:
                    train.train_model(
                        components,
                        threshold,
                        faces_dir=faces_dir,
                        skip_empty=True,
                    )
                    message = f"Training completed for label {label}."
                except (
                    FileNotFoundError,
                    OSError,
                    ValueError,
                    np.linalg.LinAlgError,
                    cv2.error,
                ) as training_error:
                    error = f"Training failed: {training_error}"

    folders = []
    if faces_dir.is_dir():
        for folder in sorted(
            path
            for path in faces_dir.iterdir()
            if path.is_dir() and path.resolve().parent == faces_dir.resolve()
        ):
            image_count = sum(
                path.is_file() and train.is_supported_face_image(path)
                for path in folder.iterdir()
            )
            folders.append({"label": folder.name, "image_count": image_count})

    model_exists = MODEL_FILE.is_file()
    try:
        threshold = get_similarity_threshold()
    except RuntimeError:
        threshold = None
    return render_template(
        "training.html",
        folders=folders,
        model_exists=model_exists,
        threshold=threshold,
        message=message,
        error=error,
    )


@app.route("/admin/delete/<int:user_id>", methods=["POST"])
def admin_delete(user_id):
    require_admin()
    delete_student_face_photos(user_id)
    main_session = get_main_session()
    try:
        user = main_session.query(User).filter_by(id=user_id).first()
        catalog = main_session.query(UserDb).filter_by(user_id=user_id).first()
        if catalog:
            db_path = Path(catalog.db_path)
            if not db_path.is_absolute():
                db_path = DATA_DIR / db_path
            if db_path.exists():
                db_path.unlink()
            main_session.delete(catalog)
        main_session.query(Attendance).filter_by(user_id=user_id).delete()
        if user:
            main_session.delete(user)
        main_session.commit()
    finally:
        main_session.close()
    if session.get("user_id") == user_id:
        session.clear()
        return redirect(url_for("login"))
    return redirect(url_for("admin"))


@app.route("/admin/export-csv")
def export_attendance_csv():
    require_admin()
    main_session = get_main_session()
    try:
        records = main_session.query(Attendance).order_by(Attendance.timestamp.desc()).all()
        users = {
            user.id: user.name
            for user in main_session.query(User).all()
        }
    finally:
        main_session.close()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["user_id", "name", "timestamp", "status"])
    for record in records:
        writer.writerow([
            record.user_id,
            safe_csv_cell(users.get(record.user_id, "?")),
            record.timestamp.isoformat(),
            record.status,
        ])

    return send_file(
        io.BytesIO(output.getvalue().encode("utf-8")),
        mimetype="text/csv",
        download_name="attendance.csv",
        as_attachment=True,
    )


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=int(os.environ.get("PORT", "5000")),
        debug=not is_production and os.environ.get("FACE_GATE_DEBUG") == "1",
    )
