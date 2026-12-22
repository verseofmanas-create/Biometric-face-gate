import base64
import csv
import datetime
import hmac
import io
import json
import os
import re
import secrets
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy import func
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

from models import (
    Attendance,
    DATA_DIR,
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
)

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
    email = session.get("username")
    if user_id is None or not email:
        return None

    main_session = get_main_session()
    try:
        user = main_session.query(User).filter_by(id=user_id).first()
        if user and user.email == email:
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

    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")

    if not name or not email or not password:
        return jsonify({"status": "error", "msg": "All fields are required."})
    if len(name) > 120 or len(email) > 120 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return jsonify({"status": "error", "msg": "Enter a valid name and email address."})
    if not is_password_strong(password):
        return jsonify({
            "status": "error",
            "msg": (
                "Password must be at least 8 characters and include uppercase, "
                "lowercase, digit, and special characters."
            ),
        })

    main_session = get_main_session()
    try:
        if main_session.query(User).filter_by(email=email).first():
            return jsonify({"status": "error", "msg": "Email already registered."})

        user = User(
            name=name,
            email=email,
            password_hash=generate_password_hash(password),
            face_weights_json=None,
            face_verified=False,
            role="student",
        )
        main_session.add(user)
        main_session.commit()

        make_user_engine(user.id)
        user_db_path = os.path.join("instance", f"user_{user.id}.db")
        user.user_db_path = user_db_path
        main_session.add(UserDb(user_id=user.id, db_path=user_db_path))
        main_session.commit()
    finally:
        main_session.close()

    return jsonify({
        "status": "registered",
        "msg": "Account created! Please log in.",
    })


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    email = (
        request.form.get("email")
        or request.form.get("username")
        or ""
    ).strip().lower()
    password = request.form.get("password", "")

    main_session = get_main_session()
    try:
        user = main_session.query(User).filter(
            (User.email == email) | (func.lower(User.name) == email)
        ).first()
        if user:
            user_id = user.id
            password_hash = user.password_hash
            role = user.role
            account_email = user.email
        else:
            user_id = None
            password_hash = None
            role = None
            account_email = None
    finally:
        main_session.close()

    if user_id is not None and check_password_hash(password_hash, password):
        session.clear()
        session["user_id"] = user_id
        session["username"] = account_email
        session["role"] = role
        session["face_verified"] = False
        return redirect(url_for("verify_face"))

    if request.mimetype in {"application/x-www-form-urlencoded", "multipart/form-data"}:
        flash("Invalid username or password. Please try again.", "error")
        return redirect(url_for("login"))
    return jsonify({"status": "error", "msg": "Invalid credentials"})


@app.route("/verify_face", methods=["GET", "POST"])
@app.route("/verify", methods=["GET", "POST"])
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
            if not db_user or db_user.email != session.get("username"):
                session.clear()
                return jsonify({"status": "error", "error": "Account not found."}), 401
            if request.form.get("biometric_consent") != "yes":
                return jsonify({
                    "status": "error",
                    "error": "Consent is required before biometric processing.",
                }), 400
            user_name = db_user.name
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
                samples = [
                    project_face(uploaded=uploaded)
                    for uploaded in uploaded_images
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
                    email=session.get("username", "unknown"),
                    password_hash="",
                    face_verified=False,
                )
                user_session.add(user_row)

            if not user_row.face_weights_json:
                user_row.face_weights_json = encrypt_face_template(new_weights)
                user_session.commit()
                enrollment_response = jsonify({
                    "status": "enrolled",
                    "verified": False,
                    "message": "Face profile saved from three photos. Capture once more to verify.",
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
        username=session.get("username", "unknown"),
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

    session["face_verified"] = False
    flash("Your stored face template was deleted.", "success")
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

    faces_dir = BASE_DIR / "my_faces"
    faces_dir.mkdir(exist_ok=True)
    message = None
    error = None

    if request.method == "POST":
        label = secure_filename(request.form.get("label", "").strip())
        components = request.form.get("components", "15")
        threshold = request.form.get("threshold", "0.80")

        if not label:
            error = "Enter a student name or email label."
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
                error = "Training folder must be inside my_faces."

            if uploaded_files and not error:
                label_dir.mkdir(parents=True, exist_ok=True)
                saved = 0
                for index, uploaded in enumerate(uploaded_files, start=1):
                    if not uploaded or not uploaded.filename:
                        continue
                    filename = secure_filename(uploaded.filename)
                    suffix = Path(filename).suffix.lower()
                    if suffix not in {".jpg", ".jpeg", ".png", ".bmp"}:
                        continue
                    uploaded.save(label_dir / f"{label}_{saved + index}{suffix}")
                    saved += 1
                if saved == 0:
                    error = "No supported JPG, PNG, or BMP images were uploaded."

            if not error:
                try:
                    import train

                    train.train_model(components, threshold)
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
                path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
                for path in folder.iterdir()
            )
            folders.append({"label": folder.name, "image_count": image_count})

    model_exists = MODEL_FILE.exists()
    threshold = get_similarity_threshold()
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
