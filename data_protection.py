import hashlib
import hmac
import os
from pathlib import Path
import unicodedata

from cryptography.fernet import Fernet, InvalidToken


def load_data_key():
    if os.environ.get("FACE_GATE_ENV", "").lower() == "production":
        configured_key = os.environ.get("FACE_DATA_KEY")
        if not configured_key:
            raise RuntimeError("Set FACE_DATA_KEY to a Fernet key in production.")
        try:
            return configured_key.encode("ascii")
        except UnicodeEncodeError as error:
            raise RuntimeError("FACE_DATA_KEY must be a valid Fernet key.") from error

    key_directory = Path(
        os.environ.get("LOCALAPPDATA", str(Path.home() / ".face-gate"))
    ) / "FaceGate"
    key_directory.mkdir(parents=True, exist_ok=True)
    key_path = key_directory / "face-data.key"
    if not key_path.exists():
        try:
            with key_path.open("xb") as key_file:
                key_file.write(Fernet.generate_key())
        except FileExistsError:
            pass
    if os.name != "nt":
        key_path.chmod(0o600)
    return key_path.read_bytes().strip()


_DATA_KEY = load_data_key()
try:
    DATA_CIPHER = Fernet(_DATA_KEY)
except (TypeError, ValueError) as error:
    raise RuntimeError("FACE_DATA_KEY must be a valid Fernet key.") from error

_INDEX_KEY = hashlib.sha256(_DATA_KEY + b"\x00face-gate-blind-index-v1").digest()


def encrypt_sensitive_text(value):
    if value is None:
        return None
    return "e1:" + DATA_CIPHER.encrypt(value.encode("utf-8")).decode("ascii")


def decrypt_sensitive_text(value):
    if value is None or not value.startswith("e1:"):
        return value
    try:
        return DATA_CIPHER.decrypt(value[3:].encode("ascii")).decode("utf-8")
    except (InvalidToken, UnicodeEncodeError, UnicodeDecodeError) as error:
        raise RuntimeError(
            "Encrypted account data cannot be read; check FACE_DATA_KEY."
        ) from error


def is_encrypted_sensitive_text(value):
    return isinstance(value, str) and value.startswith("e1:")


def _blind_index(field, value):
    normalized = unicodedata.normalize("NFKC", value).strip().casefold()
    message = field.encode("ascii") + b"\x00" + normalized.encode("utf-8")
    return hmac.new(_INDEX_KEY, message, hashlib.sha256).hexdigest()


def email_lookup_hash(email):
    return _blind_index("email", email)


def name_lookup_hash(name):
    return _blind_index("name", name)


def roll_number_lookup_hash(roll_number):
    return _blind_index("roll_number", roll_number)


def encrypt_face_photo(photo_bytes):
    return b"p1:" + DATA_CIPHER.encrypt(photo_bytes)


def decrypt_face_photo(encrypted_photo):
    if not encrypted_photo.startswith(b"p1:"):
        raise ValueError("Encrypted face photo has an unsupported format.")
    try:
        return DATA_CIPHER.decrypt(encrypted_photo[3:])
    except InvalidToken as error:
        raise ValueError(
            "Encrypted face photo is invalid or FACE_DATA_KEY does not match."
        ) from error
