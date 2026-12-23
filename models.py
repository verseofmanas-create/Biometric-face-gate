# -------------------------------------------------
# models.py  –  SQLAlchemy core for the multi‑DB system
# -------------------------------------------------
from sqlalchemy import (
    create_engine, Column, Integer, String, Boolean, Text, DateTime, Index, inspect, text
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.types import TypeDecorator
import datetime
import os
import pathlib

from data_protection import (
    decrypt_sensitive_text,
    email_lookup_hash,
    encrypt_sensitive_text,
    is_encrypted_sensitive_text,
    name_lookup_hash,
    roll_number_lookup_hash,
)

# ------------------------------------------------------------------
# 1️⃣  Main engine – the file that already exists (users.db)
# ------------------------------------------------------------------
BASE_DIR = pathlib.Path(__file__).parent
DATA_DIR = pathlib.Path(os.environ.get("FACE_GATE_DATA_DIR", BASE_DIR)).expanduser().resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "users.db"
FACIAL_DATA_DIR = DATA_DIR / "students_facial data"
engine_main = create_engine(f"sqlite:///{DB_PATH}", echo=False)
SessionMain = sessionmaker(bind=engine_main)

Base = declarative_base()


class EncryptedText(TypeDecorator):
    impl = Text
    cache_ok = True

    def process_bind_param(self, value, _dialect):
        return encrypt_sensitive_text(value)

    def process_result_value(self, value, _dialect):
        return decrypt_sensitive_text(value)


# -------------------------------------------------
# 2️⃣  Models that live in the *main* database
# -------------------------------------------------
class User(Base):
    """Core user record – stored once in users.db."""
    __tablename__ = "users"
    __table_args__ = (
        Index("uq_users_email_lookup_hash", "email_lookup_hash", unique=True),
        Index("uq_users_roll_number_lookup_hash", "roll_number_lookup_hash", unique=True),
        Index("ix_users_name_lookup_hash", "name_lookup_hash"),
    )

    id = Column(Integer, primary_key=True)
    name = Column(EncryptedText(), nullable=False)
    email = Column(EncryptedText(), nullable=False)
    roll_number = Column(EncryptedText(), nullable=True)
    branch = Column(EncryptedText(), nullable=True)
    academic_year = Column(EncryptedText(), nullable=True)
    name_lookup_hash = Column(String(64), nullable=True)
    email_lookup_hash = Column(String(64), nullable=True)
    roll_number_lookup_hash = Column(String(64), nullable=True)
    password_hash = Column(String(128), nullable=False)
    # a tiny JSON column that stores the eigen‑face weights (kept for quick access)
    face_weights_json = Column(Text, nullable=True)
    face_verified = Column(Boolean, nullable=False, default=False)
    role = Column(String(20), nullable=False, default="student")
    biometric_consent_at = Column(DateTime, nullable=True)
    # a reference to the *user‑specific* database (path only)
    user_db_path = Column(String(200), nullable=True)
    password_reset_token_hash = Column(String(64), nullable=True)
    password_reset_expires_at = Column(DateTime, nullable=True)
    password_reset_requested_at = Column(DateTime, nullable=True)


class UserDb(Base):
    """Catalogue entry – one row per user that has a personal DB."""
    __tablename__ = "user_dbs"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, nullable=False)   # FK to User.id (no explicit FK constraint needed)
    db_path = Column(String(200), nullable=False)   # relative to DATA_DIR / instance/


class Attendance(Base):
    """Face verification attendance records for a user."""
    __tablename__ = "attendance"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, nullable=False)
    timestamp = Column(
        DateTime,
        nullable=False,
        default=lambda: datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None),
    )
    status = Column(String(10), nullable=False)
    photo_thumb = Column(Text, nullable=True)


# -------------------------------------------------
# 3️⃣  Database schema upgrades
# -------------------------------------------------
def upgrade_user_schema(engine):
    """Add fields introduced after existing user databases were created."""
    user_columns = {column["name"] for column in inspect(engine).get_columns("users")}
    if "face_verified" not in user_columns:
        with engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE users ADD COLUMN face_verified BOOLEAN NOT NULL DEFAULT 0"
            ))
    user_columns = {column["name"] for column in inspect(engine).get_columns("users")}
    if "role" not in user_columns:
        with engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE users ADD COLUMN role VARCHAR(20) NOT NULL DEFAULT 'student'"
            ))
    user_columns = {column["name"] for column in inspect(engine).get_columns("users")}
    if "biometric_consent_at" not in user_columns:
        with engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE users ADD COLUMN biometric_consent_at DATETIME"
            ))
    user_columns = {column["name"] for column in inspect(engine).get_columns("users")}
    if "password_reset_token_hash" not in user_columns:
        with engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE users ADD COLUMN password_reset_token_hash VARCHAR(64)"
            ))
    user_columns = {column["name"] for column in inspect(engine).get_columns("users")}
    if "password_reset_expires_at" not in user_columns:
        with engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE users ADD COLUMN password_reset_expires_at DATETIME"
            ))
    user_columns = {column["name"] for column in inspect(engine).get_columns("users")}
    if "password_reset_requested_at" not in user_columns:
        with engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE users ADD COLUMN password_reset_requested_at DATETIME"
            ))
    user_columns = {column["name"] for column in inspect(engine).get_columns("users")}
    if "name_lookup_hash" not in user_columns:
        with engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE users ADD COLUMN name_lookup_hash VARCHAR(64)"
            ))
    user_columns = {column["name"] for column in inspect(engine).get_columns("users")}
    if "email_lookup_hash" not in user_columns:
        with engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE users ADD COLUMN email_lookup_hash VARCHAR(64)"
            ))
    user_columns = {column["name"] for column in inspect(engine).get_columns("users")}
    if "roll_number" not in user_columns:
        with engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE users ADD COLUMN roll_number TEXT"
            ))
    user_columns = {column["name"] for column in inspect(engine).get_columns("users")}
    if "branch" not in user_columns:
        with engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE users ADD COLUMN branch TEXT"
            ))
    user_columns = {column["name"] for column in inspect(engine).get_columns("users")}
    if "academic_year" not in user_columns:
        with engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE users ADD COLUMN academic_year TEXT"
            ))
    user_columns = {column["name"] for column in inspect(engine).get_columns("users")}
    if "roll_number_lookup_hash" not in user_columns:
        with engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE users ADD COLUMN roll_number_lookup_hash VARCHAR(64)"
            ))

    with engine.begin() as connection:
        connection.execute(text(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_users_email_lookup_hash "
            "ON users (email_lookup_hash)"
        ))
        connection.execute(text(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_users_roll_number_lookup_hash "
            "ON users (roll_number_lookup_hash)"
        ))
        connection.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_users_name_lookup_hash "
            "ON users (name_lookup_hash)"
        ))
    migrate_user_sensitive_fields(engine)


def migrate_user_sensitive_fields(engine):
    try:
        with engine.begin() as connection:
            rows = connection.execute(text(
                "SELECT id, name, email, roll_number, branch, academic_year, "
                "name_lookup_hash, email_lookup_hash, roll_number_lookup_hash "
                "FROM users"
            )).mappings().all()
            for row in rows:
                name = decrypt_sensitive_text(row["name"])
                email = decrypt_sensitive_text(row["email"])
                roll_number = decrypt_sensitive_text(row["roll_number"])
                branch = decrypt_sensitive_text(row["branch"])
                academic_year = decrypt_sensitive_text(row["academic_year"])
                encrypted_name = (
                    row["name"]
                    if is_encrypted_sensitive_text(row["name"])
                    else encrypt_sensitive_text(name)
                )
                encrypted_email = (
                    row["email"]
                    if is_encrypted_sensitive_text(row["email"])
                    else encrypt_sensitive_text(email)
                )
                encrypted_roll_number = (
                    row["roll_number"]
                    if is_encrypted_sensitive_text(row["roll_number"])
                    else encrypt_sensitive_text(roll_number)
                )
                encrypted_branch = (
                    row["branch"]
                    if is_encrypted_sensitive_text(row["branch"])
                    else encrypt_sensitive_text(branch)
                )
                encrypted_academic_year = (
                    row["academic_year"]
                    if is_encrypted_sensitive_text(row["academic_year"])
                    else encrypt_sensitive_text(academic_year)
                )
                name_index = name_lookup_hash(name)
                email_index = email_lookup_hash(email)
                roll_index = (
                    roll_number_lookup_hash(roll_number)
                    if roll_number
                    else None
                )
                if (
                    encrypted_name != row["name"]
                    or encrypted_email != row["email"]
                    or encrypted_roll_number != row["roll_number"]
                    or encrypted_branch != row["branch"]
                    or encrypted_academic_year != row["academic_year"]
                    or name_index != row["name_lookup_hash"]
                    or email_index != row["email_lookup_hash"]
                    or roll_index != row["roll_number_lookup_hash"]
                ):
                    connection.execute(text(
                        "UPDATE users SET name = :name, email = :email, "
                        "roll_number = :roll_number, branch = :branch, "
                        "academic_year = :academic_year, "
                        "name_lookup_hash = :name_index, "
                        "email_lookup_hash = :email_index, "
                        "roll_number_lookup_hash = :roll_index WHERE id = :id"
                    ), {
                        "name": encrypted_name,
                        "email": encrypted_email,
                        "roll_number": encrypted_roll_number,
                        "branch": encrypted_branch,
                        "academic_year": encrypted_academic_year,
                        "name_index": name_index,
                        "email_index": email_index,
                        "roll_index": roll_index,
                        "id": row["id"],
                    })
    except IntegrityError as error:
        raise RuntimeError(
            "Account encryption migration found duplicate normalized account details."
        ) from error


def init_db():
    """Create and upgrade the main database and per-user storage folder."""
    Base.metadata.create_all(engine_main)
    upgrade_user_schema(engine_main)

    attendance_columns = {column["name"] for column in inspect(engine_main).get_columns("attendance")}
    if "photo_thumb" not in attendance_columns:
        with engine_main.begin() as connection:
            connection.execute(text(
                "ALTER TABLE attendance ADD COLUMN photo_thumb TEXT"
            ))

    # also ensure the folder that will hold per‑user DBs exists
    user_dir = DATA_DIR / "instance"
    user_dir.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------
# 4️⃣  Engine factory – returns a *different* SQLite engine for a given user
# -------------------------------------------------
def make_user_engine(user_id: int):
    """
    Returns a SQLAlchemy Engine that points to:
        instance/user_<user_id>.db
    The file is created on‑demand the first time it is accessed.
    """
    user_db_file = DATA_DIR / "instance" / f"user_{user_id}.db"
    user_db_file.parent.mkdir(parents=True, exist_ok=True)
    # create the file if it does not exist (empty SQLite DB)
    user_db_file.touch(exist_ok=True)

    engine = create_engine(f"sqlite:///{user_db_file}", echo=False)
    # create a minimal set of tables (optional – you can add your own later)
    Base.metadata.create_all(engine)
    upgrade_user_schema(engine)
    return engine


# -------------------------------------------------
# 5️⃣  Session helpers used by app.py
# -------------------------------------------------
def get_main_session():
    """Session that talks to the *global* users.db."""
    return SessionMain()


def get_user_session(user_id: int):
    """
    Returns a Session that talks to the user‑specific database.
    If the user has never been assigned a personal DB, it falls back
    to the main session (so existing code does not break).
    """
    # Does a catalogue row exist?
    main_session = SessionMain()
    row = main_session.query(UserDb).filter_by(user_id=user_id).first()
    main_session.close()
    if row and row.db_path:
        db_path = pathlib.Path(row.db_path)
        if not db_path.is_absolute():
            db_path = DATA_DIR / db_path
        eng = create_engine(f"sqlite:///{db_path}", echo=False)
        Base.metadata.create_all(eng)
        upgrade_user_schema(eng)
        SessionUser = sessionmaker(bind=eng)
        return SessionUser()
    # fallback – use the main session
    return get_main_session()


def close_user_session(session):
    """Close a SQLAlchemy session."""
    session.close()