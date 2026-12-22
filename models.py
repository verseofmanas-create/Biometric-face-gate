# -------------------------------------------------
# models.py  –  SQLAlchemy core for the multi‑DB system
# -------------------------------------------------
from sqlalchemy import (
    create_engine, Column, Integer, String, Boolean, Text, DateTime, inspect, text
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import datetime
import os
import pathlib

# ------------------------------------------------------------------
# 1️⃣  Main engine – the file that already exists (users.db)
# ------------------------------------------------------------------
BASE_DIR = pathlib.Path(__file__).parent
DATA_DIR = pathlib.Path(os.environ.get("FACE_GATE_DATA_DIR", BASE_DIR)).expanduser().resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "users.db"
engine_main = create_engine(f"sqlite:///{DB_PATH}", echo=False)
SessionMain = sessionmaker(bind=engine_main)

Base = declarative_base()


# -------------------------------------------------
# 2️⃣  Models that live in the *main* database
# -------------------------------------------------
class User(Base):
    """Core user record – stored once in users.db."""
    __tablename__ = "users"

    id = Column(Integer, primary_key=True)
    name = Column(String(120), nullable=False)
    email = Column(String(120), unique=True, nullable=False)
    password_hash = Column(String(128), nullable=False)
    # a tiny JSON column that stores the eigen‑face weights (kept for quick access)
    face_weights_json = Column(Text, nullable=True)
    face_verified = Column(Boolean, nullable=False, default=False)
    role = Column(String(20), nullable=False, default="student")
    biometric_consent_at = Column(DateTime, nullable=True)
    # a reference to the *user‑specific* database (path only)
    user_db_path = Column(String(200), nullable=True)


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