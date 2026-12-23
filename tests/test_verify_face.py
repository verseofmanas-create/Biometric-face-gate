import unittest
from io import BytesIO
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

import app as face_gate
import models as face_models
from models import Base, User, UserDb


class VerifyFaceSessionTest(unittest.TestCase):
    def _get_user_session(self, user_id):
        if user_id != 71:
            raise AssertionError(f"Unexpected user id: {user_id}")
        return self.user_sessions()

    def setUp(self):
        self.main_engine = create_engine("sqlite:///:memory:")
        self.user_engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(self.main_engine)
        Base.metadata.create_all(self.user_engine)
        self.main_sessions = sessionmaker(bind=self.main_engine)
        self.user_sessions = sessionmaker(bind=self.user_engine)
        self.model_directory = tempfile.TemporaryDirectory()
        self.model_path = Path(self.model_directory.name) / "model.npz"
        np.savez(
            self.model_path,
            mean_face=np.zeros(4096, dtype=np.float32),
            components=np.ones((4096, 2), dtype=np.float32),
            threshold=np.float32(0.8),
        )
        self.face_directory = tempfile.TemporaryDirectory()

        with self.main_sessions() as db:
            db.add(User(
                id=71,
                name="Test User",
                email="test@example.test",
                roll_number="A23CS001",
                branch="CSE (AI & ML)",
                academic_year="2nd year",
                name_lookup_hash=face_gate.name_lookup_hash("Test User"),
                email_lookup_hash=face_gate.email_lookup_hash("test@example.test"),
                roll_number_lookup_hash=face_gate.roll_number_lookup_hash("A23CS001"),
                password_hash=face_gate.generate_password_hash("ValidPass1!"),
            ))
            db.commit()

        self.old_testing = face_gate.app.config["TESTING"]
        face_gate.app.config["TESTING"] = True
        self.patches = [
            patch.object(face_gate, "get_main_session", side_effect=self.main_sessions),
            patch.object(
                face_gate,
                "get_user_session",
                side_effect=self._get_user_session,
            ),
            patch.object(
                face_gate,
                "project_face",
                return_value=np.array([1.0, 0.0], dtype=np.float32),
            ),
            patch.object(
                face_gate,
                "MODEL_FILE",
                self.model_path,
            ),
            patch.object(
                face_gate,
                "FACIAL_DATA_DIR",
                Path(self.face_directory.name) / "students_facial data",
            ),
        ]
        for mocked in self.patches:
            mocked.start()

        self.client = face_gate.app.test_client()
        with self.client.session_transaction() as browser_session:
            browser_session["user_id"] = 71
            browser_session["_csrf_token"] = "test-csrf-token"

    def tearDown(self):
        for mocked in self.patches:
            mocked.stop()
        face_gate.app.config["TESTING"] = self.old_testing
        self.main_engine.dispose()
        self.user_engine.dispose()
        self.model_directory.cleanup()
        self.face_directory.cleanup()

    def _enrollment_data(self):
        images = []
        for index in range(3):
            image = np.full((64, 64, 3), 60 + index * 40, dtype=np.uint8)
            encoded_ok, encoded = face_gate.cv2.imencode(".jpg", image)
            self.assertTrue(encoded_ok)
            images.append((BytesIO(encoded.tobytes()), f"capture-{index}.jpg"))
        return {
            "images": images,
            "csrf_token": "test-csrf-token",
            "biometric_consent": "yes",
        }

    def _registration_data(self):
        return {
            "name": "New Student",
            "roll_number": "A24CS002",
            "branch": "CSE (AI & ML)",
            "academic_year": "1st year",
            "email": "new.student@example.test",
            "password": "StrongPass1!",
            "biometric_consent": "yes",
            "csrf_token": "test-csrf-token",
        }

    def test_account_name_and_email_are_encrypted_at_rest(self):
        with self.main_engine.connect() as connection:
            row = connection.exec_driver_sql(
                "SELECT name, email, roll_number, branch, academic_year, "
                "name_lookup_hash, email_lookup_hash, roll_number_lookup_hash "
                "FROM users WHERE id = 71"
            ).one()

        self.assertTrue(row[0].startswith("e1:"))
        self.assertTrue(row[1].startswith("e1:"))
        self.assertTrue(row[2].startswith("e1:"))
        self.assertTrue(row[3].startswith("e1:"))
        self.assertTrue(row[4].startswith("e1:"))
        self.assertNotIn("Test User", row[0])
        self.assertNotIn("test@example.test", row[1])
        self.assertNotIn("A23CS001", row[2])
        self.assertEqual(len(row[5]), 64)
        self.assertEqual(len(row[6]), 64)
        self.assertEqual(len(row[7]), 64)
        with self.main_sessions() as db:
            user = db.query(User).filter_by(id=71).one()
            self.assertEqual(user.name, "Test User")
            self.assertEqual(user.email, "test@example.test")
            self.assertEqual(user.roll_number, "A23CS001")
            self.assertEqual(user.branch, "CSE (AI & ML)")
            self.assertEqual(user.academic_year, "2nd year")

    def test_schema_upgrade_encrypts_legacy_account_fields(self):
        legacy_engine = create_engine("sqlite:///:memory:")
        with legacy_engine.begin() as connection:
            connection.execute(text("""
                CREATE TABLE users (
                    id INTEGER PRIMARY KEY,
                    name VARCHAR(120) NOT NULL,
                    email VARCHAR(120) NOT NULL UNIQUE,
                    password_hash VARCHAR(128) NOT NULL,
                    face_weights_json TEXT,
                    face_verified BOOLEAN NOT NULL DEFAULT 0,
                    role VARCHAR(20) NOT NULL DEFAULT 'student',
                    biometric_consent_at DATETIME,
                    user_db_path VARCHAR(200),
                    password_reset_token_hash VARCHAR(64),
                    password_reset_expires_at DATETIME,
                    password_reset_requested_at DATETIME
                )
            """))
            connection.execute(text(
                "INSERT INTO users (id, name, email, password_hash) "
                "VALUES (1, :name, :email, :password_hash)"
            ), {
                "name": "Legacy Student",
                "email": "legacy@example.test",
                "password_hash": "already-hashed",
            })

        face_models.upgrade_user_schema(legacy_engine)
        with legacy_engine.connect() as connection:
            row = connection.exec_driver_sql(
                "SELECT name, email FROM users WHERE id = 1"
            ).one()
        self.assertTrue(row[0].startswith("e1:"))
        self.assertTrue(row[1].startswith("e1:"))

        legacy_sessions = sessionmaker(bind=legacy_engine)
        with legacy_sessions() as db:
            user = db.query(User).filter_by(id=1).one()
            self.assertEqual(user.name, "Legacy Student")
            self.assertEqual(user.email, "legacy@example.test")
        legacy_engine.dispose()

    def test_registration_stores_password_as_a_hash(self):
        with (
            patch.object(face_gate, "make_user_engine"),
            patch.object(
                face_gate,
                "get_user_session",
                return_value=self.user_sessions(),
            ),
        ):
            response = self.client.post("/register", data=self._registration_data())

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "registered")
        with self.main_sessions() as db:
            user = db.query(User).filter_by(
                email_lookup_hash=face_gate.email_lookup_hash("new.student@example.test")
            ).one()
            self.assertEqual(user.name, "New Student")
            self.assertEqual(user.roll_number, "A24CS002")
            self.assertEqual(user.branch, "CSE (AI & ML)")
            self.assertEqual(user.academic_year, "1st year")
            self.assertNotEqual(user.password_hash, "StrongPass1!")
            self.assertTrue(face_gate.check_password_hash(user.password_hash, "StrongPass1!"))
            user_db = db.query(UserDb).filter_by(user_id=user.id).one()
            self.assertEqual(user.user_db_path, user_db.db_path)
            self.assertIsNotNone(user.biometric_consent_at)
            registered_user_id = user.id

        with self.user_sessions() as db:
            student_record = db.query(User).filter_by(id=registered_user_id).one()
            self.assertEqual(student_record.roll_number, "A24CS002")
            self.assertEqual(student_record.branch, "CSE (AI & ML)")
            self.assertEqual(student_record.academic_year, "1st year")
            self.assertEqual(student_record.password_hash, "")

    def test_registration_requires_explicit_biometric_consent(self):
        data = self._registration_data()
        data.pop("biometric_consent")

        response = self.client.post("/register", data=data)

        self.assertEqual(response.status_code, 400)
        self.assertIn("Consent is required", response.get_json()["msg"])
        with self.main_sessions() as db:
            self.assertEqual(db.query(User).count(), 1)

    def test_registration_rejects_duplicate_roll_number(self):
        data = self._registration_data()
        data["roll_number"] = "A23CS001"

        response = self.client.post("/register", data=data)

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["status"], "error")
        self.assertIn("Roll number already registered", response.get_json()["msg"])

    def test_successful_login_redirects_to_face_verification(self):
        response = self.client.post("/login", data={
            "username": "test@example.test",
            "password": "ValidPass1!",
            "csrf_token": "test-csrf-token",
        })

        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.headers["Location"].endswith("/verify_face"))
        with self.client.session_transaction() as browser_session:
            self.assertNotIn("username", browser_session)

    def test_registration_html_form_starts_face_enrollment_after_signup(self):
        with (
            patch.object(face_gate, "make_user_engine"),
            patch.object(
                face_gate,
                "get_user_session",
                side_effect=lambda _user_id: self.user_sessions(),
            ),
        ):
            response = self.client.post(
                "/register",
                data=self._registration_data(),
                headers={"Accept": "text/html"},
                follow_redirects=True,
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Capture three photos to create your face profile.", response.data)
        self.assertIn(b"Account created.", response.data)
        with self.main_sessions() as db:
            registered_user = db.query(User).filter_by(
                email_lookup_hash=face_gate.email_lookup_hash("new.student@example.test")
            ).one()
        with self.client.session_transaction() as browser_session:
            self.assertEqual(browser_session["user_id"], registered_user.id)
            self.assertEqual(browser_session["role"], "student")
            self.assertFalse(browser_session["face_verified"])

    def test_invalid_html_registration_returns_to_form_with_error(self):
        response = self.client.post(
            "/register",
            data={
                "name": "New Student",
                "email": "new.student@example.test",
                "csrf_token": "test-csrf-token",
            },
            headers={"Accept": "text/html"},
            follow_redirects=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"All fields are required.", response.data)

    def test_signup_forms_use_native_password_manager_submission(self):
        register_page = self.client.get("/register")
        login_page = self.client.get("/login")

        self.assertIn(
            b'<form id="register-form" method="post" action="/register" autocomplete="on" data-student-signup-form>',
            register_page.data,
        )
        self.assertIn(b'autocomplete="username"', register_page.data)
        self.assertIn(b'autocomplete="new-password"', register_page.data)
        self.assertIn(
            b'<form id="signup-form" method="post" action="/register" autocomplete="on" data-student-signup-form>',
            login_page.data,
        )
        for page in (register_page, login_page):
            self.assertIn(b'name="roll_number"', page.data)
            self.assertIn(b'name="branch"', page.data)
            self.assertIn(b'name="academic_year"', page.data)
            self.assertIn(b'name="biometric_consent"', page.data)
            self.assertIn(b"Suggest a strong password", page.data)
            self.assertIn(b"A capital letter", page.data)

    def test_failed_login_shows_forgot_password_link(self):
        response = self.client.post("/login", data={
            "username": "test@example.test",
            "password": "WrongPass1!",
            "csrf_token": "test-csrf-token",
        }, follow_redirects=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Forgot password?", response.data)
        self.assertIn(b"/forgot-password", response.data)

    def test_signed_in_student_can_change_password_without_email(self):
        response = self.client.post("/account/password", data={
            "current_password": "ValidPass1!",
            "new_password": "NewStrongPass2!",
            "confirm_password": "NewStrongPass2!",
            "csrf_token": "test-csrf-token",
        })

        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.headers["Location"].endswith("/login"))
        with self.main_sessions() as db:
            user = db.query(User).filter_by(
                email_lookup_hash=face_gate.email_lookup_hash("test@example.test")
            ).one()
            self.assertTrue(
                face_gate.check_password_hash(user.password_hash, "NewStrongPass2!")
            )

    def test_password_change_rejects_an_incorrect_current_password(self):
        response = self.client.post("/account/password", data={
            "current_password": "WrongPass1!",
            "new_password": "NewStrongPass2!",
            "confirm_password": "NewStrongPass2!",
            "csrf_token": "test-csrf-token",
        })

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Current password is incorrect", response.data)
        with self.main_sessions() as db:
            user = db.query(User).filter_by(
                email_lookup_hash=face_gate.email_lookup_hash("test@example.test")
            ).one()
            self.assertTrue(face_gate.check_password_hash(user.password_hash, "ValidPass1!"))

    def test_password_entry_forms_offer_show_hide_controls(self):
        login_page = self.client.get("/login")
        register_page = self.client.get("/register")

        self.assertEqual(login_page.data.count(b"data-password-toggle"), 2)
        self.assertEqual(register_page.data.count(b"data-password-toggle"), 1)

    def test_password_reset_token_is_single_use_and_updates_password(self):
        token = "a" * 43
        with (
            patch.object(face_gate.secrets, "token_urlsafe", return_value=token),
            patch.object(face_gate, "send_password_reset_email") as send_email,
        ):
            request_response = self.client.post("/forgot-password", data={
                "email": "test@example.test",
                "csrf_token": "test-csrf-token",
            })

        self.assertEqual(request_response.status_code, 200)
        self.assertIn(b"If an account exists for that email", request_response.data)
        send_email.assert_called_once()
        with self.main_sessions() as db:
            user = db.query(User).filter_by(
                email_lookup_hash=face_gate.email_lookup_hash("test@example.test")
            ).one()
            self.assertEqual(
                user.password_reset_token_hash,
                face_gate.password_reset_token_digest(token),
            )
            self.assertNotEqual(user.password_reset_token_hash, token)

        reset_page = self.client.get(f"/reset-password/{token}")
        self.assertEqual(reset_page.status_code, 200)
        self.assertEqual(reset_page.data.count(b"data-password-toggle"), 2)

        reset_response = self.client.post(f"/reset-password/{token}", data={
            "password": "NewStrongPass2!",
            "confirm_password": "NewStrongPass2!",
            "csrf_token": "test-csrf-token",
        })
        self.assertEqual(reset_response.status_code, 302)
        self.assertTrue(reset_response.headers["Location"].endswith("/login"))
        with self.main_sessions() as db:
            user = db.query(User).filter_by(
                email_lookup_hash=face_gate.email_lookup_hash("test@example.test")
            ).one()
            self.assertTrue(
                face_gate.check_password_hash(user.password_hash, "NewStrongPass2!")
            )
            self.assertIsNone(user.password_reset_token_hash)
            self.assertIsNone(user.password_reset_expires_at)

        expired_response = self.client.get(f"/reset-password/{token}")
        self.assertEqual(expired_response.status_code, 400)
        self.assertIn(b"invalid or has expired", expired_response.data)

    def test_password_reset_request_does_not_disclose_unknown_email(self):
        with patch.object(face_gate, "send_password_reset_email") as send_email:
            response = self.client.post("/forgot-password", data={
                "email": "unknown@example.test",
                "csrf_token": "test-csrf-token",
            })

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"If an account exists for that email", response.data)
        send_email.assert_not_called()

    def test_expired_password_reset_token_is_rejected(self):
        token = "b" * 43
        with self.main_sessions() as db:
            user = db.query(User).filter_by(
                email_lookup_hash=face_gate.email_lookup_hash("test@example.test")
            ).one()
            user.password_reset_token_hash = face_gate.password_reset_token_digest(token)
            user.password_reset_expires_at = face_gate.utcnow() - face_gate.datetime.timedelta(seconds=1)
            db.commit()

        response = self.client.get(f"/reset-password/{token}")

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"invalid or has expired", response.data)

    def test_google_signin_is_removed(self):
        response = self.client.get("/login")
        register_response = self.client.get("/register")

        self.assertEqual(response.status_code, 200)
        self.assertNotIn(b"Continue with Google", response.data)
        self.assertNotIn(b"Continue with Google", register_response.data)
        self.assertEqual(self.client.get("/auth/google").status_code, 404)

    def test_user_database_uses_configured_data_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            data_directory = Path(directory)
            with patch.object(face_models, "DATA_DIR", data_directory):
                engine = face_models.make_user_engine(88)
                engine.dispose()
                another_engine = face_models.make_user_engine(89)
                another_engine.dispose()

            self.assertTrue((data_directory / "instance" / "user_88.db").is_file())
            self.assertTrue((data_directory / "instance" / "user_89.db").is_file())
            self.assertNotEqual(
                (data_directory / "instance" / "user_88.db").resolve(),
                (data_directory / "instance" / "user_89.db").resolve(),
            )

    def test_enrollment_requires_three_photos(self):
        response = self.client.post("/verify_face", data={
            "image": "test-image",
            "csrf_token": "test-csrf-token",
            "biometric_consent": "yes",
        })

        self.assertEqual(response.status_code, 400)
        self.assertIn("three camera photos", response.get_json()["error"])
        with self.user_sessions() as db:
            self.assertIsNone(db.query(User).filter_by(id=71).first())

    def test_gate_offers_three_photo_enrollment_for_new_student(self):
        response = self.client.get("/verify_face")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Capture 3 enrollment photos", response.data)
        self.assertIn(b'role="status" aria-live="polite"', response.data)
        self.assertIn(b'class="face-oval"', response.data)
        self.assertIn(b'id="capture-progress"', response.data)
        self.assertIn(b'id="math-guide-after-enrollment" hidden', response.data)

    def test_math_guide_is_available_after_enrollment_before_verification(self):
        enrollment = self.client.post("/verify_face", data=self._enrollment_data())
        self.assertEqual(enrollment.get_json()["status"], "enrolled")

        response = self.client.get("/verify_face")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'id="math-guide-after-enrollment"', response.data)
        self.assertNotIn(b'id="math-guide-after-enrollment" hidden', response.data)
        for target in (
            "math-title",
            "math-pixels",
            "math-coordinates",
            "math-normalised-template",
            "math-cosine-threshold",
        ):
            self.assertIn(f'id="{target}"'.encode(), response.data)

        home_response = self.client.get("/")
        self.assertEqual(home_response.status_code, 302)
        self.assertIn("/verify_face", home_response.headers["Location"])

    def test_homepage_pipeline_buttons_target_their_lesson_sections(self):
        with self.client.session_transaction() as browser_session:
            browser_session["face_verified"] = True

        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        for target in (
            "math-pixels",
            "math-coordinates",
            "math-normalised-template",
            "math-cosine-threshold",
        ):
            self.assertIn(f'data-math-target="{target}"'.encode(), response.data)
            self.assertIn(f'id="{target}"'.encode(), response.data)

    def test_enrollment_then_verification_survives_session_expiration(self):
        first_response = self.client.post("/verify_face", data=self._enrollment_data())
        self.assertEqual(first_response.status_code, 200)
        self.assertEqual(first_response.get_json()["status"], "enrolled")
        self.assertFalse(first_response.get_json()["verified"])
        stored_photos = Path(face_gate.FACIAL_DATA_DIR) / "student_71"
        self.assertEqual(
            sorted(path.name for path in stored_photos.iterdir()),
            [
                "enrollment_1.jpg.enc",
                "enrollment_2.jpg.enc",
                "enrollment_3.jpg.enc",
            ],
        )
        self.assertFalse(
            (stored_photos / "enrollment_1.jpg.enc").read_bytes().startswith(b"\xff\xd8")
        )

        second_response = self.client.post("/verify_face", data={
            "image": "test-image",
            "csrf_token": "test-csrf-token",
            "biometric_consent": "yes",
        })
        self.assertEqual(second_response.status_code, 200)
        self.assertEqual(second_response.get_json()["status"], "grant")
        self.assertTrue(second_response.get_json()["verified"])
        self.assertEqual(len(list(stored_photos.iterdir())), 3)

        with self.main_sessions() as db:
            user = db.query(User).filter_by(id=71).one()
            self.assertTrue(user.face_verified)
            self.assertIsNotNone(user.biometric_consent_at)
            self.assertIsNone(user.face_weights_json)
            self.assertEqual(db.query(face_gate.Attendance).filter_by(user_id=71).count(), 1)

        with self.user_sessions() as db:
            user = db.query(User).filter_by(id=71).one()
            self.assertTrue(user.face_weights_json.startswith("f1:"))
            self.assertEqual(user.roll_number, "A23CS001")
            self.assertEqual(user.branch, "CSE (AI & ML)")
            self.assertEqual(user.academic_year, "2nd year")

    def test_student_biometric_deletion_removes_enrollment_photos(self):
        enrollment = self.client.post("/verify_face", data=self._enrollment_data())
        self.assertEqual(enrollment.get_json()["status"], "enrolled")

        response = self.client.post("/account/biometrics/delete", data={
            "csrf_token": "test-csrf-token",
        })

        self.assertEqual(response.status_code, 302)
        self.assertFalse((Path(face_gate.FACIAL_DATA_DIR) / "student_71").exists())
        with self.user_sessions() as db:
            user = db.query(User).filter_by(id=71).one()
            self.assertIsNone(user.face_weights_json)
            self.assertIsNone(user.biometric_consent_at)

    def test_face_verification_requires_explicit_consent(self):
        response = self.client.post("/verify_face", data={
            "image": "test-image",
            "csrf_token": "test-csrf-token",
        })
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["status"], "error")

    def test_denied_match_does_not_mark_attendance(self):
        with patch.object(
            face_gate,
            "project_face",
            side_effect=[
                np.array([1.0, 0.0], dtype=np.float32),
                np.array([1.0, 0.0], dtype=np.float32),
                np.array([1.0, 0.0], dtype=np.float32),
                np.array([0.0, 1.0], dtype=np.float32),
            ],
        ):
            enrolled = self.client.post("/verify_face", data=self._enrollment_data())
            denied = self.client.post("/verify_face", data={
                "image": "test-image",
                "csrf_token": "test-csrf-token",
                "biometric_consent": "yes",
            })

        self.assertEqual(enrolled.get_json()["status"], "enrolled")
        self.assertEqual(denied.get_json()["status"], "deny")
        with self.main_sessions() as db:
            self.assertEqual(db.query(face_gate.Attendance).filter_by(user_id=71).count(), 0)

    def test_verification_fails_closed_when_model_is_missing(self):
        with patch.object(face_gate, "MODEL_FILE", Path(self.model_directory.name) / "missing.npz"):
            response = self.client.post("/verify_face", data=self._enrollment_data())

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json()["status"], "error")

    def test_admin_training_page_loads_when_model_is_missing(self):
        with self.main_sessions() as db:
            user = db.query(face_gate.User).filter_by(id=71).first()
            user.role = "admin"
            db.commit()

        with self.client.session_transaction() as browser_session:
            browser_session["role"] = "admin"

        with patch.object(face_gate, "MODEL_FILE", Path(self.model_directory.name) / "missing.npz"):
            response = self.client.get("/admin/training")

        self.assertEqual(response.status_code, 200)
        body = response.get_data(as_text=True)
        self.assertIn("Not trained", body)
        self.assertIn("Not set (default 0.80)", body)

    def test_admin_training_page_counts_encrypted_photos(self):
        with self.main_sessions() as db:
            user = db.query(face_gate.User).filter_by(id=71).first()
            user.role = "admin"
            db.commit()

        sample_dir = Path(self.face_directory.name) / "member-01"
        sample_dir.mkdir(parents=True, exist_ok=True)
        (sample_dir / "photo_1.jpg.enc").write_bytes(b"p1:encrypted")
        (sample_dir / "photo_2.png").write_bytes(b"plain")

        import train

        with patch.object(train, "FACES_DIR", sample_dir.parent):
            response = self.client.get("/admin/training")

        self.assertEqual(response.status_code, 200)
        body = response.get_data(as_text=True)
        self.assertIn("member-01", body)
        self.assertIn("<td>2</td>", body)

    def test_verification_requires_csrf_token(self):
        response = self.client.post("/verify_face", data={"image": "test-image"})
        self.assertEqual(response.status_code, 400)

    def test_admin_access_uses_database_role_not_cookie_role(self):
        with self.client.session_transaction() as browser_session:
            browser_session["role"] = "admin"

        response = self.client.get("/admin")
        self.assertEqual(response.status_code, 403)

    def test_csv_cells_escape_spreadsheet_formulas(self):
        self.assertEqual(face_gate.safe_csv_cell("=1+1"), "'=1+1")
        self.assertEqual(face_gate.safe_csv_cell("Student Name"), "Student Name")

    def test_signup_pages_and_backend_include_requested_branches(self):
        requested = [
            "AIAGAI",
            "AIDE",
            "AIML",
            "CSE",
            "CSE (Data Science)",
            "Full Stack",
            "QE",
            "GAI",
        ]
        for path in ("/login", "/register"):
            html = self.client.get(path).get_data(as_text=True)
            for branch in requested:
                self.assertIn(f'<option value="{branch}">{branch}</option>', html)

        for idx, branch in enumerate(requested, start=1):
            csrf_token = "test-csrf-token"
            with self.client.session_transaction() as browser_session:
                browser_session["_csrf_token"] = csrf_token
            with (
                patch.object(face_gate, "make_user_engine", return_value=self.user_engine),
                patch.object(face_gate, "get_user_session", side_effect=lambda _uid: self.user_sessions()),
            ):
                response = self.client.post("/register", data={
                    "csrf_token": csrf_token,
                    "name": f"Branch Student {idx}",
                    "roll_number": f"BR{idx:03d}",
                    "branch": branch,
                    "academic_year": "1st year",
                    "email": f"branch{idx}@example.com",
                    "password": "Strong!Password1",
                    "biometric_consent": "yes",
                }, headers={"Accept": "application/json"})
            self.assertEqual(response.status_code, 200, branch)
            self.assertEqual(response.get_json()["status"], "registered", branch)


if __name__ == "__main__":
    unittest.main()
