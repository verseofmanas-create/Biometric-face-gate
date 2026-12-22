import unittest
from io import BytesIO
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app as face_gate
import models as face_models
from models import Base, User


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

        with self.main_sessions() as db:
            db.add(User(
                id=71,
                name="Test User",
                email="test@example.test",
                password_hash="unused",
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
        ]
        for mocked in self.patches:
            mocked.start()

        self.client = face_gate.app.test_client()
        with self.client.session_transaction() as browser_session:
            browser_session["user_id"] = 71
            browser_session["username"] = "test@example.test"
            browser_session["_csrf_token"] = "test-csrf-token"

    def tearDown(self):
        for mocked in self.patches:
            mocked.stop()
        face_gate.app.config["TESTING"] = self.old_testing
        self.main_engine.dispose()
        self.user_engine.dispose()
        self.model_directory.cleanup()

    def _enrollment_data(self):
        return {
            "images": [
                (BytesIO(b"face-photo"), f"capture-{index}.jpg")
                for index in range(3)
            ],
            "csrf_token": "test-csrf-token",
            "biometric_consent": "yes",
        }

    def test_registration_stores_password_as_a_hash(self):
        with patch.object(face_gate, "make_user_engine"):
            response = self.client.post("/register", data={
                "name": "New Student",
                "email": "new.student@example.test",
                "password": "StrongPass1!",
                "csrf_token": "test-csrf-token",
            })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "registered")
        with self.main_sessions() as db:
            user = db.query(User).filter_by(email="new.student@example.test").one()
            self.assertEqual(user.name, "New Student")
            self.assertNotEqual(user.password_hash, "StrongPass1!")
            self.assertTrue(face_gate.check_password_hash(user.password_hash, "StrongPass1!"))

    def test_user_database_uses_configured_data_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            data_directory = Path(directory)
            with patch.object(face_models, "DATA_DIR", data_directory):
                engine = face_models.make_user_engine(88)
                engine.dispose()

            self.assertTrue((data_directory / "instance" / "user_88.db").is_file())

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
        self.assertIn(b"Capture 3 photos to enroll", response.data)

    def test_enrollment_then_verification_survives_session_expiration(self):
        first_response = self.client.post("/verify_face", data=self._enrollment_data())
        self.assertEqual(first_response.status_code, 200)
        self.assertEqual(first_response.get_json()["status"], "enrolled")
        self.assertFalse(first_response.get_json()["verified"])

        second_response = self.client.post("/verify_face", data={
            "image": "test-image",
            "csrf_token": "test-csrf-token",
            "biometric_consent": "yes",
        })
        self.assertEqual(second_response.status_code, 200)
        self.assertEqual(second_response.get_json()["status"], "grant")
        self.assertTrue(second_response.get_json()["verified"])

        with self.main_sessions() as db:
            user = db.query(User).filter_by(id=71).one()
            self.assertTrue(user.face_verified)
            self.assertIsNotNone(user.biometric_consent_at)
            self.assertIsNone(user.face_weights_json)
            self.assertEqual(db.query(face_gate.Attendance).filter_by(user_id=71).count(), 1)

        with self.user_sessions() as db:
            user = db.query(User).filter_by(id=71).one()
            self.assertTrue(user.face_weights_json.startswith("f1:"))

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


if __name__ == "__main__":
    unittest.main()
