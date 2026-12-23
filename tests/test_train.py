import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import train
from data_protection import decrypt_face_photo, encrypt_face_photo


class CollectFacesTest(unittest.TestCase):
    def test_existing_photos_are_encrypted_and_still_trainable(self):
        with tempfile.TemporaryDirectory() as directory:
            faces_dir = Path(directory)
            member_dir = faces_dir / "member-01"
            member_dir.mkdir()
            image = np.full((64, 64, 3), 120, dtype=np.uint8)
            encoded_ok, encoded = train.cv2.imencode(".jpg", image)
            self.assertTrue(encoded_ok)
            source = member_dir / "photo.jpg"
            original_bytes = encoded.tobytes()
            source.write_bytes(original_bytes)

            encrypted_count = train.encrypt_existing_face_photos(faces_dir)
            encrypted_path = member_dir / "photo.jpg.enc"

            self.assertEqual(encrypted_count, 1)
            self.assertFalse(source.exists())
            self.assertFalse(encrypted_path.read_bytes().startswith(b"\xff\xd8"))
            self.assertEqual(decrypt_face_photo(encrypted_path.read_bytes()), original_bytes)
            self.assertEqual(train.face_vector(encrypted_path, None).shape, (4096,))

    def test_collect_faces_accepts_encrypted_images(self):
        with tempfile.TemporaryDirectory() as directory:
            faces_dir = Path(directory)
            member_dir = faces_dir / "member-01"
            member_dir.mkdir()
            image = np.full((64, 64, 3), 120, dtype=np.uint8)
            encoded_ok, encoded = train.cv2.imencode(".jpg", image)
            self.assertTrue(encoded_ok)
            for index in range(2):
                (member_dir / f"photo-{index}.jpg.enc").write_bytes(
                    encrypt_face_photo(encoded.tobytes())
                )

            vectors, labels = train.collect_faces(
                None,
                faces_dir=faces_dir,
            )

        self.assertEqual(vectors.shape, (2, 4096))
        self.assertEqual(labels.tolist(), ["member-01", "member-01"])

    def test_skip_empty_reports_empty_student_folders(self):
        with tempfile.TemporaryDirectory() as directory:
            faces_dir = Path(directory)
            for label in ("mem--1", "mem--2"):
                member_dir = faces_dir / label
                member_dir.mkdir()
                (member_dir / "photo.jpg").write_bytes(b"placeholder")
            (faces_dir / "mem--5").mkdir()

            with patch.object(
                train,
                "face_vector",
                return_value=np.array([1.0, 0.0], dtype=np.float32),
            ), patch("builtins.print") as print_message:
                vectors, labels = train.collect_faces(
                    None,
                    faces_dir=faces_dir,
                    skip_empty=True,
                )

        self.assertEqual(vectors.shape, (2, 2))
        self.assertEqual(set(labels), {"mem--1", "mem--2"})
        print_message.assert_called_once_with(
            f"Skipping No supported face photos found in {faces_dir / 'mem--5'}."
        )

    def test_empty_student_folder_is_an_error_without_skip_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            faces_dir = Path(directory)
            (faces_dir / "mem--5").mkdir()

            with self.assertRaisesRegex(ValueError, "No supported face photos found"):
                train.collect_faces(None, faces_dir=faces_dir)


if __name__ == "__main__":
    unittest.main()
