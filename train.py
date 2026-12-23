import argparse
import io
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from data_protection import decrypt_face_photo, encrypt_face_photo
from models import FACIAL_DATA_DIR

BASE_DIR = Path(__file__).resolve().parent
FACES_DIR = FACIAL_DATA_DIR
MODEL_FILE = Path(
    os.environ.get("FACE_GATE_MODEL_FILE", BASE_DIR / "eigenface_model.npz")
).expanduser().resolve()
IMAGE_SIZE = (64, 64)
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_face_detector():
    return None


def is_supported_face_image(path):
    filename = path.name.lower()
    return any(
        filename.endswith(extension) or filename.endswith(f"{extension}.enc")
        for extension in SUPPORTED_EXTENSIONS
    )


def face_vector(image_path, detector):
    try:
        image_bytes = image_path.read_bytes()
        if image_path.name.lower().endswith(".enc"):
            image_bytes = decrypt_face_photo(image_bytes)
    except (OSError, ValueError) as error:
        raise ValueError("Image is invalid or could not be decrypted.") from error

    try:
        with Image.open(io.BytesIO(image_bytes)) as decoded:
            width, height = decoded.size
            if (
                width < 64
                or height < 64
                or width > 4096
                or height > 4096
                or width * height > 12_000_000
            ):
                raise ValueError("Image dimensions are outside the allowed range.")
            decoded.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Image is invalid or unreadable.") from error

    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image could not be read.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face = cv2.resize(gray, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    face = cv2.equalizeHist(face)
    return face.astype(np.float32).reshape(-1) / 255.0


def collect_faces(detector, faces_dir=None, skip_empty=False):
    faces_dir = faces_dir or FACES_DIR
    if not faces_dir.is_dir():
        raise FileNotFoundError(f"Training folder not found: {faces_dir}")

    vectors = []
    labels = []
    user_directories = sorted(path for path in faces_dir.iterdir() if path.is_dir())
    if not user_directories:
        raise ValueError(f"Add a subfolder per user under {faces_dir}.")

    for user_directory in user_directories:
        image_paths = sorted(
            path
            for path in user_directory.iterdir()
            if path.is_file() and is_supported_face_image(path)
        )
        if not image_paths:
            message = f"No supported face photos found in {user_directory}."
            if skip_empty:
                print(f"Skipping {message}")
                continue
            raise ValueError(message)

        user_count = 0
        for image_path in image_paths:
            try:
                vectors.append(face_vector(image_path, detector))
            except ValueError as error:
                print(f"Skipping {image_path}: {error}")
                continue
            labels.append(user_directory.name)
            user_count += 1

        if user_count == 0:
            message = f"No usable face photos found in {user_directory}."
            if skip_empty:
                print(f"Skipping {message}")
                continue
            raise ValueError(message)

    if len(vectors) < 2:
        raise ValueError("At least two usable face photos are required to train the model.")
    return np.asarray(vectors, dtype=np.float32), np.asarray(labels, dtype=str)


def encrypt_existing_face_photos(faces_dir=None):
    faces_dir = faces_dir or FACES_DIR
    if not faces_dir.is_dir():
        raise FileNotFoundError(f"Training folder not found: {faces_dir}")

    encrypted_count = 0
    image_paths = sorted(
        path
        for path in faces_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    for image_path in image_paths:
        plaintext = image_path.read_bytes()
        encrypted_path = image_path.with_name(image_path.name + ".enc")
        if encrypted_path.exists():
            if decrypt_face_photo(encrypted_path.read_bytes()) != plaintext:
                raise ValueError("Existing encrypted photo does not match its source.")
            image_path.unlink()
            encrypted_count += 1
            continue

        encrypted = encrypt_face_photo(plaintext)
        if decrypt_face_photo(encrypted) != plaintext:
            raise RuntimeError("Encrypted photo verification failed.")
        temporary_path = encrypted_path.with_name(encrypted_path.name + ".tmp")
        try:
            with temporary_path.open("wb") as output:
                output.write(encrypted)
                output.flush()
                os.fsync(output.fileno())
            if decrypt_face_photo(temporary_path.read_bytes()) != plaintext:
                raise RuntimeError("Encrypted photo verification failed.")
            os.replace(temporary_path, encrypted_path)
            image_path.unlink()
            encrypted_count += 1
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
    return encrypted_count


def train_model(components_count, threshold, faces_dir=None, skip_empty=False):
    vectors, labels = collect_faces(
        load_face_detector(),
        faces_dir=faces_dir,
        skip_empty=skip_empty,
    )
    mean_face = vectors.mean(axis=0)
    centered = vectors - mean_face

    gram_matrix = centered @ centered.T
    eigenvalues, eigenvectors = np.linalg.eigh(gram_matrix)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    positive = eigenvalues > max(float(eigenvalues[0]), 1.0) * 1e-10
    eigenvalues = eigenvalues[positive][:components_count]
    eigenvectors = eigenvectors[:, positive][:, :components_count]
    if eigenvalues.size == 0:
        raise ValueError("The training photos do not contain enough visual variation.")

    components = centered.T @ eigenvectors
    components /= np.sqrt(eigenvalues)[None, :]
    np.savez_compressed(
        MODEL_FILE,
        mean_face=mean_face,
        components=components,
        threshold=np.float32(threshold),
    )
    print(f"Trained on {len(vectors)} photos across {len(set(labels))} users.")
    print(f"Model saved to {MODEL_FILE}")
    print(f"Cosine similarity threshold: {threshold:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Train the Eigenface model from one photo folder per student.")
    parser.add_argument("--components", type=int, default=15, help="Maximum number of Eigenfaces (default: 15).")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.80,
        help="Minimum cosine similarity required to verify a face (default: 0.80).",
    )
    parser.add_argument(
        "--faces-dir",
        type=Path,
        default=FACES_DIR,
        help=f"Folder containing one subfolder per student (default: {FACES_DIR}).",
    )
    parser.add_argument(
        "--encrypt-existing-photos",
        action="store_true",
        help="Encrypt plaintext facial photos in the dataset without retraining.",
    )
    empty_folder_group = parser.add_mutually_exclusive_group()
    empty_folder_group.add_argument(
        "--skip-empty",
        dest="skip_empty",
        action="store_true",
        help="Skip student folders with no usable photos (default).",
    )
    empty_folder_group.add_argument(
        "--fail-on-empty",
        dest="skip_empty",
        action="store_false",
        help="Fail if any student folder has no usable photos.",
    )
    parser.set_defaults(skip_empty=True)
    args = parser.parse_args()
    if args.encrypt_existing_photos:
        encrypted_count = encrypt_existing_face_photos(args.faces_dir)
        print(f"Encrypted {encrypted_count} existing facial photos.")
        return
    if args.components < 1:
        parser.error("--components must be at least 1.")
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1.")

    train_model(
        args.components,
        args.threshold,
        faces_dir=args.faces_dir,
        skip_empty=args.skip_empty,
    )


if __name__ == "__main__":
    main()
