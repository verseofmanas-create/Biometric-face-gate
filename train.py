import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


BASE_DIR = Path(__file__).resolve().parent
FACES_DIR = BASE_DIR / "my_faces"
MODEL_FILE = BASE_DIR / "eigenface_model.npz"
IMAGE_SIZE = (64, 64)
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_face_detector():
    return None


def face_vector(image_path, detector):
    try:
        with Image.open(image_path) as decoded:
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

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Image could not be read.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face = cv2.resize(gray, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    face = cv2.equalizeHist(face)
    return face.astype(np.float32).reshape(-1) / 255.0


def collect_faces(detector):
    if not FACES_DIR.is_dir():
        raise FileNotFoundError(f"Training folder not found: {FACES_DIR}")

    vectors = []
    labels = []
    user_directories = sorted(path for path in FACES_DIR.iterdir() if path.is_dir())
    if not user_directories:
        raise ValueError(f"Add a subfolder per user under {FACES_DIR}.")

    for user_directory in user_directories:
        image_paths = sorted(
            path
            for path in user_directory.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not image_paths:
            raise ValueError(f"No supported face photos found in {user_directory}.")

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
            raise ValueError(f"No usable face photos found in {user_directory}.")

    if len(vectors) < 2:
        raise ValueError("At least two usable face photos are required to train the model.")
    return np.asarray(vectors, dtype=np.float32), np.asarray(labels, dtype=str)


def train_model(components_count, threshold):
    vectors, labels = collect_faces(load_face_detector())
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
    parser = argparse.ArgumentParser(description="Train the Eigenface model from my_faces/<username>/ photos.")
    parser.add_argument("--components", type=int, default=15, help="Maximum number of Eigenfaces (default: 15).")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.80,
        help="Minimum cosine similarity required to verify a face (default: 0.80).",
    )
    args = parser.parse_args()
    if args.components < 1:
        parser.error("--components must be at least 1.")
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1.")

    train_model(args.components, args.threshold)


if __name__ == "__main__":
    main()
