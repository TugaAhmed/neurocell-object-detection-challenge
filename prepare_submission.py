
import argparse
import json
import re
import os
import tempfile
import zipfile

from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from configs import *


# ==========================================
# VALIDATION
# ==========================================

def validate_submission():

    image_files = {
        path.stem: path
        for path in TEST_IMAGES.glob("*.png")
    }

    prediction_files = {
        path.stem: path
        for path in TEST_PREDICTIONS.glob("*.json")
    }

    if not image_files:
        raise ValueError("No test images found.")

    if not prediction_files:
        raise ValueError("No prediction JSON files found.")

    if set(image_files) != set(prediction_files):

        missing = set(image_files) - set(prediction_files)
        extra = set(prediction_files) - set(image_files)

        raise ValueError(
            "Prediction filenames do not match test images.\n"
            f"Missing predictions: {len(missing)}\n"
            f"Extra predictions: {len(extra)}"
        )

    total_detections = 0

    for image_id in sorted(image_files):

        with Image.open(image_files[image_id]) as image:
            image_width, image_height = image.size

        prediction_path = prediction_files[image_id]

        with open(prediction_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if data.get("image") != image_files[image_id].name:
            raise ValueError(
                f"Incorrect image filename in {prediction_path.name}"
            )

        if data.get("width") != image_width or data.get("height") != image_height:
            raise ValueError(
                f"Dimension mismatch for {image_id}"
            )

        if not isinstance(data.get("predictions"), list):
            raise ValueError(
                f"Invalid predictions list: {image_id}"
            )

        for obj in data["predictions"]:

            if obj.get("class_id") != 0:
                raise ValueError(
                    f"Invalid class ID in {prediction_path.name}"
                )

            if "confidence" not in obj:
                raise ValueError(
                    f"Missing confidence score: {prediction_path.name}"
                )

            confidence = float(obj["confidence"])

            if not 0 <= confidence <= 1:
                raise ValueError(
                    f"Invalid confidence score: {prediction_path.name}"
                )

            bbox = obj.get("bbox")

            if not isinstance(bbox, list) or len(bbox) != 4:
                raise ValueError(
                    f"Invalid bounding box: {prediction_path.name}"
                )

            x, y, w, h = map(float, bbox)

            if w <= 0 or h <= 0:
                raise ValueError(
                    f"Invalid bounding-box dimensions: {prediction_path.name}"
                )

            if (
                x < 0 or y < 0
                or x + w > image_width + 1e-3
                or y + h > image_height + 1e-3
            ):
                raise ValueError(
                    f"Bounding box outside image: {prediction_path.name}"
                )

        total_detections += len(data["predictions"])

    print("Submission validation passed.")
    print(f"Test images: {len(image_files)}")
    print(f"Predicted objects: {total_detections}")

    return [
        prediction_files[key]
        for key in sorted(prediction_files)
    ]


# ==========================================
# CREATE ZIP
# ==========================================

def create_zip(prediction_files, zip_path):

    with zipfile.ZipFile(
        zip_path,
        "w",
        compression=zipfile.ZIP_DEFLATED
    ) as archive:

        for prediction_path in prediction_files:

            archive.write(
                prediction_path,
                arcname=prediction_path.name
            )


# ==========================================
# ENCRYPT ZIP
# ==========================================

def encrypt_zip(zip_path, encrypted_path):

    with open(PUBLIC_KEY_PATH, "rb") as file:

        public_key = serialization.load_pem_public_key(
            file.read()
        )

    aes_key = AESGCM.generate_key(bit_length=256)

    nonce = os.urandom(12)

    with open(zip_path, "rb") as file:
        zip_data = file.read()

    encrypted_data = AESGCM(aes_key).encrypt(
        nonce,
        zip_data,
        MAGIC
    )

    encrypted_key = public_key.encrypt(
        aes_key,
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None
        )
    )

    if len(encrypted_key) > 65535:
        raise ValueError("Encrypted key is unexpectedly large.")

    with open(encrypted_path, "wb") as file:

        file.write(MAGIC)
        file.write(len(encrypted_key).to_bytes(2, "big"))
        file.write(encrypted_key)
        file.write(nonce)
        file.write(encrypted_data)


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Prepare and encrypt object detection submission."
    )

    parser.add_argument("--team", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--description", required=True)

    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,50}", args.team):
        raise ValueError(
            "Team name can contain only letters, numbers, _ and -."
        )

    if not PUBLIC_KEY_PATH.exists():
        raise FileNotFoundError(
            f"Public key not found: {PUBLIC_KEY_PATH}"
        )

    prediction_files = validate_submission()

    output_dir = SUBMISSIONS_DIR / args.team
    output_dir.mkdir(parents=True, exist_ok=True)

    encrypted_path = output_dir / "predictions.zip.enc"
    metadata_path = output_dir / "metadata.json"

    with tempfile.TemporaryDirectory() as temp_dir:

        zip_path = Path(temp_dir) / "predictions.zip"

        create_zip(prediction_files, zip_path)

        encrypt_zip(zip_path, encrypted_path)

    metadata = {
        "team": args.team,
        "model": args.model,
        "description": args.description
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nSubmission prepared successfully.")
    print(f"Encrypted predictions: {encrypted_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    # Image is used in validate_submission()
    from PIL import Image
    main()
