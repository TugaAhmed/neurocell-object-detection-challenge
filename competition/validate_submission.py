
"""Validate an object-detection prediction ZIP archive."""

from __future__ import annotations

import argparse
import io
import json
import zipfile

from pathlib import Path, PurePosixPath

from PIL import Image


MAX_ARCHIVE_FILES = 500
MAX_UNCOMPRESSED_BYTES = 2 * 1024**3
MAX_SINGLE_FILE_BYTES = 10 * 1024**2

CLASS_ID = 0


def expected_test_images(test_images_dir):

    paths = sorted(test_images_dir.glob("*.png"))

    if not paths:
        raise ValueError(
            f"No PNG test images found in {test_images_dir}"
        )

    result = {}

    for path in paths:

        if path.stem in result:
            raise ValueError(
                f"Duplicate test image stem: {path.stem}"
            )

        result[path.name] = path

    return result


def validate_prediction(
    prediction,
    filename,
    expected_width,
    expected_height
):

    if not isinstance(prediction, dict):
        raise ValueError(f"Invalid JSON structure: {filename}")

    required = {
        "image",
        "width",
        "height",
        "predictions"
    }

    if not required.issubset(prediction):
        raise ValueError(
            f"Missing required fields in {filename}"
        )

    if prediction["image"] != filename:
        raise ValueError(
            f"Image filename mismatch in {filename}"
        )

    if (
        type(prediction["width"]) is not int
        or type(prediction["height"]) is not int
        or prediction["width"] != expected_width
        or prediction["height"] != expected_height
    ):
        raise ValueError(
            f"Image dimensions mismatch in {filename}"
        )

    detections = prediction["predictions"]

    if not isinstance(detections, list):
        raise ValueError(
            f"'predictions' must be a list in {filename}"
        )

    for detection in detections:

        if not isinstance(detection, dict):
            raise ValueError(
                f"Invalid detection in {filename}"
            )

        if not {"bbox", "class_id", "confidence"}.issubset(detection):
            raise ValueError(
                f"Missing detection fields in {filename}"
            )

        if type(detection["class_id"]) is not int:
            raise ValueError(
                f"Invalid class ID in {filename}"
            )

        if detection["class_id"] != CLASS_ID:
            raise ValueError(
                f"Unsupported class ID in {filename}"
            )

        bbox = detection["bbox"]

        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(
                f"Invalid bounding box in {filename}"
            )

        try:
            x, y, w, h = map(float, bbox)
            confidence = float(detection["confidence"])
        except (TypeError, ValueError):
            raise ValueError(
                f"Non-numeric detection values in {filename}"
            )

        if not all(map(lambda v: __import__("math").isfinite(v), [x, y, w, h, confidence])):
            raise ValueError(
                f"Non-finite detection values in {filename}"
            )

        if (
            w <= 0 or h <= 0
            or x < 0 or y < 0
            or x + w > expected_width + 1e-4
            or y + h > expected_height + 1e-4
        ):
            raise ValueError(
                f"Invalid bounding box in {filename}: {bbox}"
            )

        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                f"Invalid confidence score in {filename}"
            )


def validate_zip_bytes(zip_bytes: bytes, test_images_dir):

    expected = expected_test_images(Path(test_images_dir))

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as archive:

        infos = archive.infolist()

        if len(infos) > MAX_ARCHIVE_FILES:
            raise ValueError("ZIP contains too many files.")

        names = [info.filename for info in infos]

        if len(names) != len(set(names)):
            raise ValueError("ZIP contains duplicate filenames.")

        total_size = sum(info.file_size for info in infos)

        if total_size > MAX_UNCOMPRESSED_BYTES:
            raise ValueError(
                "ZIP exceeds the uncompressed-size limit."
            )

        for info in infos:

            path = PurePosixPath(info.filename)

            if (
                info.is_dir()
                or path.is_absolute()
                or len(path.parts) != 1
                or path.name in ("", ".", "..")
                or path.suffix.lower() != ".json"
            ):
                raise ValueError(
                    f"Invalid ZIP entry: {info.filename}"
                )

            if info.file_size > MAX_SINGLE_FILE_BYTES:
                raise ValueError(
                    f"File too large: {info.filename}"
                )

        expected_names = {
            f"{Path(name).stem}.json"
            for name in expected
        }

        actual_names = set(names)

        if actual_names != expected_names:

            missing = sorted(expected_names - actual_names)
            extra = sorted(actual_names - expected_names)

            raise ValueError(
                "Prediction filenames do not match test images. "
                f"Missing={len(missing)}, extra={len(extra)}"
            )

        for image_filename, image_path in expected.items():

            json_filename = f"{Path(image_filename).stem}.json"

            with Image.open(image_path) as image:
                width, height = image.size

            raw = archive.read(json_filename)

            try:
                prediction = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                raise ValueError(
                    f"Invalid JSON file: {json_filename}"
                ) from exc

            validate_prediction(
                prediction,
                image_filename,
                width,
                height
            )

    return len(expected)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--zip",
        required=True,
        help="Decrypted predictions ZIP"
    )

    parser.add_argument(
        "--test-images",
        required=True
    )

    args = parser.parse_args()

    zip_bytes = Path(args.zip).read_bytes()

    count = validate_zip_bytes(
        zip_bytes,
        Path(args.test_images)
    )

    print(
        f"Submission validation passed: {count} images."
    )


if __name__ == "__main__":
    main()
