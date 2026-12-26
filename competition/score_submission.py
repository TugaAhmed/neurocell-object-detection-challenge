
"""Decrypt, validate, and score an object-detection submission."""

from __future__ import annotations

import argparse
import io
import json
import zipfile

from pathlib import Path

import numpy as np

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from validate_submission import validate_zip_bytes


MAGIC = b"NOBJ1"

MAX_ENCRYPTED_BYTES = 250 * 1024**2

IOU_THRESHOLDS = np.arange(0.50, 0.951, 0.05)

MAX_DETECTIONS_PER_IMAGE = 100


# ==========================================
# DECRYPTION
# ==========================================

def decrypt_submission(encrypted_path: Path, private_key_path: Path):

    if encrypted_path.stat().st_size > MAX_ENCRYPTED_BYTES:
        raise ValueError(
            "Encrypted submission exceeds the size limit."
        )

    private_key = serialization.load_pem_private_key(
        private_key_path.read_bytes(),
        password=None
    )

    data = encrypted_path.read_bytes()

    if not data.startswith(MAGIC):
        raise ValueError(
            "Unrecognized encrypted submission format."
        )

    offset = len(MAGIC)

    if len(data) < offset + 2:
        raise ValueError(
            "Truncated encrypted submission."
        )

    key_length = int.from_bytes(
        data[offset:offset + 2],
        "big"
    )

    offset += 2

    if (
        key_length <= 0
        or len(data) < offset + key_length + 12 + 16
    ):
        raise ValueError(
            "Invalid encrypted submission structure."
        )

    encrypted_key = data[offset:offset + key_length]
    offset += key_length

    nonce = data[offset:offset + 12]
    offset += 12

    ciphertext = data[offset:]

    aes_key = private_key.decrypt(
        encrypted_key,
        padding.OAEP(
            mgf=padding.MGF1(
                algorithm=hashes.SHA256()
            ),
            algorithm=hashes.SHA256(),
            label=None
        )
    )

    return AESGCM(aes_key).decrypt(
        nonce,
        ciphertext,
        MAGIC
    )


# ==========================================
# ANNOTATION LOADING
# ==========================================

def load_ground_truth(test_annotations_dir):

    annotations = {}

    for path in sorted(
        Path(test_annotations_dir).glob("*.json")
    ):

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        image_name = data["image"]

        if image_name in annotations:
            raise ValueError(
                f"Duplicate ground-truth image: {image_name}"
            )

        if data["width"] <= 0 or data["height"] <= 0:
            raise ValueError(
                f"Invalid dimensions in {path.name}"
            )

        boxes = []

        for obj in data["annotations"]:

            if obj["class_id"] != 0:
                raise ValueError(
                    f"Unexpected ground-truth class in {path.name}"
                )

            x, y, w, h = map(float, obj["bbox"])

            if (
                not np.isfinite([x, y, w, h]).all()
                or w <= 0 or h <= 0
                or x < 0 or y < 0
                or x + w > data["width"] + 1e-4
                or y + h > data["height"] + 1e-4
            ):
                raise ValueError(
                    f"Invalid ground-truth box in {path.name}"
                )

            boxes.append([
                x,
                y,
                x + w,
                y + h
            ])

        annotations[image_name] = {
            "boxes": np.asarray(
                boxes, dtype=np.float64
            ).reshape(-1, 4),
            "width": data["width"],
            "height": data["height"]
        }

    if not annotations:
        raise ValueError(
            "No private ground-truth annotations found."
        )

    return annotations


# ==========================================
# PREDICTION LOADING
# ==========================================

def load_predictions(zip_bytes):

    predictions = {}

    with zipfile.ZipFile(
        io.BytesIO(zip_bytes), "r"
    ) as archive:

        for filename in sorted(archive.namelist()):

            data = json.loads(
                archive.read(filename).decode("utf-8")
            )

            image_name = data["image"]

            if image_name in predictions:
                raise ValueError(
                    f"Duplicate prediction image: {image_name}"
                )

            boxes = []
            scores = []

            for obj in data["predictions"]:

                x, y, w, h = map(
                    float, obj["bbox"]
                )

                boxes.append([
                    x,
                    y,
                    x + w,
                    y + h
                ])

                scores.append(
                    float(obj["confidence"])
                )

            predictions[image_name] = {
                "boxes": np.asarray(
                    boxes, dtype=np.float64
                ).reshape(-1, 4),
                "scores": np.asarray(
                    scores, dtype=np.float64
                )
            }

    return predictions


# ==========================================
# IOU
# ==========================================

def calculate_iou(box, boxes):

    if len(boxes) == 0:
        return np.zeros(0, dtype=np.float64)

    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])

    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    intersection = (
        np.maximum(0, x2 - x1)
        * np.maximum(0, y2 - y1)
    )

    area_box = (
        (box[2] - box[0])
        * (box[3] - box[1])
    )

    area_boxes = (
        (boxes[:, 2] - boxes[:, 0])
        * (boxes[:, 3] - boxes[:, 1])
    )

    union = area_box + area_boxes - intersection

    return intersection / np.maximum(union, 1e-12)


# ==========================================
# AVERAGE PRECISION
# ==========================================

def calculate_ap(predictions, ground_truth, iou_threshold):

    total_ground_truth = sum(
        len(item["boxes"])
        for item in ground_truth.values()
    )

    if total_ground_truth == 0:
        return 0.0

    detections = []

    for image_name, prediction in predictions.items():

        boxes = prediction["boxes"]
        scores = prediction["scores"]

        order = np.argsort(-scores)[:MAX_DETECTIONS_PER_IMAGE]

        for index in order:

            detections.append((
                float(scores[index]),
                image_name,
                boxes[index]
            ))

    if not detections:
        return 0.0

    detections.sort(
        key=lambda item: item[0],
        reverse=True
    )

    matched = {
        name: np.zeros(
            len(item["boxes"]),
            dtype=bool
        )
        for name, item in ground_truth.items()
    }

    true_positives = []
    false_positives = []

    for confidence, image_name, prediction_box in detections:

        gt_boxes = ground_truth[image_name]["boxes"]

        if len(gt_boxes) == 0:

            true_positives.append(0)
            false_positives.append(1)
            continue

        ious = calculate_iou(
            prediction_box,
            gt_boxes
        )

        # Highest-IoU unmatched ground-truth object
        order = np.argsort(-ious)

        match = None

        for gt_index in order:

            if (
                ious[gt_index] >= iou_threshold
                and not matched[image_name][gt_index]
            ):
                match = gt_index
                break

        if match is not None:

            matched[image_name][match] = True

            true_positives.append(1)
            false_positives.append(0)

        else:

            true_positives.append(0)
            false_positives.append(1)

    tp = np.cumsum(true_positives)
    fp = np.cumsum(false_positives)

    recalls = tp / total_ground_truth
    precisions = tp / np.maximum(tp + fp, 1e-12)

    # Precision envelope
    precisions = np.maximum.accumulate(
        precisions[::-1]
    )[::-1]

    recall_points = np.linspace(0, 1, 101)

    interpolated_precision = []

    for recall_point in recall_points:

        eligible = precisions[recalls >= recall_point]

        if len(eligible):
            interpolated_precision.append(
                np.max(eligible)
            )
        else:
            interpolated_precision.append(0.0)

    return float(
        np.mean(interpolated_precision)
    )


# ==========================================
# MEAN AVERAGE PRECISION
# ==========================================

def calculate_map(predictions, ground_truth):

    scores = {}

    for threshold in IOU_THRESHOLDS:

        ap = calculate_ap(
            predictions,
            ground_truth,
            float(threshold)
        )

        scores[f"AP@{threshold:.2f}"] = ap

    mean_ap = float(
        np.mean(list(scores.values()))
    )

    return mean_ap, scores


# ==========================================
# COMPLETE EVALUATION
# ==========================================

def score_zip_bytes(
    zip_bytes: bytes,
    test_images_dir: Path,
    test_annotations_dir: Path
):

    count = validate_zip_bytes(
        zip_bytes,
        test_images_dir
    )

    ground_truth = load_ground_truth(
        test_annotations_dir
    )

    predictions = load_predictions(
        zip_bytes
    )

    if set(predictions) != set(ground_truth):
        raise ValueError(
            "Prediction filenames do not match private annotations."
        )

    mean_ap, ap_scores = calculate_map(
        predictions,
        ground_truth
    )

    return mean_ap, ap_scores, count


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--submission",
        required=True
    )

    parser.add_argument(
        "--private-key",
        required=True
    )

    parser.add_argument(
        "--test-images",
        required=True
    )

    parser.add_argument(
        "--test-annotations",
        required=True
    )

    args = parser.parse_args()

    zip_bytes = decrypt_submission(
        Path(args.submission),
        Path(args.private_key)
    )

    mean_ap, ap_scores, count = score_zip_bytes(
        zip_bytes,
        Path(args.test_images),
        Path(args.test_annotations)
    )

    result = {
        "map_50_95": round(mean_ap, 6),
        "ap_by_iou": {
            key: round(value, 6)
            for key, value in ap_scores.items()
        },
        "images_scored": count
    }

    print(json.dumps(result))


if __name__ == "__main__":
    main()
