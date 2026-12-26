
import json

import numpy as np

from configs import *


# ==========================================
# IOU
# ==========================================

def calculate_iou(box1, box2):
    """
    Boxes use xyxy format:
    [x_min, y_min, x_max, y_max]
    """

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


# ==========================================
# AP@0.50
# ==========================================

def calculate_ap50(predictions, targets):

    all_detections = []
    total_ground_truth = 0

    matched = []

    for image_index, (prediction, target) in enumerate(
        zip(predictions, targets)
    ):

        pred_boxes = prediction["boxes"]
        pred_scores = prediction["scores"]
        pred_labels = prediction["labels"]

        gt_boxes = target["boxes"]
        gt_labels = target["labels"]

        # Evaluate the single foreground class: label 1
        pred_indices = np.where(pred_labels == 1)[0]
        gt_indices = np.where(gt_labels == 1)[0]

        pred_boxes = pred_boxes[pred_indices]
        pred_scores = pred_scores[pred_indices]

        gt_boxes = gt_boxes[gt_indices]

        total_ground_truth += len(gt_boxes)

        matched.append(
            np.zeros(len(gt_boxes), dtype=bool)
        )

        for box, score in zip(pred_boxes, pred_scores):

            all_detections.append({
                "image_index": image_index,
                "box": box,
                "score": float(score)
            })

    if total_ground_truth == 0:
        raise ValueError("No ground-truth objects found.")

    # Highest-confidence detections first
    all_detections.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    true_positives = []
    false_positives = []

    for detection in all_detections:

        image_index = detection["image_index"]
        pred_box = detection["box"]

        target = targets[image_index]

        gt_boxes = target["boxes"]
        gt_labels = target["labels"]

        gt_indices = np.where(gt_labels == 1)[0]

        best_iou = 0.0
        best_gt_index = None

        for gt_index in gt_indices:

            if matched[image_index][
                np.where(gt_indices == gt_index)[0][0]
            ]:
                continue

            iou = calculate_iou(
                pred_box,
                gt_boxes[gt_index]
            )

            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index

        if best_iou >= IOU_THRESHOLD and best_gt_index is not None:

            position = np.where(
                gt_indices == best_gt_index
            )[0][0]

            matched[image_index][position] = True

            true_positives.append(1)
            false_positives.append(0)

        else:

            true_positives.append(0)
            false_positives.append(1)

    tp = np.cumsum(true_positives)
    fp = np.cumsum(false_positives)

    recalls = tp / total_ground_truth

    precisions = tp / np.maximum(tp + fp, 1e-8)

    # 101-point interpolated AP
    recall_levels = np.linspace(0, 1, 101)

    interpolated_precisions = []

    for recall_level in recall_levels:

        eligible = precisions[recalls >= recall_level]

        interpolated_precisions.append(
            np.max(eligible) if len(eligible) else 0.0
        )

    ap50 = np.mean(interpolated_precisions)

    return float(ap50)


# ==========================================
# LOAD JSON PREDICTIONS
# ==========================================

def load_predictions(prediction_dir):

    prediction_files = {
        path.stem: path
        for path in prediction_dir.glob("*.json")
    }

    predictions = {}

    for image_id, path in prediction_files.items():

        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        boxes = []
        scores = []
        labels = []

        for obj in data["predictions"]:

            x, y, w, h = map(float, obj["bbox"])

            boxes.append([
                x,
                y,
                x + w,
                y + h
            ])

            scores.append(float(obj["confidence"]))
            labels.append(int(obj["class_id"]) + 1)

        predictions[image_id] = {
            "boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            "scores": np.asarray(scores, dtype=np.float32),
            "labels": np.asarray(labels, dtype=np.int64)
        }

    return predictions


# ==========================================
# LOAD GROUND TRUTH
# ==========================================

def load_ground_truth(annotation_dir):

    annotation_files = {
        path.stem: path
        for path in annotation_dir.glob("*.json")
    }

    targets = {}

    for image_id, path in annotation_files.items():

        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        boxes = []
        labels = []

        for obj in data["annotations"]:

            x, y, w, h = map(float, obj["bbox"])

            boxes.append([
                x,
                y,
                x + w,
                y + h
            ])

            labels.append(int(obj["class_id"]) + 1)

        targets[image_id] = {
            "boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            "labels": np.asarray(labels, dtype=np.int64)
        }

    return targets


# ==========================================
# EVALUATE TEST PREDICTIONS
# ==========================================

def evaluate():

    predictions = load_predictions(TEST_PREDICTIONS)

    targets = load_ground_truth(TEST_ANNOTATIONS)

    if not predictions:
        raise ValueError("No prediction JSON files found.")

    if not targets:
        raise ValueError("No test ground-truth annotations found.")

    if set(predictions) != set(targets):

        missing = set(targets) - set(predictions)
        extra = set(predictions) - set(targets)

        raise ValueError(
            "Prediction and ground-truth filenames do not match.\n"
            f"Missing predictions: {len(missing)}\n"
            f"Extra predictions: {len(extra)}"
        )

    image_ids = sorted(targets)

    ap50 = calculate_ap50(
        [predictions[key] for key in image_ids],
        [targets[key] for key in image_ids]
    )

    print("\nEvaluation results")
    print("------------------------------")
    print(f"Test images: {len(image_ids)}")
    print(f"AP@0.50: {ap50:.4f}")

    return ap50


if __name__ == "__main__":
    evaluate()
