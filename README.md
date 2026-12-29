
<div align="center">

# NeuroCellCentreDB Object Detection

## 🏆 Competition Leaderboard

Track competition results and compare submissions:

**[View the Live Leaderboard](https://tugaahmed.github.io/neurocell-object-detection-challenge/competition/leaderboard/leaderboard.html)**

### A Benchmark for Cell-Core Detection in Microscopy Images

[![Dataset](https://img.shields.io/badge/Dataset-NeuroCellCentreDB-green)](https://zenodo.org/records/7615827)
[![Task](https://img.shields.io/badge/Task-Object_Detection-blue)](#overview)
[![Classes](https://img.shields.io/badge/Classes-1-orange)](#dataset)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

## Overview

**NeuroCellCentreDB Object Detection** is a microscopy object-detection benchmark based on the NeuroCellCentreDB dataset.

The competition evaluates algorithms on their ability to detect annotated cell cores in microscopy images by predicting bounding boxes around their locations.

Participants receive labeled training images, labeled validation images, and unlabeled test images. The objective is to develop an object-detection model that predicts the location and confidence of each cell core in every test image.

**Task:** Single-class object detection  
**Dataset:** NeuroCellCentreDB  
**Training images:** 191  
**Validation images:** 41  
**Test images:** 61  
**Image resolution:** 1024 × 1024 pixels  
**Number of foreground classes:** 1 (`cell_core`)  
**Baseline architecture:** Faster R-CNN with MobileNetV3-Large FPN  
**Evaluation metric:** mAP@0.50:0.95 (higher is better)

---

## Dataset

The competition dataset is derived from **NeuroCellCentreDB**, a publicly available microscopy dataset containing B35 neuroblastoma time-lapse images and cell-core annotations.

### Data source

- [NeuroCellCentreDB – Zenodo](https://zenodo.org/records/7615827)

The original annotations provide cell-centre coordinates. For this competition, each annotated centre is converted into an approximate 35 × 35 pixel bounding box in the original image coordinate system.

These boxes represent cell-core regions around the annotated centres. They should not be interpreted as complete cell or neurite boundaries.


## Annotation example

<table>
  <tr>
    <td align="center">
      <b>Original Image</b>
    </td>
    <td align="center">
      <b>Image with Bounding Boxes</b>
    </td>
  </tr>
  <tr>
    <td>
      <img src="images/obj_detect_image.png" width="400">
    </td>
    <td>
      <img src="images/obj_detect_annotation.png" width="400">
    </td>
  </tr>
</table>


The example shows a microscopy image with bounding boxes around annotated cell cores.

- **Image:** Grayscale microscopy input.
- **Bounding boxes:** Approximate cell-core regions derived from annotated centres.
- **Class:** `cell_core`.
- **Class ID:** `0`.

---

### Dataset split

The competition preserves the dataset's published partitions.

| Split | Images | Annotations |
|---|---:|---|
| Training | 191 | Public |
| Validation | 41 | Public |
| Test | 61 | Private |
| **Total** | **293** | |

Test annotations are withheld from participants and used only by the competition evaluation system.

### Dataset preparation

Images are converted to grayscale, resized while preserving their aspect ratio, and centred on a 1024 × 1024 canvas.

| Modification | Description |
|---|---|
| Image format | PNG, single-channel grayscale |
| Image dimensions | 1024 × 1024 |
| Resizing | Aspect-ratio-preserving resize |
| Padding | Centred black padding |
| File renaming | Anonymous image identifiers |
| Bounding boxes | Derived from annotated cell centres |
| Bounding-box size | 35 × 35 pixels in original coordinates, clipped at image boundaries before resizing |
| Dataset split | Original train, validation, and test partitions |

The bounding-box coordinates are transformed using the same resize and padding parameters applied to the corresponding image.

### Classes

The competition contains one foreground class:

| Class ID | Class name |
|---:|---|
| 0 | cell_core |

Class IDs are zero-based in the competition annotation files. Participants using Torchvision detection models should map this foreground class to label `1`, because Torchvision reserves label `0` for background.

### Annotation format

Each image has a corresponding JSON annotation file.

Example:

```json
{
    "image": "image_001.png",
    "width": 1024,
    "height": 1024,
    "annotations": [
        {
            "bbox": [476.417, 159.339, 15.375, 15.378],
            "class_id": 0
        }
    ]
}
```

Bounding boxes use the following format:

`[x, y, width, height]`

Coordinates are absolute pixel values measured from the top-left corner of the image.

---


## Repository Structure

```text
neuronal-object-detection/
│
├── data/
│   └── public/
│       ├── train/
│       │   ├── images/
│       │   └── annotations/
│       │
│       ├── val/
│       │   ├── images/
│       │   └── annotations/
│       │
│       └── test/
│           ├── images/
│           └── predicted_boxes/
│
├── private/
│   └── test_annotations/
│
├── code/
│   ├── configs.py
│   ├── model.py
│   ├── data_prep.py
│   ├── train.py
│   ├── predict.py
│   ├── score.py
│   └── prepare_submission.py
│
├── competition/
│   ├── score_submission.py
│   ├── validate_submission.py
│   ├── update_leaderboard.py
│   └── leaderboard/
│       ├── leaderboard.csv
│       ├── leaderboard.html
│       ├── leaderboard.css
│       └── leaderboard.js
│
├── models/
│   └── best_fasterrcnn.pth
│
├── docs/
│   └── assets/
│       └── sample_detection.png
│
├── submissions/
├── keys/
│   └── public_key.pem
├── requirements.txt
├── LICENSE
└── README.md
```

**Note:** The `private/` directory and private evaluation data are organizer-only and must not be distributed to participants. The public repository should not contain test annotations or the submission private key.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/TugaAhmed/neuronal-object-detection.git

cd neuronal-object-detection
```

Install PyTorch and Torchvision using the instructions for your CUDA environment:

[PyTorch – Start Locally](https://pytorch.org/get-started/locally/)

Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

---

## Baseline

A Faster R-CNN baseline using a MobileNetV3-Large FPN backbone is provided.

The model is initialized with pretrained weights and fine-tuned on the 191 labeled training images.

### Architecture

| Component | Description |
|---|---|
| Detector | Faster R-CNN |
| Backbone | MobileNetV3-Large |
| Feature pyramid | FPN |
| Classes | 1 foreground class + background |
| Input | RGB-converted grayscale image |
| Output | Bounding boxes, class labels, confidence scores |

The model predicts a variable number of bounding boxes for each image. Each prediction includes a bounding box, class ID, and confidence score.

### Train the baseline

From the repository root:

```bash
python code/train.py
```

The best checkpoint is selected using validation mAP@0.50.

The checkpoint is saved as:

```text
models/best_fasterrcnn.pth
```

### Generate test predictions

After training:

```bash
python code/predict.py
```

Predictions are saved in:

```text
data/public/test/predicted_boxes/
```

Each test image must have one corresponding JSON prediction file.

---

## Evaluation Metrics

The primary competition metric is **mean Average Precision (mAP) at IoU thresholds 0.50:0.95**.

### 1. Intersection over Union (IoU)

IoU measures the overlap between a predicted bounding box and a ground-truth bounding box.

\[
IoU = \frac{\text{Area of Intersection}}
{\text{Area of Union}}
\]

IoU ranges from 0 to 1. A higher value indicates better localization.

### 2. True Positives, False Positives, and False Negatives

At a selected IoU threshold:

- **True Positive (TP):** A prediction matched to a ground-truth box with sufficient IoU.
- **False Positive (FP):** A prediction that does not match an eligible ground-truth box, including duplicate detections.
- **False Negative (FN):** A ground-truth object that was not detected.

Each ground-truth object can be matched to at most one prediction.

### 3. Average Precision (AP)

Average Precision summarizes the precision-recall curve for the cell-core class.

\[
Precision = \frac{TP}{TP+FP}
\]

\[
Recall = \frac{TP}{TP+FN}
\]

AP is calculated using confidence-ranked predictions and interpolated precision at recall levels from 0 to 1.

### 4. mAP@0.50:0.95

The competition calculates AP at ten IoU thresholds:

\[
0.50,\ 0.55,\ 0.60,\ \ldots,\ 0.95
\]

The final score is the mean AP across these thresholds:

\[
mAP = \frac{1}{10}\sum_{t=0.50}^{0.95} AP_t
\]

Since the competition contains one foreground class, mAP is the average AP for `cell_core` across the ten IoU thresholds.

**Higher mAP indicates better detection and localization performance.**

---

## Competition Rules

1. Participants may use the public training and validation images and annotations.
2. Test images are provided without their ground-truth annotations.
3. Test annotations must remain private and must not be used for training or model selection.
4. Predictions must use the class ID `0` for `cell_core`.
5. Bounding boxes must use `[x, y, width, height]` coordinates.
6. Each prediction must include a confidence score between 0 and 1.
7. Each test image must have exactly one corresponding JSON prediction file, even if no objects are detected.
8. Predictions must use the same anonymous filenames and image dimensions as the test images.
9. Submissions must cover the complete test set.
10. The competition evaluator applies the same matching and evaluation rules to every submission.

---

## Submission

Participants should generate predictions using the provided prediction format and prepare an encrypted submission archive.

The archive must contain one JSON file per test image.

Example prediction:

```json
{
    "image": "image_001.png",
    "width": 1024,
    "height": 1024,
    "predictions": [
        {
            "bbox": [476.2, 159.5, 15.8, 15.1],
            "class_id": 0,
            "confidence": 0.97
        }
    ]
}
```

Run:

```bash
python code/prepare_submission.py
```

The submission process validates the predictions, creates the archive, and encrypts it using the competition public key.

Submit the generated files through a pull request following the submission instructions.

---

## Leaderboard

Submissions are ranked by their hidden-test mAP@0.50:0.95 score.

Higher scores indicate better object-detection performance.

The leaderboard displays each team's model, score, submission date, and submitter.

---

## License

The competition code is released under the MIT License.

The original NeuroCellCentreDB dataset remains subject to its original dataset license and attribution requirements. Refer to the [original Zenodo record](https://zenodo.org/records/7615827) for the applicable terms.
