
import json

import numpy as np
import torch

from PIL import Image

from model import create_model
from configs import *


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# LOAD MODEL
# ==========================================

def load_model():

    checkpoint_path = MODEL_DIR / "best_detector.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model = create_model(pretrained=False).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        f"Loaded checkpoint from epoch: {checkpoint['epoch']}"
    )

    return model


# ==========================================
# IMAGE CONVERSION
# ==========================================

def image_to_tensor(image):

    image = image.convert("RGB")

    array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    return torch.from_numpy(
        array
    ).permute(2, 0, 1)


# ==========================================
# PREDICTION
# ==========================================

@torch.no_grad()
def predict(model):

    image_files = sorted(
        TEST_IMAGES.glob("*.png")
    )

    if not image_files:
        raise ValueError("No test images found.")

    TEST_PREDICTIONS.mkdir(
        parents=True,
        exist_ok=True
    )

    # Remove previous prediction JSON files
    for old_file in TEST_PREDICTIONS.glob("*.json"):
        old_file.unlink()

    total_detections = 0

    for image_path in image_files:

        with Image.open(image_path) as image:

            width, height = image.size

            image_tensor = image_to_tensor(image)
            image_tensor = image_tensor.to(DEVICE)

        outputs = model([image_tensor])[0]

        boxes = outputs["boxes"].cpu().numpy()
        scores = outputs["scores"].cpu().numpy()
        labels = outputs["labels"].cpu().numpy()

        predictions = []

        for box, score, label in zip(boxes, scores, labels):

            if score < CONFIDENCE_THRESHOLD:
                continue

            if label != 1:
                continue

            x1, y1, x2, y2 = map(float, box)

            predictions.append({
                "bbox": [
                    round(x1, 3),
                    round(y1, 3),
                    round(x2 - x1, 3),
                    round(y2 - y1, 3)
                ],
                "class_id": 0,
                "confidence": round(float(score), 6)
            })

        output = {
            "image": image_path.name,
            "width": width,
            "height": height,
            "predictions": predictions
        }

        output_path = (
            TEST_PREDICTIONS /
            f"{image_path.stem}.json"
        )

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(output, file, indent=4)

        total_detections += len(predictions)

    print("\nPrediction completed.")
    print(f"Test images: {len(image_files)}")
    print(f"Total detections: {total_detections}")
    print(f"Output directory: {TEST_PREDICTIONS}")


# ==========================================
# MAIN
# ==========================================

def main():

    print(f"Device: {DEVICE}")

    model = load_model()

    predict(model)


if __name__ == "__main__":
    main()
