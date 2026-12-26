
import random
import json

import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from configs import *


# ==========================================
# REPRODUCIBILITY
# ==========================================

def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if DETERMINISTIC:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        torch.use_deterministic_algorithms(
            True, warn_only=True
        )


# ==========================================
# DATASET
# ==========================================

class NeuroCellDataset(Dataset):

    def __init__(self, image_dir, annotation_dir):

        self.image_dir = image_dir
        self.annotation_dir = annotation_dir

        image_files = sorted(image_dir.glob("*.png"))
        if not image_files:
            raise ValueError(f"No images found in {image_dir}")

        annotation_files = {
            path.stem: path
            for path in annotation_dir.glob("*.json")
        }

        if len(annotation_files) != len(
            list(annotation_dir.glob("*.json"))
        ):
            raise ValueError("Duplicate annotation IDs found.")

        self.pairs = []

        for image_path in image_files:

            annotation_path = annotation_files.get(image_path.stem)

            if annotation_path is None:
                raise ValueError(
                    f"Missing annotation for {image_path.name}"
                )

            self.pairs.append((image_path, annotation_path))

        if len(self.pairs) != len(image_files):
            raise ValueError("Image and annotation counts do not match.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):

        image_path, annotation_path = self.pairs[index]

        # Load grayscale image and convert to RGB
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image_array = np.asarray(image, dtype=np.float32) / 255.0

        with open(annotation_path, "r", encoding="utf-8") as file:
            annotation = json.load(file)
        

        height, width = image_array.shape[:2]

        if annotation["width"] != width or annotation["height"] != height:
            raise ValueError(
                f"Image-annotation dimension mismatch: {image_path.name}"
            )

        image_tensor = torch.from_numpy(
            image_array
        ).permute(2, 0, 1).float()

        boxes = []
        labels = []

        for obj in annotation["annotations"]:

            x, y, w, h = map(float, obj["bbox"])

            if w <= 0 or h <= 0:
                raise ValueError(
                    f"Invalid bounding box in {annotation_path.name}"
                )

            # Convert xywh to xyxy
            boxes.append([
                x,
                y,
                x + w,
                y + h
            ])

            # Dataset foreground class 0 -> Torchvision class 1
            labels.append(int(obj["class_id"]) + 1)

        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([index])
        }

        return image_tensor, target


# ==========================================
# COLLATE FUNCTION
# ==========================================

def collate_fn(batch):

    images, targets = zip(*batch)

    return list(images), list(targets)


# ==========================================
# DATA LOADERS
# ==========================================

def create_dataloaders():

    train_dataset = NeuroCellDataset(
        TRAIN_IMAGES,
        TRAIN_ANNOTATIONS
    )

    val_dataset = NeuroCellDataset(
        VAL_IMAGES,
        VAL_ANNOTATIONS
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available()
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    return train_loader, val_loader
