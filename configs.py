
from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

PUBLIC_DIR = PROJECT_DIR / "new_dataset" / "public"
PRIVATE_DIR = PROJECT_DIR / "new_dataset" / "private"

TRAIN_IMAGES = PUBLIC_DIR / "train" / "images"
TRAIN_ANNOTATIONS = PUBLIC_DIR / "train" / "annotations"

VAL_IMAGES = PUBLIC_DIR / "val" / "images"
VAL_ANNOTATIONS = PUBLIC_DIR / "val" / "annotations"

TEST_IMAGES = PUBLIC_DIR / "test" / "images"
TEST_PREDICTIONS = PUBLIC_DIR / "test" / "predicted_boxes"

# Private ground truth for test images
TEST_ANNOTATIONS = PRIVATE_DIR / "test_annotations"

MODEL_DIR = PROJECT_DIR / "models"

# ==========================================
# REPRODUCIBILITY
# ==========================================

SEED = 25
DETERMINISTIC = True

# ==========================================
# DATA
# ==========================================

BATCH_SIZE = 1
NUM_WORKERS = 0

# ==========================================
# TRAINING
# ==========================================

EPOCHS = 20
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

# ==========================================
# OBJECT DETECTION
# ==========================================

NUM_CLASSES = 2
# 0 = background
# 1 = cell_core (Torchvision convention)

NUM_FOREGROUND_CLASSES = 1

CONFIDENCE_THRESHOLD = 0.05
IOU_THRESHOLD = 0.50

# Maximum number of detections per image
DETECTIONS_PER_IMAGE = 300

# Internal image size used by Faster R-CNN
MIN_SIZE = 1024
MAX_SIZE = 1024

# ==========================================
# SUBMISSION
# ==========================================

PUBLIC_KEY_PATH = PROJECT_DIR / "keys" / "public_key.pem"

SUBMISSIONS_DIR = PROJECT_DIR / "submissions"

MAGIC = b"NOBJ1"
