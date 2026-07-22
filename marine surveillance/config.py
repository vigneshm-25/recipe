"""
config.py

Configuration file for converting the HRSID dataset into the
Ultralytics YOLO11-OBB dataset format.
"""

from pathlib import Path

# =============================================================================
# DATASET PATHS
# =============================================================================

# Root directory of the downloaded HRSID dataset
DATASET_ROOT = Path("HRSID_JPG")

# COCO annotation files
TRAIN_JSON = DATASET_ROOT / "annotations" / "train2017.json"
TEST_JSON = DATASET_ROOT / "annotations" / "test2017.json"

# Original images
IMAGE_DIR = DATASET_ROOT / "JPEGImages"

# =============================================================================
# OUTPUT DIRECTORY
# =============================================================================

OUTPUT_ROOT = Path("dataset")

TRAIN_IMAGES = OUTPUT_ROOT / "images" / "train"
VAL_IMAGES = OUTPUT_ROOT / "images" / "val"
TEST_IMAGES = OUTPUT_ROOT / "images" / "test"

TRAIN_LABELS = OUTPUT_ROOT / "labels" / "train"
VAL_LABELS = OUTPUT_ROOT / "labels" / "val"
TEST_LABELS = OUTPUT_ROOT / "labels" / "test"

# =============================================================================
# DATASET SETTINGS
# =============================================================================

# Percentage of training images used for validation
VAL_SPLIT = 0.10

# Random seed for reproducible splitting
RANDOM_SEED = 42

# Number of classes
NUM_CLASSES = 1

# Class names (YOLO order)
CLASS_NAMES = [
    "ship"
]

# COCO category ID -> YOLO class ID
CATEGORY_MAPPING = {
    1: 0
}

# =============================================================================
# IMAGE SETTINGS
# =============================================================================

# HRSID image dimensions
IMAGE_WIDTH = 800
IMAGE_HEIGHT = 800

# =============================================================================
# YAML FILE
# =============================================================================

DATA_YAML = OUTPUT_ROOT / "data.yaml"

# =============================================================================
# VISUALIZATION
# =============================================================================

# Number of random images to visualize after conversion
NUM_VISUALIZATION_IMAGES = 10

# =============================================================================
# LOGGING
# =============================================================================

VERBOSE = True

# =============================================================================
# FILE EXTENSIONS
# =============================================================================

IMAGE_EXTENSION = ".jpg"
LABEL_EXTENSION = ".txt"

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def create_directories():
    """
    Create all required output directories.
    """

    directories = [
        TRAIN_IMAGES,
        VAL_IMAGES,
        TEST_IMAGES,
        TRAIN_LABELS,
        VAL_LABELS,
        TEST_LABELS,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def print_configuration():
    """
    Print configuration information.
    """

    print("=" * 60)
    print("HRSID → YOLO11-OBB Configuration")
    print("=" * 60)

    print(f"Dataset Root : {DATASET_ROOT}")
    print(f"Image Folder : {IMAGE_DIR}")

    print(f"Train JSON   : {TRAIN_JSON}")
    print(f"Test JSON    : {TEST_JSON}")

    print()

    print(f"Output Folder: {OUTPUT_ROOT}")

    print()

    print(f"Validation Split : {VAL_SPLIT * 100:.0f}%")
    print(f"Random Seed      : {RANDOM_SEED}")

    print()

    print(f"Classes : {CLASS_NAMES}")

    print("=" * 60)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    print_configuration()

    create_directories()

    print("Configuration loaded successfully.")