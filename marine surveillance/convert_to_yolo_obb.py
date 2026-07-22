"""
convert_to_yolo_obb.py

Convert the official HRSID COCO dataset into
Ultralytics YOLO11-OBB format.
"""

import json
import cv2
import numpy as np

from pathlib import Path
from collections import defaultdict

from config import (
    TRAIN_JSON,
    TEST_JSON,
    IMAGE_DIR,
    TRAIN_IMAGES,
    VAL_IMAGES,
    TEST_IMAGES,
    TRAIN_LABELS,
    VAL_LABELS,
    TEST_LABELS,
    CATEGORY_MAPPING,
)

# ============================================================
# Helper Functions
# ============================================================

def load_coco(json_path: Path) -> dict:
    """
    Load a COCO annotation file.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_annotation_lookup(coco: dict):
    """
    Build two dictionaries:

    images:
        image_id -> image information

    annotations:
        image_id -> list of annotations
    """

    images = {
        image["id"]: image
        for image in coco["images"]
    }

    annotations = defaultdict(list)

    for ann in coco["annotations"]:
        annotations[ann["image_id"]].append(ann)

    return images, annotations


def order_points(points):
    """
    Order rectangle corners as:

    top-left
    top-right
    bottom-right
    bottom-left
    """

    points = np.array(points)

    s = points.sum(axis=1)
    diff = np.diff(points, axis=1)

    ordered = np.zeros((4, 2), dtype=np.float32)

    ordered[0] = points[np.argmin(s)]
    ordered[2] = points[np.argmax(s)]
    ordered[1] = points[np.argmin(diff)]
    ordered[3] = points[np.argmax(diff)]

    return ordered


def polygon_to_obb(segmentation):
    """
    Convert a COCO polygon into an oriented
    bounding box using OpenCV.
    """

    points = np.array(
        segmentation[0],
        dtype=np.float32
    ).reshape(-1, 2)

    rect = cv2.minAreaRect(points)

    box = cv2.boxPoints(rect)

    box = order_points(box)

    return box


def normalize_box(box, width, height):
    """
    Normalize OBB coordinates to [0,1].
    """

    normalized = []

    for x, y in box:

        normalized.extend([
            x / width,
            y / height
        ])

    return normalized


def create_yolo_label(annotation, width, height):
    """
    Convert one annotation into one
    YOLO11-OBB label line.
    """

    box = polygon_to_obb(
        annotation["segmentation"]
    )

    box = normalize_box(
        box,
        width,
        height
    )

    class_id = CATEGORY_MAPPING[
        annotation["category_id"]
    ]

    values = [
        str(class_id)
    ]

    values.extend(
        f"{v:.6f}"
        for v in box
    )

    return " ".join(values)


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 60)
    print("Loading COCO dataset...")
    print("=" * 60)

    train_coco = load_coco(TRAIN_JSON)

    images, annotations = build_annotation_lookup(
        train_coco
    )

    print(f"Images      : {len(images)}")
    print(f"Annotations : {len(train_coco['annotations'])}")

    first_id = list(images.keys())[0]

    print("\nFirst image:")
    print(images[first_id])

    print("\nShips:", len(annotations[first_id]))

    label = create_yolo_label(
        annotations[first_id][0],
        images[first_id]["width"],
        images[first_id]["height"]
    )

    print("\nExample YOLO11-OBB label:\n")
    print(label)


if __name__ == "__main__":
    main()