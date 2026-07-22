"""
convert_to_yolo_obb.py

Part 1
------
Loads HRSID COCO annotations and converts segmentation polygons
into oriented bounding boxes (OBBs).

Project:
SAHI-Assisted YOLO11-OBB for Small Vessel Detection
"""

from pathlib import Path
import json
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

DATASET_ROOT = Path("HRSID_JPG")

TRAIN_JSON = DATASET_ROOT / "annotations" / "train2017.json"
TEST_JSON = DATASET_ROOT / "annotations" / "test2017.json"

IMAGE_DIR = DATASET_ROOT / "JPEGImages"


# ---------------------------------------------------------------------
# DATA CLASSES
# ---------------------------------------------------------------------

@dataclass
class ImageInfo:
    id: int
    file_name: str
    width: int
    height: int


@dataclass
class ShipAnnotation:
    image_id: int
    category_id: int
    segmentation: List[List[float]]


# ---------------------------------------------------------------------
# COCO LOADER
# ---------------------------------------------------------------------

class CocoLoader:

    def __init__(self, json_file: Path):

        self.json_file = json_file

        with open(json_file, "r") as f:
            self.data = json.load(f)

        self.images = self.build_image_lookup()
        self.annotations = self.build_annotations()

    # -------------------------------------------------------------

    def build_image_lookup(self) -> Dict[int, ImageInfo]:

        lookup = {}

        for img in self.data["images"]:

            lookup[img["id"]] = ImageInfo(
                id=img["id"],
                file_name=img["file_name"],
                width=img["width"],
                height=img["height"],
            )

        return lookup

    # -------------------------------------------------------------

    def build_annotations(self) -> List[ShipAnnotation]:

        anns = []

        for ann in self.data["annotations"]:

            if len(ann["segmentation"]) == 0:
                continue

            anns.append(
                ShipAnnotation(
                    image_id=ann["image_id"],
                    category_id=ann["category_id"],
                    segmentation=ann["segmentation"],
                )
            )

        return anns


# ---------------------------------------------------------------------
# POLYGON → OBB
# ---------------------------------------------------------------------

def polygon_to_obb(segmentation: List[float]):

    """
    Convert polygon into minimum-area rectangle.

    Returns

    center
    size
    angle
    corners
    """

    pts = np.array(segmentation, dtype=np.float32)

    pts = pts.reshape((-1, 2))

    rect = cv2.minAreaRect(pts)

    box = cv2.boxPoints(rect)

    box = np.array(box, dtype=np.float32)

    return rect, box


# ---------------------------------------------------------------------
# VISUALIZATION
# ---------------------------------------------------------------------

def draw_polygon(image, polygon):

    pts = np.array(polygon).reshape((-1, 2)).astype(np.int32)

    cv2.polylines(
        image,
        [pts],
        True,
        (0, 255, 0),
        2,
    )


def draw_obb(image, box):

    box = box.astype(np.int32)

    cv2.polylines(
        image,
        [box],
        True,
        (0, 0, 255),
        2,
    )


# ---------------------------------------------------------------------
# TEST
# ---------------------------------------------------------------------

def visualize_first_annotation(loader: CocoLoader):

    ann = loader.annotations[0]

    img_info = loader.images[ann.image_id]

    img_path = IMAGE_DIR / img_info.file_name

    image = cv2.imread(str(img_path))

    polygon = ann.segmentation[0]

    rect, box = polygon_to_obb(polygon)

    draw_polygon(image, polygon)
    draw_obb(image, box)

    # Get bounding rectangle around the polygon
    x, y, w, h = cv2.boundingRect(
        np.array(polygon).reshape(-1, 2).astype(np.int32)
    )

    pad = 40

    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(image.shape[1], x + w + pad)
    y2 = min(image.shape[0], y + h + pad)

    crop = image[y1:y2, x1:x2]

    zoom = cv2.resize(
        crop,
        None,
        fx=8,
        fy=8,
        interpolation=cv2.INTER_NEAREST,
    )

    cv2.imshow("Zoomed OBB", zoom)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():

    loader = CocoLoader(TRAIN_JSON)

    print("=" * 60)
    print("Images :", len(loader.images))
    print("Annotations :", len(loader.annotations))
    print("=" * 60)

    visualize_first_annotation(loader)


if __name__ == "__main__":
    main()