import json
from pathlib import Path
import shutil

# =========================
# PATHS (EDIT ONLY THIS)
# =========================
base = Path(r"HRSID_JPG")

ann_file = Path(r"HRSID_JPG\annotations\train2017.json")
img_src = Path(r"HRSID_JPG\JPEGImages")

# output YOLO dataset
out_img_dir = Path("dataset/images/train")
out_lbl_dir = Path("dataset/labels/train")

out_img_dir.mkdir(parents=True, exist_ok=True)
out_lbl_dir.mkdir(parents=True, exist_ok=True)

# =========================
# LOAD COCO JSON
# =========================
with open(ann_file, "r") as f:
    data = json.load(f)

images = {img["id"]: img for img in data["images"]}

print(f"Total annotations: {len(data['annotations'])}")

# =========================
# CONVERT LOOP
# =========================
for ann in data["annotations"]:
    img = images[ann["image_id"]]

    img_name = img["file_name"]
    img_w, img_h = img["width"], img["height"]

    x, y, w, h = ann["bbox"]

    # COCO → YOLO normalization
    x_center = (x + w / 2) / img_w
    y_center = (y + h / 2) / img_h
    w_norm = w / img_w
    h_norm = h / img_h

    class_id = ann["category_id"] - 1  # YOLO starts from 0

    # output label file
    label_path = out_lbl_dir / img_name.replace(".jpg", ".txt")

    with open(label_path, "a") as f:
        f.write(f"{class_id} {x_center} {y_center} {w_norm} {h_norm}\n")

    # copy image once
    img_path = img_src / img_name
    out_img_path = out_img_dir / img_name

    if not out_img_path.exists():
        shutil.copy(img_path, out_img_path)

print("✅ Conversion completed successfully!")