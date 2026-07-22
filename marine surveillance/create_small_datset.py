from pathlib import Path
import random
import shutil

# =========================
# CONFIG
# =========================
base_img_dir = Path("dataset/images/train_split")   # your current images
base_lbl_dir = Path("dataset/labels/train_split")   # your current labels

out_base = Path("dataset_small")

out_img_train = out_base / "images/train"
out_img_val = out_base / "images/val"
out_lbl_train = out_base / "labels/train"
out_lbl_val = out_base / "labels/val"

for p in [out_img_train, out_img_val, out_lbl_train, out_lbl_val]:
    p.mkdir(parents=True, exist_ok=True)

# =========================
# GET ALL IMAGES
# =========================
images = list(base_img_dir.glob("*.jpg"))
random.shuffle(images)

# =========================
# TAKE ONLY 1000 IMAGES
# =========================
images = images[:1000]

# =========================
# SPLIT (80/20)
# =========================
split_idx = int(len(images) * 0.8)

train_imgs = images[:split_idx]
val_imgs = images[split_idx:]

print(f"Total selected: {len(images)}")
print(f"Train: {len(train_imgs)}, Val: {len(val_imgs)}")

# =========================
# COPY FUNCTION
# =========================
def copy_data(img_list, img_out, lbl_out):
    for img_path in img_list:
        label_path = base_lbl_dir / (img_path.stem + ".txt")

        # copy image
        shutil.copy(img_path, img_out / img_path.name)

        # copy label if exists
        if label_path.exists():
            shutil.copy(label_path, lbl_out / label_path.name)
        else:
            print(f"Missing label: {label_path}")

# =========================
# EXECUTE
# =========================
copy_data(train_imgs, out_img_train, out_lbl_train)
copy_data(val_imgs, out_img_val, out_lbl_val)

print("✅ Small dataset (1000 images) created successfully!")