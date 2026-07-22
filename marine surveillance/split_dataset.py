from pathlib import Path
import random
import shutil

# =========================
# CONFIG
# =========================
base_dir = Path("dataset")

img_dir = Path(r"dataset\images\train")
lbl_dir = Path(r"dataset\labels\train")

out_img_train = base_dir / "images" / "train_split"
out_img_val = base_dir / "images" / "val"

out_lbl_train = base_dir / "labels" / "train_split"
out_lbl_val = base_dir / "labels" / "val"

# create folders
for p in [out_img_train, out_img_val, out_lbl_train, out_lbl_val]:
    p.mkdir(parents=True, exist_ok=True)

# =========================
# GET ALL IMAGES
# =========================
images = list(img_dir.glob("*.jpg"))
random.shuffle(images)

# split ratio
split_ratio = 0.8
split_idx = int(len(images) * split_ratio)

train_imgs = images[:split_idx]
val_imgs = images[split_idx:]

print(f"Total images: {len(images)}")
print(f"Train: {len(train_imgs)}, Val: {len(val_imgs)}")

# =========================
# FUNCTION TO MOVE FILES
# =========================
def move_files(image_list, img_out, lbl_out):
    for img_path in image_list:
        label_path = lbl_dir / (img_path.stem + ".txt")

        # copy image
        shutil.copy(img_path, img_out / img_path.name)

        # copy label if exists
        if label_path.exists():
            shutil.copy(label_path, lbl_out / label_path.name)
        else:
            print(f"Missing label: {label_path}")

# =========================
# EXECUTE SPLIT
# =========================
move_files(train_imgs, out_img_train, out_lbl_train)
move_files(val_imgs, out_img_val, out_lbl_val)

print("✅ Train/Val split completed!")