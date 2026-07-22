import os
import shutil
import random

image_dir = r"C:\Users\8vign\Downloads\COD10K-v3\Train\Image"
mask_dir = r"C:\Users\8vign\Downloads\COD10K-v3\Train\GT_Object"

output_dir = r"C:\Users\8vign\Downloads\COD10K_1000"

output_images = os.path.join(output_dir, "images")
output_masks = os.path.join(output_dir, "masks")

os.makedirs(output_images, exist_ok=True)
os.makedirs(output_masks, exist_ok=True)

# Keep only images that have masks
valid_images = []

for img_file in os.listdir(image_dir):

    if not img_file.startswith("COD10K-CAM"):
        continue

    mask_file = os.path.splitext(img_file)[0] + ".png"

    if os.path.exists(os.path.join(mask_dir, mask_file)):
        valid_images.append(img_file)

print("Valid CAM images:", len(valid_images))

selected_images = random.sample(valid_images, 1000)

for img_file in selected_images:

    mask_file = os.path.splitext(img_file)[0] + ".png"

    shutil.copy(
        os.path.join(image_dir, img_file),
        os.path.join(output_images, img_file)
    )

    shutil.copy(
        os.path.join(mask_dir, mask_file),
        os.path.join(output_masks, mask_file)
    )

print("Successfully copied 1000 image-mask pairs!")