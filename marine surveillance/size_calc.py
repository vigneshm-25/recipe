import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------------
# Change these paths if required
# -----------------------------------------
IMAGE_FOLDER = r"C:\Users\8vign\Desktop\gen intel\target detection\marine surveillance\dataset\images\train"
LABEL_FOLDER = r"C:\Users\8vign\Desktop\gen intel\target detection\marine surveillance\dataset\labels\train"

areas = []

# -----------------------------------------
# Read every label file
# -----------------------------------------
for label_file in os.listdir(LABEL_FOLDER):

    if not label_file.endswith(".txt"):
        continue

    label_path = os.path.join(LABEL_FOLDER, label_file)

    image_name = os.path.splitext(label_file)[0] + ".jpg"
    image_path = os.path.join(IMAGE_FOLDER, image_name)

    if not os.path.exists(image_path):
        image_name = os.path.splitext(label_file)[0] + ".png"
        image_path = os.path.join(IMAGE_FOLDER, image_name)

    if not os.path.exists(image_path):
        print(f"Image not found for {label_file}")
        continue

    image = cv2.imread(image_path)

    if image is None:
        continue

    img_h, img_w = image.shape[:2]

    with open(label_path, "r") as f:

        for line in f.readlines():

            values = line.strip().split()

            if len(values) != 5:
                continue

            cls, xc, yc, w, h = map(float, values)

            pixel_width = w * img_w
            pixel_height = h * img_h

            area = pixel_width * pixel_height

            areas.append(area)

# -----------------------------------------
# Convert to NumPy
# -----------------------------------------
areas = np.array(areas)

print(f"\nTotal Ships Analysed : {len(areas)}")

# -----------------------------------------
# Statistics
# -----------------------------------------
q1 = np.percentile(areas, 25)
median = np.percentile(areas, 50)
q3 = np.percentile(areas, 75)

print("\nRecommended Thresholds")
print("----------------------")
print(f"Small  : Area < {q1:.2f}")
print(f"Medium : {q1:.2f} ≤ Area < {q3:.2f}")
print(f"Large  : Area ≥ {q3:.2f}")

print("\nOther Statistics")
print("----------------------")
print(f"Minimum Area : {areas.min():.2f}")
print(f"Maximum Area : {areas.max():.2f}")
print(f"Mean Area    : {areas.mean():.2f}")
print(f"Median Area  : {median:.2f}")

# -----------------------------------------
# Save CSV
# -----------------------------------------
df = pd.DataFrame({
    "Area": areas
})

df.to_csv("ship_area_distribution.csv", index=False)

print("\nSaved: ship_area_distribution.csv")

# -----------------------------------------
# Histogram
# -----------------------------------------
plt.figure(figsize=(10,6))

plt.hist(areas, bins=30)

plt.axvline(q1, linestyle='--', linewidth=2, label=f"Q1 = {q1:.1f}")
plt.axvline(q3, linestyle='--', linewidth=2, label=f"Q3 = {q3:.1f}")

plt.title("Ship Area Distribution")
plt.xlabel("Bounding Box Area (pixels²)")
plt.ylabel("Number of Ships")

plt.legend()

plt.tight_layout()

plt.show()