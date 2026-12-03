
import csv
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("data/buildings/spacenet2_paris")
IMAGE_DIR = ROOT / "images"
MASK_DIR = ROOT / "processed" / "masks"
OUTPUT_DIR = ROOT / "processed"

SEED = 42
VAL_RATIO = 0.20

random.seed(SEED)

# Index masks using their image number
mask_map = {}

for mask_path in MASK_DIR.glob("*.png"):
    match = re.search(r"img\d+$", mask_path.stem)
    if match:
        mask_map[match.group()] = mask_path

pairs = []
missing_masks = []

for image_path in sorted(IMAGE_DIR.glob("*.tif")):
    match = re.search(r"img\d+$", image_path.stem)

    if not match:
        continue

    image_id = match.group()

    if image_id not in mask_map:
        missing_masks.append(image_path.name)
        continue

    mask_path = mask_map[image_id]

    mask = np.array(Image.open(mask_path))
    has_buildings = int(mask.max() > 0)

    pairs.append({
        "image": str(image_path).replace("\\", "/"),
        "mask": str(mask_path).replace("\\", "/"),
        "has_buildings": has_buildings
    })

# Stratified split
positive = [p for p in pairs if p["has_buildings"] == 1]
negative = [p for p in pairs if p["has_buildings"] == 0]

random.shuffle(positive)
random.shuffle(negative)

def split_group(group):
    val_count = round(len(group) * VAL_RATIO)
    return group[val_count:], group[:val_count]

train_positive, val_positive = split_group(positive)
train_negative, val_negative = split_group(negative)

train_pairs = train_positive + train_negative
val_pairs = val_positive + val_negative

random.shuffle(train_pairs)
random.shuffle(val_pairs)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def save_csv(filename, rows):
    with open(OUTPUT_DIR / filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image", "mask", "has_buildings"]
        )
        writer.writeheader()
        writer.writerows(rows)

save_csv("train.csv", train_pairs)
save_csv("val.csv", val_pairs)

print("\n========== DATASET SPLIT ==========")
print("Images found:", len(list(IMAGE_DIR.glob("*.tif"))))
print("Masks found:", len(mask_map))
print("Valid pairs:", len(pairs))
print("Missing masks:", len(missing_masks))
print("Training:", len(train_pairs))
print("Validation:", len(val_pairs))
print("Training with buildings:", len(train_positive))
print("Training without buildings:", len(train_negative))
print("Validation with buildings:", len(val_positive))
print("Validation without buildings:", len(val_negative))
print("Saved:", OUTPUT_DIR)
print("===================================")
