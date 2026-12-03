import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("data/buildings/spacenet2_paris")
MASK_DIR = ROOT / "processed/masks"
ANNOTATION_DIR = ROOT / "annotations"

annotations = list(ANNOTATION_DIR.glob("*.geojson"))

# Match annotation files using image number
annotation_map = {}

for annotation in annotations:
    match = re.search(r"img\d+$", annotation.stem)
    if match:
        annotation_map[match.group()] = annotation

empty_masks = [
    mask for mask in MASK_DIR.glob("*.png")
    if np.array(Image.open(mask)).max() == 0
]

zero_annotations = 0
annotations_found = 0
nonzero_annotations = []

for mask in empty_masks:
    match = re.search(r"img\d+$", mask.stem)

    if not match or match.group() not in annotation_map:
        continue

    annotation_file = annotation_map[match.group()]

    with open(annotation_file, encoding="utf-8") as file:
        features = json.load(file).get("features", [])

    annotations_found += 1

    if len(features) == 0:
        zero_annotations += 1
    else:
        nonzero_annotations.append((mask.name, len(features)))

print("\n========== DIAGNOSTIC RESULTS ==========")
print("Empty masks:", len(empty_masks))
print("Matched annotations:", annotations_found)
print("Empty masks with zero annotations:", zero_annotations)
print("Empty masks with buildings:", len(nonzero_annotations))
print("Examples:", nonzero_annotations[:10])
print("========================================")