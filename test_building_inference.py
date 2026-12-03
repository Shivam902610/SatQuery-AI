
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image

from src.vision.building_detector import predict_buildings


ROOT = Path(__file__).resolve().parent

CSV_PATH = ROOT / "data/buildings/spacenet2_paris/processed/train.csv"
OUTPUT_DIR = ROOT / "outputs/building_inference"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Select an image confirmed to contain buildings
df = pd.read_csv(CSV_PATH)

positive_rows = df[df["has_buildings"] == 1]

if positive_rows.empty:
    raise ValueError("No positive images found in train.csv")

row = positive_rows.iloc[0]
image_path = Path(row["image"])

if not image_path.is_absolute():
    image_path = ROOT / image_path

print("Testing positive image:", image_path.name)

# Read GeoTIFF
with rasterio.open(image_path) as src:
    image_array = src.read(indexes=[1, 2, 3])

image_array = np.transpose(image_array, (1, 2, 0))

# Percentile stretch
display_image = np.zeros(image_array.shape, dtype=np.uint8)

for channel in range(3):
    band = image_array[:, :, channel].astype(np.float32)
    low, high = np.percentile(band, [2, 98])

    display_image[:, :, channel] = (
        np.clip((band - low) / (high - low + 1e-6), 0, 1) * 255
    ).astype(np.uint8)

image = Image.fromarray(display_image)

# Predict
result = predict_buildings(image)
mask = result["mask"]

Image.fromarray(mask).save(OUTPUT_DIR / "building_mask.png")
image.save(OUTPUT_DIR / "original.png")

# Overlay
original = np.array(image).copy()
overlay = original.copy()

pixels = mask > 0

overlay[pixels] = (
    original[pixels] * 0.4 + np.array([255, 0, 0]) * 0.6
).astype(np.uint8)

Image.fromarray(overlay).save(
    OUTPUT_DIR / "building_overlay.png"
)

print("\n========== BUILDING INFERENCE ==========")
print("Ground truth: Buildings present")
print("Estimated buildings:", result["estimated_building_count"])
print("Building pixels:", result["building_pixels"])
print("Building coverage:", str(result["building_percentage"]) + "%")
print("========================================")
print("Output:", OUTPUT_DIR)
