
import os
import random
import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp
import rasterio

from pathlib import Path
from PIL import Image
from rasterio.enums import Resampling
from tqdm import tqdm


# ---------------- CONFIGURATION ----------------

ROOT = Path(__file__).resolve().parent

CSV_PATH = ROOT / "data/buildings/spacenet2_paris/processed/val.csv"
CHECKPOINT = ROOT / "models/building_spacenet2/building_unetplusplus_best.pth"
OUTPUT_DIR = ROOT / "outputs/building_validation"

IMAGE_SIZE = 512
THRESHOLD = 0.5
PREVIEW_COUNT = 8

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Device:", DEVICE)


# ---------------- MODEL ----------------

model = smp.UnetPlusPlus(
    encoder_name="efficientnet-b4",
    encoder_weights=None,
    in_channels=3,
    classes=1,
    activation=None
)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

if isinstance(checkpoint, dict):
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
else:
    state_dict = checkpoint

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

print("Best building model loaded successfully.")


# ---------------- PREPROCESSING ----------------

def load_image(image_path):
    with rasterio.open(image_path) as src:
        image = src.read(
            indexes=[1, 2, 3],
            out_shape=(3, IMAGE_SIZE, IMAGE_SIZE),
            resampling=Resampling.bilinear
        ).astype(np.float32)

    image = np.transpose(image, (1, 2, 0))

    # Same percentile stretching used during training
    for channel in range(3):
        band = image[:, :, channel]

        low = np.percentile(band, 2)
        high = np.percentile(band, 98)

        image[:, :, channel] = np.clip(
            (band - low) / (high - low + 1e-6),
            0,
            1
        )

    # Save display image before ImageNet normalization
    display_image = (image * 255).astype(np.uint8)

    # ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    image = (image - mean) / std

    image = np.transpose(image, (2, 0, 1))

    return (
        torch.tensor(image, dtype=torch.float32),
        display_image
    )


def load_mask(mask_path):
    mask = Image.open(mask_path).convert("L")

    mask = mask.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.NEAREST
    )

    mask = np.array(mask)

    return (mask > 127).astype(np.uint8)


def resolve_path(path):
    path = Path(str(path))

    if path.is_absolute():
        return path

    return ROOT / path


# ---------------- VALIDATION DATA ----------------

df = pd.read_csv(CSV_PATH)

print("Validation images:", len(df))
print("CSV columns:", list(df.columns))

# Identify image and mask columns
image_col = next(
    (c for c in ["image_path", "image", "img_path", "image_file"]
     if c in df.columns),
    None
)

mask_col = next(
    (c for c in ["mask_path", "mask", "label_path", "mask_file"]
     if c in df.columns),
    None
)

if image_col is None or mask_col is None:
    raise ValueError(
        "Could not identify image/mask columns in val.csv. "
        "Check the printed CSV column names."
    )


# ---------------- EVALUATION ----------------

total_tp = 0
total_fp = 0
total_fn = 0
total_tn = 0

preview_indices = set(
    np.linspace(
        0,
        len(df) - 1,
        min(PREVIEW_COUNT, len(df)),
        dtype=int
    )
)

preview_number = 0

with torch.no_grad():

    for index, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc="Evaluating"
    ):

        image_path = resolve_path(row[image_col])
        mask_path = resolve_path(row[mask_col])

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        image_tensor, display_image = load_image(image_path)
        ground_truth = load_mask(mask_path)

        image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(DEVICE == "cuda")
        ):
            output = model(image_tensor)

        prediction = torch.sigmoid(output)
        prediction = prediction.squeeze().cpu().numpy()

        predicted_mask = (prediction >= THRESHOLD).astype(np.uint8)

        # Pixel-level confusion counts
        gt = ground_truth.astype(bool)
        pred = predicted_mask.astype(bool)

        total_tp += np.logical_and(pred, gt).sum()
        total_fp += np.logical_and(pred, ~gt).sum()
        total_fn += np.logical_and(~pred, gt).sum()
        total_tn += np.logical_and(~pred, ~gt).sum()

        # Save selected visual previews
        if index in preview_indices:

            preview_number += 1
            prefix = OUTPUT_DIR / f"preview_{preview_number:02d}"

            Image.fromarray(display_image).save(
                str(prefix) + "_image.png"
            )

            Image.fromarray(ground_truth * 255).save(
                str(prefix) + "_ground_truth.png"
            )

            Image.fromarray(predicted_mask * 255).save(
                str(prefix) + "_prediction.png"
            )

            overlay = display_image.copy()

            # Highlight predicted buildings in red
            overlay[predicted_mask == 1] = (
                overlay[predicted_mask == 1] * 0.4
                + np.array([255, 0, 0]) * 0.6
            ).astype(np.uint8)

            Image.fromarray(overlay).save(
                str(prefix) + "_overlay.png"
            )


# ---------------- FINAL METRICS ----------------

precision = total_tp / (total_tp + total_fp + 1e-8)
recall = total_tp / (total_tp + total_fn + 1e-8)

f1 = (
    2 * precision * recall
    / (precision + recall + 1e-8)
)

iou = total_tp / (total_tp + total_fp + total_fn + 1e-8)

accuracy = (
    (total_tp + total_tn)
    / (total_tp + total_tn + total_fp + total_fn + 1e-8)
)

print("\n========== BUILDING VALIDATION RESULTS ==========")
print(f"Images evaluated : {len(df)}")
print(f"Threshold        : {THRESHOLD}")
print(f"Precision        : {precision:.4f}")
print(f"Recall           : {recall:.4f}")
print(f"F1 Score         : {f1:.4f}")
print(f"IoU              : {iou:.4f}")
print(f"Accuracy         : {accuracy:.4f}")
print("=================================================")

print("\nVisual previews saved at:")
print(OUTPUT_DIR)

# Save metrics
metrics = pd.DataFrame([{
    "threshold": THRESHOLD,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "iou": iou,
    "accuracy": accuracy,
    "images_evaluated": len(df)
}])

metrics.to_csv(
    OUTPUT_DIR / "validation_metrics.csv",
    index=False
)

print("Validation complete.")
