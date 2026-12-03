
import json
from pathlib import Path

import numpy as np
import torch
import segmentation_models_pytorch as smp

from PIL import Image


# ---------------- CONFIGURATION ----------------

MODEL_PATH = Path("models/building_unetplusplus/model.pth")
CONFIG_PATH = Path("models/building_unetplusplus/config.json")

IMAGE_PATH = Path("data/LEVIR-CD/raw/test/A/test_10.png")

OUTPUT_DIR = Path("outputs/building_test")

TILE_SIZE = 512
THRESHOLD = 0.50

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ImageNet normalization
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------- LOAD MODEL ----------------

def load_model():

    print("Loading building detection model...")

    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    model = smp.UnetPlusPlus(
        encoder_name=config["encoder_name"],
        encoder_weights=None,
        in_channels=config["num_channels"],
        classes=config["num_classes"],
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    print(f"Model loaded successfully on {DEVICE}")

    return model


# ---------------- PREPROCESS IMAGE ----------------

def preprocess(tile):

    tile = tile.astype(np.float32) / 255.0

    tile = (tile - MEAN) / STD

    tile = np.transpose(tile, (2, 0, 1))

    tensor = torch.from_numpy(tile).unsqueeze(0)

    return tensor.to(DEVICE)


# ---------------- BUILDING PREDICTION ----------------

def predict_image(model, image):

    original_width, original_height = image.size

    image_array = np.array(image.convert("RGB"))

    # Pad dimensions to multiples of TILE_SIZE
    pad_h = (TILE_SIZE - original_height % TILE_SIZE) % TILE_SIZE
    pad_w = (TILE_SIZE - original_width % TILE_SIZE) % TILE_SIZE

    padded = np.pad(
        image_array,
        ((0, pad_h), (0, pad_w), (0, 0)),
        mode="reflect"
    )

    height, width = padded.shape[:2]

    prediction = np.zeros((height, width), dtype=np.uint8)

    print("Running building detection...")

    with torch.inference_mode():

        for y in range(0, height, TILE_SIZE):

            for x in range(0, width, TILE_SIZE):

                tile = padded[
                    y:y + TILE_SIZE,
                    x:x + TILE_SIZE
                ]

                tensor = preprocess(tile)

                logits = model(tensor)

                probabilities = torch.softmax(logits, dim=1)

                building_probability = probabilities[0, 1]

                mask = (
                    building_probability >= THRESHOLD
                ).cpu().numpy().astype(np.uint8)

                prediction[
                    y:y + TILE_SIZE,
                    x:x + TILE_SIZE
                ] = mask

            print(f"Processed row: {y + TILE_SIZE}/{height}")

    # Remove padding
    prediction = prediction[:original_height, :original_width]

    return prediction


# ---------------- SAVE RESULTS ----------------

def save_results(image, mask):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save binary mask
    mask_image = Image.fromarray(mask * 255)

    mask_path = OUTPUT_DIR / "building_mask.png"

    mask_image.save(mask_path)

    # Create red overlay
    original = image.convert("RGB")

    original_array = np.array(original)

    overlay = original_array.copy()

    building_pixels = mask == 1

    red = np.zeros_like(overlay)
    red[:, :, 0] = 255

    overlay[building_pixels] = (
        0.45 * original_array[building_pixels]
        + 0.55 * red[building_pixels]
    ).astype(np.uint8)

    overlay_image = Image.fromarray(overlay)

    overlay_path = OUTPUT_DIR / "building_overlay.png"

    overlay_image.save(overlay_path)

    # Save original image copy
    image.save(OUTPUT_DIR / "original.png")

    building_pixels_count = int(np.sum(mask))
    total_pixels = mask.size

    building_percentage = (
        building_pixels_count / total_pixels
    ) * 100

    print("\n========== RESULTS ==========")

    print(f"Total pixels: {total_pixels}")
    print(f"Building pixels: {building_pixels_count}")
    print(f"Building area percentage: {building_percentage:.2f}%")

    print("\nSaved files:")

    print(mask_path)
    print(overlay_path)

    print("=============================")


# ---------------- MAIN ----------------

def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(IMAGE_PATH)

    print(f"Device: {DEVICE}")

    model = load_model()

    image = Image.open(IMAGE_PATH).convert("RGB")

    print(f"Image size: {image.size}")

    mask = predict_image(model, image)

    save_results(image, mask)

    print("\nBuilding detection test completed!")


if __name__ == "__main__":
    main()
