
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp

from PIL import Image
from scipy import ndimage


# ---------------- CONFIGURATION ----------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "building_spacenet2"
    / "building_unetplusplus_best.pth"
)

IMAGE_SIZE = 512
THRESHOLD = 0.5

# Ignore very small connected regions
MIN_BUILDING_AREA = 20

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ---------------- LOAD MODEL ----------------

def load_building_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Building checkpoint not found: {MODEL_PATH}"
        )

    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b4",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    print("Building detection model loaded.")

    return model


building_model = load_building_model()


# ---------------- PREPROCESSING ----------------

def preprocess_image(image):

    image = np.asarray(
        image.convert("RGB"),
        dtype=np.float32
    )

    for channel in range(3):

        band = image[:, :, channel]

        low = np.percentile(band, 2)
        high = np.percentile(band, 98)

        image[:, :, channel] = np.clip(
            (band - low) / (high - low + 1e-6),
            0,
            1
        )

    mean = np.array(
        [0.485, 0.456, 0.406],
        dtype=np.float32
    )

    std = np.array(
        [0.229, 0.224, 0.225],
        dtype=np.float32
    )

    image = (image - mean) / std

    image = np.transpose(image, (2, 0, 1))

    return torch.tensor(
        image,
        dtype=torch.float32
    )


# ---------------- BUILDING PREDICTION ----------------

def predict_buildings(image):

    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    image = image.convert("RGB")

    original_width, original_height = image.size

    # Resize small images to the model input size
    if original_width < IMAGE_SIZE or original_height < IMAGE_SIZE:

        resized = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR
        )

        tensor = preprocess_image(resized).unsqueeze(0).to(DEVICE)

        with torch.inference_mode():

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(DEVICE.type == "cuda")
            ):
                logits = building_model(tensor)

            probabilities = torch.sigmoid(logits)

        mask = (
            probabilities[0, 0].float().cpu().numpy()
            >= THRESHOLD
        ).astype(np.uint8)

        mask_image = Image.fromarray(mask * 255)

        mask_image = mask_image.resize(
            (original_width, original_height),
            Image.Resampling.NEAREST
        )

        mask = (
            np.asarray(mask_image) > 127
        ).astype(np.uint8)

    else:

        # Sliding-window inference for larger images
        image_array = np.asarray(image)

        height, width = image_array.shape[:2]

        mask = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        with torch.inference_mode():

            for top in range(0, height, IMAGE_SIZE):

                for left in range(0, width, IMAGE_SIZE):

                    bottom = min(top + IMAGE_SIZE, height)
                    right = min(left + IMAGE_SIZE, width)

                    tile = image_array[
                        top:bottom,
                        left:right
                    ]

                    tile_h, tile_w = tile.shape[:2]

                    # Pad edge tiles to 512x512
                    padded = np.pad(
                        tile,
                        (
                            (0, IMAGE_SIZE - tile_h),
                            (0, IMAGE_SIZE - tile_w),
                            (0, 0)
                        ),
                        mode="reflect" if tile_h > 1 and tile_w > 1 else "edge"
                    )

                    tile_image = Image.fromarray(
                        padded.astype(np.uint8)
                    )

                    tensor = preprocess_image(
                        tile_image
                    ).unsqueeze(0).to(DEVICE)

                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.float16,
                        enabled=(DEVICE.type == "cuda")
                    ):
                        logits = building_model(tensor)

                    probabilities = torch.sigmoid(logits)

                    prediction = (
                        probabilities[0, 0]
                        .float()
                        .cpu()
                        .numpy()
                        >= THRESHOLD
                    ).astype(np.uint8)

                    mask[top:bottom, left:right] = (
                        prediction[:tile_h, :tile_w]
                    )

    # Count connected building regions
    labels, component_count = ndimage.label(mask)

    component_sizes = np.bincount(
        labels.ravel()
    )

    valid_labels = np.where(
        component_sizes >= MIN_BUILDING_AREA
    )[0]

    valid_labels = valid_labels[
        valid_labels != 0
    ]

    filtered_mask = np.isin(
        labels,
        valid_labels
    ).astype(np.uint8)

    estimated_count = len(valid_labels)

    building_pixels = int(
        filtered_mask.sum()
    )

    total_pixels = (
        original_width * original_height
    )

    building_percentage = (
        building_pixels / total_pixels
    ) * 100

    return {
        "mask": filtered_mask * 255,
        "estimated_building_count": estimated_count,
        "building_pixels": building_pixels,
        "building_percentage": round(
            building_percentage,
            2
        ),
        "image_width": original_width,
        "image_height": original_height
    }
