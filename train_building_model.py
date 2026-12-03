
import csv
import random
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import segmentation_models_pytorch as smp


# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path("data/buildings/spacenet2_paris/processed")

TRAIN_CSV = ROOT / "train.csv"
VAL_CSV = ROOT / "val.csv"

INITIAL_WEIGHTS = Path("models/building_unetplusplus/model.pth")

OUTPUT_DIR = Path("models/building_spacenet2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = OUTPUT_DIR / "building_unetplusplus_best.pth"
LAST_MODEL_PATH = OUTPUT_DIR / "building_unetplusplus_last.pth"

IMAGE_SIZE = 512

BATCH_SIZE = 1
EPOCHS = 20

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

NUM_WORKERS = 0
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


# =====================================================
# REPRODUCIBILITY
# =====================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = True


# =====================================================
# DATASET
# =====================================================

class BuildingDataset(Dataset):

    def __init__(self, csv_path, training=False):

        self.training = training

        with open(csv_path, newline="", encoding="utf-8") as f:
            self.samples = list(csv.DictReader(f))

        print(
            f"Loaded {len(self.samples)} samples from {csv_path.name}"
        )

    def __len__(self):
        return len(self.samples)

    def load_image(self, path):

        with rasterio.open(path) as src:

            image = src.read(
                indexes=[1, 2, 3],
                out_shape=(
                    3,
                    IMAGE_SIZE,
                    IMAGE_SIZE
                ),
                resampling=rasterio.enums.Resampling.bilinear
            )

        image = np.transpose(image, (1, 2, 0))
        image = image.astype(np.float32)

        # Percentile stretch to handle uint16 satellite imagery.
        # Stretch each channel independently.
        for channel in range(3):

            values = image[:, :, channel]

            low, high = np.percentile(
                values,
                [2, 98]
            )

            if high > low:
                image[:, :, channel] = np.clip(
                    (values - low) / (high - low),
                    0,
                    1
                )
            else:
                image[:, :, channel] = 0

        return image

    def load_mask(self, path):

        mask = Image.open(path).convert("L")

        mask = mask.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.NEAREST
        )

        mask = np.array(mask)

        mask = (mask > 127).astype(np.float32)

        return mask

    def __getitem__(self, index):

        sample = self.samples[index]

        image = self.load_image(sample["image"])
        mask = self.load_mask(sample["mask"])

        # Synchronized augmentations
        if self.training:

            if random.random() < 0.5:
                image = np.fliplr(image).copy()
                mask = np.fliplr(mask).copy()

            if random.random() < 0.5:
                image = np.flipud(image).copy()
                mask = np.flipud(mask).copy()

            if random.random() < 0.5:
                k = random.randint(1, 3)
                image = np.rot90(image, k).copy()
                mask = np.rot90(mask, k).copy()

        # ImageNet normalization
        image = (image - MEAN) / STD

        image = np.transpose(image, (2, 0, 1))

        image_tensor = torch.from_numpy(
            image.astype(np.float32)
        )

        mask_tensor = torch.from_numpy(
            mask.astype(np.float32)
        ).unsqueeze(0)

        return image_tensor, mask_tensor


# =====================================================
# LOSS FUNCTION
# =====================================================

class BCEDiceLoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):

        bce_loss = self.bce(logits, targets)

        probabilities = torch.sigmoid(logits)

        intersection = (
            probabilities * targets
        ).sum(dim=(1, 2, 3))

        denominator = (
            probabilities.sum(dim=(1, 2, 3))
            + targets.sum(dim=(1, 2, 3))
        )

        dice = (
            2.0 * intersection + 1e-6
        ) / (
            denominator + 1e-6
        )

        dice_loss = 1.0 - dice.mean()

        return bce_loss + dice_loss


# =====================================================
# METRICS
# =====================================================

def calculate_metrics(logits, targets):

    predictions = torch.sigmoid(logits) >= 0.5
    targets = targets >= 0.5

    predictions = predictions.bool()
    targets = targets.bool()

    tp = (predictions & targets).sum().item()
    fp = (predictions & ~targets).sum().item()
    fn = (~predictions & targets).sum().item()

    return tp, fp, fn


def metrics_from_counts(tp, fp, fn):

    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)

    f1 = (
        2 * precision * recall
    ) / (
        precision + recall + 1e-7
    )

    iou = tp / (tp + fp + fn + 1e-7)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou
    }


# =====================================================
# MODEL
# =====================================================

def load_model():

    print("\nLoading U-Net++ EfficientNet-B4...")

    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b4",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None
    )

    state_dict = torch.load(
        INITIAL_WEIGHTS,
        map_location="cpu",
        weights_only=True
    )

    # Original WHU model has two output classes.
    # Convert its building/background classifier to
    # a single building-vs-background logit.
    converted = {}

    for key, value in state_dict.items():

        if key.startswith("segmentation_head."):

            continue

        converted[key] = value

    head_weight = state_dict["segmentation_head.0.weight"]
    head_bias = state_dict["segmentation_head.0.bias"]

    converted["segmentation_head.0.weight"] = (
        head_weight[1:2] - head_weight[0:1]
    )

    converted["segmentation_head.0.bias"] = (
        head_bias[1:2] - head_bias[0:1]
    )

    model.load_state_dict(converted, strict=True)

    model.to(DEVICE)

    print("Pretrained WHU weights loaded successfully.")

    return model


# =====================================================
# TRAINING
# =====================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler
):

    model.train()

    total_loss = 0

    tp = fp = fn = 0

    for batch_index, (images, masks) in enumerate(loader):

        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(DEVICE == "cuda")
        ):

            logits = model(images)

            loss = criterion(logits, masks)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

        a, b, c = calculate_metrics(logits.detach(), masks)

        tp += a
        fp += b
        fn += c

        if (batch_index + 1) % 100 == 0:
            print(
                f"Training batch: {batch_index + 1}/{len(loader)}"
            )

    metrics = metrics_from_counts(tp, fp, fn)

    return total_loss / len(loader), metrics


# =====================================================
# VALIDATION
# =====================================================

def validate(model, loader, criterion):

    model.eval()

    total_loss = 0

    tp = fp = fn = 0

    with torch.inference_mode():

        for images, masks in loader:

            images = images.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(DEVICE == "cuda")
            ):

                logits = model(images)

                loss = criterion(logits, masks)

            total_loss += loss.item()

            a, b, c = calculate_metrics(logits, masks)

            tp += a
            fp += b
            fn += c

    metrics = metrics_from_counts(tp, fp, fn)

    return total_loss / len(loader), metrics


# =====================================================
# MAIN
# =====================================================

def main():

    print("======================================")
    print(" SATQUERY AI - BUILDING MODEL TRAINING")
    print("======================================")

    print("Device:", DEVICE)

    if DEVICE == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    if not INITIAL_WEIGHTS.exists():
        raise FileNotFoundError(INITIAL_WEIGHTS)

    if not TRAIN_CSV.exists() or not VAL_CSV.exists():
        raise FileNotFoundError("Training or validation CSV missing.")

    train_dataset = BuildingDataset(
        TRAIN_CSV,
        training=True
    )

    val_dataset = BuildingDataset(
        VAL_CSV,
        training=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda")
    )

    model = load_model()

    criterion = BCEDiceLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE == "cuda")
    )

    best_iou = 0.0

    history = []

    for epoch in range(EPOCHS):

        print(f"\n========== EPOCH {epoch + 1}/{EPOCHS} ==========")

        train_loss, train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler
        )

        val_loss, val_metrics = validate(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_metrics["iou"])

        print(f"\nTrain Loss: {train_loss:.4f}")
        print(f"Val Loss:   {val_loss:.4f}")

        print("\nTRAIN METRICS")

        for name, value in train_metrics.items():
            print(f"{name.upper()}: {value:.4f}")

        print("\nVALIDATION METRICS")

        for name, value in val_metrics.items():
            print(f"{name.upper()}: {value:.4f}")

        print(
            "Learning Rate:",
            optimizer.param_groups[0]["lr"]
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **{
                f"val_{k}": v
                for k, v in val_metrics.items()
            }
        })

        # Save last checkpoint every epoch
        torch.save(
            model.state_dict(),
            LAST_MODEL_PATH
        )

        # Save best checkpoint
        if val_metrics["iou"] > best_iou:

            best_iou = val_metrics["iou"]

            torch.save(
                model.state_dict(),
                BEST_MODEL_PATH
            )

            print("\nBEST MODEL CHECKPOINT SAVED!")

        print("========================================")

        torch.cuda.empty_cache() if DEVICE == "cuda" else None

    # Save training history
    history_path = OUTPUT_DIR / "training_history.csv"

    with open(
        history_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)

    print("\n========== TRAINING COMPLETE ==========")

    print(f"Best validation IoU: {best_iou:.4f}")
    print(f"Best model: {BEST_MODEL_PATH}")
    print(f"Last model: {LAST_MODEL_PATH}")
    print(f"History: {history_path}")

    print("=======================================")


if __name__ == "__main__":
    main()
