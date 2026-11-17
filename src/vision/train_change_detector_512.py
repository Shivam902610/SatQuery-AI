
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path

from levir_patch_dataset import LEVIRPatchDataset
from siamese_unet import SiameseUNet
from losses import BCEDiceLoss


# Configuration
BATCH_SIZE = 2
EPOCHS = 20
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATA_ROOT = "data/LEVIR-CD/raw"

MODEL_PATH = Path(
    "models/siamese_unet_512_best.pth"
)


# Datasets
train_dataset = LEVIRPatchDataset(
    DATA_ROOT,
    split="train",
    patch_size=512,
    augment=True
)

val_dataset = LEVIRPatchDataset(
    DATA_ROOT,
    split="val",
    patch_size=512,
    augment=False
)


# Data loaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)


# Model and loss
model = SiameseUNet().to(DEVICE)

criterion = BCEDiceLoss(
    bce_weight=0.5,
    dice_weight=0.5
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3,
    min_lr=1e-6
)


# Early stopping
early_stopping_patience = 6
epochs_without_improvement = 0

best_val_loss = float("inf")

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


# Training information
print("Device:", DEVICE)
print("Training patches:", len(train_dataset))
print("Validation patches:", len(val_dataset))
print("Batch size:", BATCH_SIZE)
print("Patch size: 512 x 512")


# Training loop
for epoch in range(EPOCHS):

    model.train()
    train_loss = 0.0

    for image_a, image_b, masks in train_loader:

        image_a = image_a.to(DEVICE)
        image_b = image_b.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        predictions = model(image_a, image_b)

        loss = criterion(
            predictions,
            masks
        )

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)


    # Validation
    model.eval()
    val_loss = 0.0

    with torch.no_grad():

        for image_a, image_b, masks in val_loader:

            image_a = image_a.to(DEVICE)
            image_b = image_b.to(DEVICE)
            masks = masks.to(DEVICE)

            predictions = model(image_a, image_b)

            loss = criterion(
                predictions,
                masks
            )

            val_loss += loss.item()

    val_loss /= len(val_loader)

    scheduler.step(val_loss)

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Learning Rate: {current_lr:.6f}"
    )


    # Save best checkpoint
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        epochs_without_improvement = 0

        print("Best 512 model saved!")

    else:

        epochs_without_improvement += 1


    # Early stopping
    if epochs_without_improvement >= early_stopping_patience:

        print("Early stopping triggered!")
        break


print("\n512 Training completed!")

print("Best validation loss:", best_val_loss)

print("Model location:", MODEL_PATH)

print(
    "Peak GPU memory:",
    round(
        torch.cuda.max_memory_allocated() / 1024**3,
        2
    ) if DEVICE.type == "cuda" else "CPU"
)
