
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path

from levir_dataset import LEVIRDataset
from siamese_resnet34_unet import SiameseResNet34UNet


# ---------------- CONFIGURATION ----------------

BATCH_SIZE = 2
EPOCHS = 20
LEARNING_RATE = 0.001

DATA_ROOT = "data/LEVIR-CD/raw"

MODEL_PATH = Path(
    "models/siamese_resnet34_unet_frozen_best.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ---------------- DATASETS ----------------

train_dataset = LEVIRDataset(
    DATA_ROOT,
    split="train",
    image_size=256,
    augment=True,
    normalize=True
)

val_dataset = LEVIRDataset(
    DATA_ROOT,
    split="val",
    image_size=256,
    augment=False,
    normalize=True
)


# ---------------- DATA LOADERS ----------------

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


# ---------------- MODEL ----------------

model = SiameseResNet34UNet(
    pretrained=True
).to(DEVICE)


# Freeze the complete ResNet34 encoder initially
encoder_modules = [
    model.conv1,
    model.bn1,
    model.layer1,
    model.layer2,
    model.layer3,
    model.layer4
]

for module in encoder_modules:
    for parameter in module.parameters():
        parameter.requires_grad = False


# BCE loss for a controlled comparison
criterion = nn.BCEWithLogitsLoss()

# Only decoder parameters are trainable
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE
)

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3,
    min_lr=1e-6
)


# ---------------- EARLY STOPPING ----------------

early_stopping_patience = 6
epochs_without_improvement = 0

best_val_loss = float("inf")

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ---------------- TRAINING INFORMATION ----------------

trainable_parameters = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

total_parameters = sum(
    p.numel() for p in model.parameters()
)

print("Device:", DEVICE)
print("GPU:", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU")
print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Batch size:", BATCH_SIZE)
print("Image size: 256 x 256")
print("Encoder: Pretrained ResNet34 (FROZEN)")
print("Loss: BCE")
print("Trainable parameters:", trainable_parameters)
print("Total parameters:", total_parameters)


# ---------------- TRAINING LOOP ----------------

for epoch in range(EPOCHS):

    model.train()

    # Keep frozen encoder BatchNorm statistics unchanged
    for module in encoder_modules:
        module.eval()

    train_loss = 0.0

    for image_a, image_b, masks in train_loader:

        image_a = image_a.to(DEVICE, non_blocking=True)
        image_b = image_b.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)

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


    # ---------------- VALIDATION ----------------

    model.eval()

    val_loss = 0.0

    with torch.no_grad():

        for image_a, image_b, masks in val_loader:

            image_a = image_a.to(DEVICE, non_blocking=True)
            image_b = image_b.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)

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
        f"LR: {current_lr:.6f}"
    )


    # ---------------- SAVE BEST MODEL ----------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print("Best model saved!")

    else:

        epochs_without_improvement += 1


    # ---------------- EARLY STOPPING ----------------

    if epochs_without_improvement >= early_stopping_patience:

        print("Early stopping triggered!")
        break


print("\nTraining completed!")
print("Best validation loss:", best_val_loss)
print("Model saved at:", MODEL_PATH)

if DEVICE.type == "cuda":
    print(
        "Peak GPU memory:",
        round(
            torch.cuda.max_memory_allocated() / 1024**3,
            2
        ),
        "GB"
    )
