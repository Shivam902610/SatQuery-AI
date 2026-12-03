
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from levir_dataset import LEVIRDataset
from siamese_resnet34_unet import SiameseResNet34UNet


# ---------------- CONFIGURATION ----------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 2
EPOCHS = 20

ENCODER_LR = 1e-5
DECODER_LR = 1e-3

PATIENCE = 6

DATA_ROOT = "data/LEVIR-CD/raw"

CHECKPOINT_PATH = (
    "models/siamese_resnet34_unet_partial_best.pth"
)


# ---------------- DATASETS ----------------

train_dataset = LEVIRDataset(
    root=DATA_ROOT,
    split="train",
    image_size=256,
    augment=True,
    normalize=True
)

val_dataset = LEVIRDataset(
    root=DATA_ROOT,
    split="val",
    image_size=256,
    augment=False,
    normalize=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

print(f"Training images: {len(train_dataset)}")
print(f"Validation images: {len(val_dataset)}")
print(f"Device: {DEVICE}")


# ---------------- MODEL ----------------

model = SiameseResNet34UNet(
    pretrained=True,
    trainable_layers=("layer3", "layer4")
).to(DEVICE)


# ---------------- OPTIMIZER ----------------

encoder_params = []
decoder_params = []

for name, param in model.named_parameters():

    if not param.requires_grad:
        continue

    if name.startswith(("layer3.", "layer4.")):
        encoder_params.append(param)
    else:
        decoder_params.append(param)

optimizer = Adam(
    [
        {
            "params": encoder_params,
            "lr": ENCODER_LR
        },
        {
            "params": decoder_params,
            "lr": DECODER_LR
        }
    ]
)

criterion = nn.BCEWithLogitsLoss()

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3,
    min_lr=1e-6
)


# ---------------- TRAINING ----------------

best_val_loss = float("inf")
early_stop_counter = 0

os.makedirs("models", exist_ok=True)

print("\nStarting partial fine-tuning...\n")

for epoch in range(EPOCHS):

    # Training phase
    model.train()

    train_loss = 0.0

    for image_a, image_b, mask in train_loader:

        image_a = image_a.to(DEVICE, non_blocking=True)
        image_b = image_b.to(DEVICE, non_blocking=True)
        mask = mask.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(image_a, image_b)

        loss = criterion(outputs, mask)

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)


    # Validation phase
    model.eval()

    val_loss = 0.0

    with torch.no_grad():

        for image_a, image_b, mask in val_loader:

            image_a = image_a.to(DEVICE, non_blocking=True)
            image_b = image_b.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)

            outputs = model(image_a, image_b)

            loss = criterion(outputs, mask)

            val_loss += loss.item()

    val_loss /= len(val_loader)

    scheduler.step(val_loss)

    encoder_lr = optimizer.param_groups[0]["lr"]
    decoder_lr = optimizer.param_groups[1]["lr"]

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"| Train Loss: {train_loss:.4f} "
        f"| Val Loss: {val_loss:.4f} "
        f"| Encoder LR: {encoder_lr:.6f} "
        f"| Decoder LR: {decoder_lr:.6f}"
    )


    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        early_stop_counter = 0

        torch.save(
            model.state_dict(),
            CHECKPOINT_PATH
        )

        print("  Best model saved!")

    else:

        early_stop_counter += 1

        print(
            f"  No improvement: "
            f"{early_stop_counter}/{PATIENCE}"
        )


    # Early stopping
    if early_stop_counter >= PATIENCE:

        print("\nEarly stopping triggered.")
        break


# ---------------- COMPLETION ----------------

print("\nTraining completed!")
print(f"Best validation loss: {best_val_loss:.4f}")
print(f"Checkpoint saved at: {CHECKPOINT_PATH}")
