
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from levir_patch_dataset import LEVIRPatchDataset
from siamese_unet import SiameseUNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_ROOT = "data/LEVIR-CD/raw"
MODEL_PATH = "models/siamese_unet_patch_best.pth"

BATCH_SIZE = 1
EPOCHS = 20
LEARNING_RATE = 0.001

train_dataset = LEVIRPatchDataset(
    DATA_ROOT, split="train", patch_size=512, augment=False
)

val_dataset = LEVIRPatchDataset(
    DATA_ROOT, split="val", patch_size=512, augment=False
)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE,
    shuffle=True, num_workers=0
)

val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0
)

model = SiameseUNet().to(DEVICE)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(
    model.parameters(), lr=LEARNING_RATE
)

best_val_loss = float("inf")

print("Device:", DEVICE)
print("Training patches:", len(train_dataset))
print("Validation patches:", len(val_dataset))

for epoch in range(EPOCHS):

    model.train()
    train_loss = 0.0

    for a, b, mask in train_loader:
        a, b, mask = a.to(DEVICE), b.to(DEVICE), mask.to(DEVICE)

        optimizer.zero_grad()
        output = model(a, b)
        loss = criterion(output, mask)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for a, b, mask in val_loader:
            a, b, mask = a.to(DEVICE), b.to(DEVICE), mask.to(DEVICE)

            output = model(a, b)
            loss = criterion(output, mask)
            val_loss += loss.item()

    val_loss /= len(val_loader)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f}"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), MODEL_PATH)
        print("Best patch model saved!")

print("\nTraining completed.")
print("Best validation loss:", best_val_loss)
