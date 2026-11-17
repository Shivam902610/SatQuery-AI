
import torch
from torch.utils.data import DataLoader
from pathlib import Path

from levir_dataset import LEVIRDataset
from siamese_unet import SiameseUNet


# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_ROOT = "data/LEVIR-CD/raw"
MODEL_PATH = Path("models/siamese_unet_best.pth")

BATCH_SIZE = 2

THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6]


# Load validation dataset
val_dataset = LEVIRDataset(
    DATA_ROOT,
    split="val",
    augment=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)


# Load baseline model
model = SiameseUNet().to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
)

model.eval()


# Store predictions and ground truth
all_probabilities = []
all_targets = []

print("Device:", DEVICE)
print("Validation samples:", len(val_dataset))

with torch.no_grad():

    for image_a, image_b, masks in val_loader:

        image_a = image_a.to(DEVICE)
        image_b = image_b.to(DEVICE)

        predictions = model(image_a, image_b)

        probabilities = torch.sigmoid(predictions)

        all_probabilities.append(probabilities.cpu())
        all_targets.append(masks.cpu())


all_probabilities = torch.cat(all_probabilities, dim=0)
all_targets = torch.cat(all_targets, dim=0)


# Evaluate different thresholds
print("\n========== VALIDATION THRESHOLD RESULTS ==========")

best_threshold = None
best_f1 = -1.0

for threshold in THRESHOLDS:

    predicted_masks = (all_probabilities >= threshold)
    actual_masks = (all_targets >= 0.5)

    tp = (predicted_masks & actual_masks).sum().item()
    fp = (predicted_masks & ~actual_masks).sum().item()
    fn = (~predicted_masks & actual_masks).sum().item()
    tn = (~predicted_masks & ~actual_masks).sum().item()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)

    f1 = (
        2 * precision * recall /
        (precision + recall + 1e-8)
    )

    iou = tp / (tp + fp + fn + 1e-8)
    accuracy = (tp + tn) / (tp + fp + fn + tn + 1e-8)

    print(
        f"\nThreshold: {threshold:.2f}"
        f"\nPrecision: {precision:.4f}"
        f"\nRecall:    {recall:.4f}"
        f"\nF1 Score:  {f1:.4f}"
        f"\nIoU:       {iou:.4f}"
        f"\nAccuracy:  {accuracy:.4f}"
    )

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold


print("\n========== BEST VALIDATION THRESHOLD ==========")
print("Best threshold:", best_threshold)
print("Best validation F1:", round(best_f1, 4))
