
import torch
from torch.utils.data import DataLoader
from pathlib import Path

from levir_dataset import LEVIRDataset
from siamese_resnet34_unet import SiameseResNet34UNet


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATA_ROOT = "data/LEVIR-CD/raw"

MODEL_PATH = Path(
    "models/siamese_resnet34_unet_frozen_best.pth"
)

# Validation dataset
val_dataset = LEVIRDataset(
    DATA_ROOT,
    split="val",
    image_size=256,
    augment=False,
    normalize=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=2,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

# Load model
model = SiameseResNet34UNet(
    pretrained=False
).to(DEVICE)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

all_predictions = []
all_targets = []

print("Device:", DEVICE)
print("Validation images:", len(val_dataset))

# Generate predictions
with torch.no_grad():

    for image_a, image_b, masks in val_loader:

        image_a = image_a.to(DEVICE)
        image_b = image_b.to(DEVICE)

        logits = model(image_a, image_b)

        probabilities = torch.sigmoid(logits)

        all_predictions.append(
            probabilities.cpu()
        )

        all_targets.append(
            masks.cpu()
        )

all_predictions = torch.cat(
    all_predictions,
    dim=0
)

all_targets = torch.cat(
    all_targets,
    dim=0
)


# Evaluate multiple thresholds
thresholds = [
    0.10, 0.15, 0.20, 0.25,
    0.30, 0.35, 0.40, 0.45,
    0.50, 0.60, 0.70
]

best_f1 = 0.0
best_threshold = 0.0

print("\nValidation Results")
print("-" * 65)

for threshold in thresholds:

    predictions = all_predictions >= threshold
    actual = all_targets >= 0.5

    TP = (predictions & actual).sum().item()
    FP = (predictions & ~actual).sum().item()
    FN = (~predictions & actual).sum().item()

    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)

    f1 = (
        2 * precision * recall /
        (precision + recall + 1e-8)
    )

    iou = TP / (TP + FP + FN + 1e-8)

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f} | "
        f"IoU: {iou:.4f}"
    )

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

print("\nBest validation threshold:", best_threshold)
print("Best validation F1:", round(best_f1, 4))
