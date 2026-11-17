
import torch
from torch.utils.data import DataLoader

from levir_patch_dataset import LEVIRPatchDataset
from siamese_unet import SiameseUNet


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATA_ROOT = "data/LEVIR-CD/raw"
MODEL_PATH = "models/siamese_unet_512_best.pth"

BATCH_SIZE = 2

THRESHOLDS = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70
]


# Load validation dataset only
val_dataset = LEVIRPatchDataset(
    DATA_ROOT,
    split="val",
    patch_size=512,
    augment=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)


# Load model
model = SiameseUNet().to(DEVICE)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()


# Store predictions and ground truth
all_probabilities = []
all_masks = []

with torch.no_grad():

    for image_a, image_b, masks in val_loader:

        image_a = image_a.to(DEVICE)
        image_b = image_b.to(DEVICE)

        logits = model(image_a, image_b)

        probabilities = torch.sigmoid(logits)

        all_probabilities.append(
            probabilities.cpu()
        )

        all_masks.append(
            masks.cpu()
        )


all_probabilities = torch.cat(all_probabilities)
all_masks = torch.cat(all_masks) >= 0.5


# Evaluate different thresholds
best_f1 = 0.0
best_threshold = 0.5

print("\n========== 512 VALIDATION THRESHOLD TUNING ==========")

for threshold in THRESHOLDS:

    predictions = all_probabilities >= threshold

    TP = (predictions & all_masks).sum().item()
    FP = (predictions & ~all_masks).sum().item()
    FN = (~predictions & all_masks).sum().item()
    TN = (~predictions & ~all_masks).sum().item()

    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)

    f1 = (
        2 * precision * recall
        / (precision + recall + 1e-8)
    )

    iou = TP / (TP + FP + FN + 1e-8)

    accuracy = (
        (TP + TN)
        / (TP + TN + FP + FN + 1e-8)
    )

    print(
        f"\nThreshold: {threshold:.2f}"
        f"\nPrecision: {precision:.4f}"
        f"\nRecall:    {recall:.4f}"
        f"\nF1:        {f1:.4f}"
        f"\nIoU:       {iou:.4f}"
        f"\nAccuracy:  {accuracy:.4f}"
    )

    if f1 > best_f1:

        best_f1 = f1
        best_threshold = threshold


print("\n========== BEST VALIDATION RESULT ==========")

print("Best threshold:", best_threshold)
print("Best validation F1:", round(best_f1, 4))
