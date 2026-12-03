
import torch
from torch.utils.data import DataLoader

from levir_dataset import LEVIRDataset
from siamese_unet import SiameseUNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_ROOT = "data/LEVIR-CD/raw"
MODEL_PATH = "models/siamese_unet_augmented_best.pth"
BATCH_SIZE = 2
THRESHOLD = 0.30

# Validation dataset
val_dataset = LEVIRDataset(DATA_ROOT, split="val")
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Load augmented model
model = SiameseUNet().to(DEVICE)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
)
model.eval()

TP = FP = FN = TN = 0

print("Device:", DEVICE)
print("Validation samples:", len(val_dataset))

with torch.no_grad():
    for image_a, image_b, masks in val_loader:
        image_a = image_a.to(DEVICE)
        image_b = image_b.to(DEVICE)
        masks = masks.to(DEVICE)

        logits = model(image_a, image_b)
        predictions = torch.sigmoid(logits) >= THRESHOLD
        actual = masks >= 0.5

        TP += (predictions & actual).sum().item()
        FP += (predictions & ~actual).sum().item()
        FN += (~predictions & actual).sum().item()
        TN += (~predictions & ~actual).sum().item()

precision = TP / (TP + FP + 1e-8)
recall = TP / (TP + FN + 1e-8)
f1 = 2 * precision * recall / (precision + recall + 1e-8)
iou = TP / (TP + FP + FN + 1e-8)
accuracy = (TP + TN) / (TP + TN + FP + FN + 1e-8)

print("\n===== AUGMENTED MODEL: VALIDATION RESULTS =====")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"IoU:       {iou:.4f}")
print(f"Accuracy:  {accuracy:.4f}")
