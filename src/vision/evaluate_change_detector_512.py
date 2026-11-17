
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
THRESHOLD = 0.15


# Load test patches
test_dataset = LEVIRPatchDataset(
    DATA_ROOT,
    split="test",
    patch_size=512,
    augment=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)


# Load trained model
model = SiameseUNet().to(DEVICE)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()


# Metric counters
TP = 0
FP = 0
FN = 0
TN = 0


# Evaluation
with torch.no_grad():

    for image_a, image_b, masks in test_loader:

        image_a = image_a.to(DEVICE)
        image_b = image_b.to(DEVICE)
        masks = masks.to(DEVICE)

        logits = model(image_a, image_b)

        predictions = (
            torch.sigmoid(logits) >= THRESHOLD
        )

        actual = masks >= 0.5

        TP += (predictions & actual).sum().item()
        FP += (predictions & ~actual).sum().item()
        FN += (~predictions & actual).sum().item()
        TN += (~predictions & ~actual).sum().item()


# Calculate metrics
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


print("\n========== 512 TEST RESULTS ==========")

print("Device:", DEVICE)
print("Test patches:", len(test_dataset))
print("Threshold:", THRESHOLD)

print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"IoU:       {iou:.4f}")
print(f"Accuracy:  {accuracy:.4f}")

print("\nEvaluation completed!")
