
import torch
from torch.utils.data import DataLoader

from levir_patch_dataset import LEVIRPatchDataset
from siamese_unet import SiameseUNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = LEVIRPatchDataset(
    "data/LEVIR-CD/raw",
    split="test",
    patch_size=512,
    augment=False
)

loader = DataLoader(dataset, batch_size=1, shuffle=False)

model = SiameseUNet().to(DEVICE)
model.load_state_dict(torch.load(
    "models/siamese_unet_patch_best.pth",
    map_location=DEVICE,
    weights_only=True
))
model.eval()

TP = FP = FN = TN = 0

with torch.no_grad():
    for a, b, mask in loader:
        a, b, mask = a.to(DEVICE), b.to(DEVICE), mask.to(DEVICE)

        prediction = torch.sigmoid(model(a, b)) >= 0.10
        actual = mask >= 0.5

        TP += (prediction & actual).sum().item()
        FP += (prediction & ~actual).sum().item()
        FN += (~prediction & actual).sum().item()
        TN += (~prediction & ~actual).sum().item()

precision = TP / (TP + FP + 1e-8)
recall = TP / (TP + FN + 1e-8)
f1 = 2 * precision * recall / (precision + recall + 1e-8)
iou = TP / (TP + FP + FN + 1e-8)
accuracy = (TP + TN) / (TP + TN + FP + FN + 1e-8)

print("TP:", TP)
print("FP:", FP)
print("FN:", FN)
print("TN:", TN)

print("\n===== PATCH MODEL TEST RESULTS =====")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"IoU:       {iou:.4f}")
print(f"Accuracy:  {accuracy:.4f}")
print("Dataset patches:", len(dataset))
