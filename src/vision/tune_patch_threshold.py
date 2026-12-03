
import torch
from torch.utils.data import DataLoader

from levir_patch_dataset import LEVIRPatchDataset
from siamese_unet import SiameseUNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = LEVIRPatchDataset(
    "data/LEVIR-CD/raw", split="val", patch_size=512
)
loader = DataLoader(dataset, batch_size=1, shuffle=False)

model = SiameseUNet().to(DEVICE)
model.load_state_dict(torch.load(
    "models/siamese_unet_patch_best.pth",
    map_location=DEVICE,
    weights_only=True
))
model.eval()

thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]

results = {t: [0, 0, 0] for t in thresholds}

with torch.no_grad():
    for a, b, mask in loader:
        a, b = a.to(DEVICE), b.to(DEVICE)
        actual = mask.to(DEVICE) >= 0.5

        probabilities = torch.sigmoid(model(a, b))

        for t in thresholds:
            pred = probabilities >= t

            results[t][0] += (pred & actual).sum().item()
            results[t][1] += (pred & ~actual).sum().item()
            results[t][2] += (~pred & actual).sum().item()

print("\nThreshold | Precision | Recall | F1 | IoU")

for t, (tp, fp, fn) in results.items():
    p = tp / (tp + fp + 1e-8)
    r = tp / (tp + fn + 1e-8)
    f1 = 2 * p * r / (p + r + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)

    print(f"{t:.2f}      | {p:.4f}    | {r:.4f} | {f1:.4f} | {iou:.4f}")
