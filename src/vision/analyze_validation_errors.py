
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from levir_dataset import LEVIRDataset
from siamese_unet import SiameseUNet


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_ROOT = "data/LEVIR-CD/raw"
MODEL_PATH = "models/siamese_unet_best.pth"

THRESHOLD = 0.30
BATCH_SIZE = 2
OUTPUT_DIR = Path("evaluation/validation_errors")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load validation dataset
dataset = LEVIRDataset(DATA_ROOT, split="val")

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# Load original baseline
model = SiameseUNet().to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.eval()


TP = FP = FN = TN = 0
saved = 0

print("Device:", DEVICE)
print("Validation samples:", len(dataset))


with torch.no_grad():

    for batch_idx, (image_a, image_b, masks) in enumerate(loader):

        image_a = image_a.to(DEVICE)
        image_b = image_b.to(DEVICE)
        masks = masks.to(DEVICE)

        logits = model(image_a, image_b)

        probabilities = torch.sigmoid(logits)
        predictions = probabilities >= THRESHOLD
        actual = masks >= 0.5

        TP += (predictions & actual).sum().item()
        FP += (predictions & ~actual).sum().item()
        FN += (~predictions & actual).sum().item()
        TN += (~predictions & ~actual).sum().item()

        for i in range(image_a.size(0)):

            if saved >= 12:
                continue

            a = image_a[i].cpu().permute(1, 2, 0).numpy()
            b = image_b[i].cpu().permute(1, 2, 0).numpy()

            gt = actual[i, 0].cpu().numpy()
            pred = predictions[i, 0].cpu().numpy()

            prob = probabilities[i, 0].cpu().numpy()

            # Error map:
            # Red = False Positive
            # Blue = False Negative
            # Green = True Positive
            error_map = np.zeros((*gt.shape, 3), dtype=np.uint8)

            error_map[(pred == 1) & (gt == 1)] = [0, 255, 0]
            error_map[(pred == 1) & (gt == 0)] = [255, 0, 0]
            error_map[(pred == 0) & (gt == 1)] = [0, 0, 255]

            fig, axes = plt.subplots(2, 3, figsize=(14, 9))

            axes[0, 0].imshow(a)
            axes[0, 0].set_title("Image A")

            axes[0, 1].imshow(b)
            axes[0, 1].set_title("Image B")

            axes[0, 2].imshow(gt, cmap="gray", vmin=0, vmax=1)
            axes[0, 2].set_title("Ground Truth")

            axes[1, 0].imshow(pred, cmap="gray", vmin=0, vmax=1)
            axes[1, 0].set_title("Predicted Change")

            axes[1, 1].imshow(prob, cmap="viridis", vmin=0, vmax=1)
            axes[1, 1].set_title("Change Probability")

            axes[1, 2].imshow(error_map)
            axes[1, 2].set_title(
                "Error Map (Green=TP, Red=FP, Blue=FN)"
            )

            for ax in axes.flat:
                ax.axis("off")

            plt.tight_layout()

            output_path = OUTPUT_DIR / f"validation_{saved + 1}.png"
            plt.savefig(output_path, dpi=120)
            plt.close(fig)

            saved += 1


precision = TP / (TP + FP + 1e-8)
recall = TP / (TP + FN + 1e-8)
f1 = 2 * precision * recall / (precision + recall + 1e-8)
iou = TP / (TP + FP + FN + 1e-8)

print("\n========== VALIDATION ERROR ANALYSIS ==========")
print(f"TP: {TP:,}")
print(f"FP: {FP:,}")
print(f"FN: {FN:,}")
print(f"TN: {TN:,}")

print(f"\nPrecision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"IoU:       {iou:.4f}")

print("\nSaved visualizations:", saved)
print("Output directory:", OUTPUT_DIR)
