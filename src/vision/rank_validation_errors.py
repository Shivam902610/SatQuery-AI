
from pathlib import Path
import csv
import torch

from torch.utils.data import DataLoader
from levir_dataset import LEVIRDataset
from siamese_unet import SiameseUNet


# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT = "data/LEVIR-CD/raw"
MODEL_PATH = "models/siamese_unet_best.pth"

THRESHOLD = 0.30
BATCH_SIZE = 2

OUTPUT_DIR = Path("evaluation/validation_ranking")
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


results = []

print("Device:", DEVICE)
print("Analyzing", len(dataset), "validation samples...")


# Evaluate each image separately
with torch.no_grad():

    for index, (image_a, image_b, mask) in enumerate(dataset):

        image_a = image_a.unsqueeze(0).to(DEVICE)
        image_b = image_b.unsqueeze(0).to(DEVICE)
        mask = mask.to(DEVICE) >= 0.5

        logits = model(image_a, image_b)
        probabilities = torch.sigmoid(logits)[0, 0]
        prediction = probabilities >= THRESHOLD

        tp = (prediction & mask[0]).sum().item()
        fp = (prediction & ~mask[0]).sum().item()
        fn = (~prediction & mask[0]).sum().item()

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        results.append({
            "image": index + 1,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1
        })


# Save complete report
csv_path = OUTPUT_DIR / "validation_error_ranking.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)


# Print rankings
def show_ranking(title, key, reverse=True, count=10):

    print(f"\n========== {title} ==========")

    ranked = sorted(
        results,
        key=lambda item: item[key],
        reverse=reverse
    )

    for item in ranked[:count]:

        print(
            f"Image {item['image']:02d} | "
            f"TP: {item['TP']:6d} | "
            f"FP: {item['FP']:6d} | "
            f"FN: {item['FN']:6d} | "
            f"F1: {item['f1']:.4f}"
        )


show_ranking("MOST FALSE NEGATIVES", "FN")
show_ranking("MOST FALSE POSITIVES", "FP")
show_ranking("LOWEST F1 SCORE", "f1", reverse=False)
show_ranking("BEST F1 SCORE", "f1", reverse=True)


print("\nReport saved to:", csv_path)
print("Validation ranking completed!")
