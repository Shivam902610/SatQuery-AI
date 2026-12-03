
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt

from levir_dataset import LEVIRDataset
from siamese_unet import SiameseUNet


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_ROOT = "data/LEVIR-CD/raw"
MODEL_PATH = "models/siamese_unet_best.pth"

THRESHOLD = 0.30

# Image numbers from our validation ranking (1-based)
SELECTED_IMAGES = [48, 33, 39, 13, 47, 28]

OUTPUT_DIR = Path("evaluation/hard_samples")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


dataset = LEVIRDataset(DATA_ROOT, split="val")

model = SiameseUNet().to(DEVICE)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)
model.eval()


print("Device:", DEVICE)

for image_number in SELECTED_IMAGES:

    # Convert 1-based image number to dataset index
    image_a, image_b, mask = dataset[image_number - 1]

    with torch.no_grad():
        logits = model(
            image_a.unsqueeze(0).to(DEVICE),
            image_b.unsqueeze(0).to(DEVICE)
        )

        probability = torch.sigmoid(logits)[0, 0].cpu().numpy()

    prediction = probability >= THRESHOLD
    ground_truth = mask[0].numpy() >= 0.5

    a = image_a.permute(1, 2, 0).numpy()
    b = image_b.permute(1, 2, 0).numpy()

    # Error map: Green=TP, Red=FP, Blue=FN
    error_map = np.zeros((*ground_truth.shape, 3), dtype=np.uint8)

    error_map[prediction & ground_truth] = [0, 255, 0]
    error_map[prediction & ~ground_truth] = [255, 0, 0]
    error_map[~prediction & ground_truth] = [0, 0, 255]

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))

    panels = [
        (a, "Image A", None),
        (b, "Image B", None),
        (ground_truth, "Ground Truth", "gray"),
        (prediction, "Prediction", "gray"),
        (probability, "Probability", "viridis"),
        (error_map, "Error Map: Green=TP, Red=FP, Blue=FN", None)
    ]

    for ax, (image, title, cmap) in zip(axes.flat, panels):
        if cmap:
            ax.imshow(image, cmap=cmap, vmin=0, vmax=1)
        else:
            ax.imshow(image)

        ax.set_title(title)
        ax.axis("off")

    plt.suptitle(f"Validation Image {image_number}")
    plt.tight_layout()

    output_path = OUTPUT_DIR / f"validation_{image_number}.png"

    plt.savefig(output_path, dpi=130)
    plt.close(fig)

    print("Saved:", output_path)

print("\nHard sample visualization completed!")
