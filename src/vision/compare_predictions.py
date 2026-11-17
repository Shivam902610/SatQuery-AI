
from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from siamese_unet import SiameseUNet


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_ROOT = Path("data/LEVIR-CD/raw")

MODELS = {
    "256 Model": {
        "path": Path("models/siamese_unet_best.pth"),
        "size": 256,
        "threshold": 0.30,
    },
    "512 Model": {
        "path": Path("models/siamese_unet_512_best.pth"),
        "size": 512,
        "threshold": 0.15,
    },
}


def load_image(path, size):
    image = Image.open(path).convert("RGB")
    resized = image.resize(
        (size, size),
        Image.Resampling.BILINEAR
    )

    array = np.array(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    return tensor.unsqueeze(0)


def calculate_metrics(prediction, actual):
    tp = np.logical_and(prediction, actual).sum()
    fp = np.logical_and(prediction, ~actual).sum()
    fn = np.logical_and(~prediction, actual).sum()

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    iou = tp / (tp + fp + fn) if tp + fp + fn else 0

    return precision, recall, f1, iou


def predict(model_path, image_a_path, image_b_path, size, threshold):

    model = SiameseUNet().to(DEVICE)

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    image_a = load_image(image_a_path, size).to(DEVICE)
    image_b = load_image(image_b_path, size).to(DEVICE)

    with torch.no_grad():
        logits = model(image_a, image_b)
        probabilities = torch.sigmoid(logits)
        prediction = (probabilities >= threshold).float()

    prediction_array = (
        prediction.squeeze().cpu().numpy() > 0
    )

    return prediction_array


def create_error_map(prediction, actual):
    true_positive = prediction & actual
    false_positive = prediction & ~actual
    false_negative = ~prediction & actual

    error_map = np.zeros(
        (*prediction.shape, 3),
        dtype=np.uint8
    )

    error_map[true_positive] = [0, 255, 0]
    error_map[false_positive] = [255, 0, 0]
    error_map[false_negative] = [0, 0, 255]

    return error_map


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--filename", default="test_1.png")
    args = parser.parse_args()

    filename = args.filename

    image_a_path = DATA_ROOT / "test" / "A" / filename
    image_b_path = DATA_ROOT / "test" / "B" / filename
    label_path = DATA_ROOT / "test" / "label" / filename

    for path in [image_a_path, image_b_path, label_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    image_a = np.array(
        Image.open(image_a_path).convert("RGB")
    )
    image_b = np.array(
        Image.open(image_b_path).convert("RGB")
    )

    ground_truth = (
        np.array(Image.open(label_path).convert("L")) > 0
    )

    original_size = (image_a.shape[1], image_a.shape[0])

    if image_a.shape[:2] != image_b.shape[:2]:
        raise ValueError("Input images must have the same dimensions.")

    predictions = {}
    metrics = {}

    for name, config in MODELS.items():

        if not config["path"].exists():
            raise FileNotFoundError(config["path"])

        print(f"Running {name}...")

        prediction = predict(
            config["path"],
            image_a_path,
            image_b_path,
            config["size"],
            config["threshold"]
        )

        prediction_image = Image.fromarray(
            prediction.astype(np.uint8) * 255
        )

        prediction_image = prediction_image.resize(
            original_size,
            Image.Resampling.NEAREST
        )

        prediction = np.array(prediction_image) > 0

        predictions[name] = prediction
        metrics[name] = calculate_metrics(
            prediction,
            ground_truth
        )

    # Print numerical comparison
    print("\n========== INDIVIDUAL IMAGE COMPARISON ==========")

    for name, values in metrics.items():
        precision, recall, f1, iou = values

        print(f"\n{name}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1:        {f1:.4f}")
        print(f"IoU:       {iou:.4f}")

    # Visualization
    fig, axes = plt.subplots(3, 3, figsize=(17, 15))

    axes[0, 0].imshow(image_a)
    axes[0, 0].set_title("Image A - Earlier")

    axes[0, 1].imshow(image_b)
    axes[0, 1].set_title("Image B - Later")

    axes[0, 2].imshow(ground_truth, cmap="gray")
    axes[0, 2].set_title("Ground Truth")

    for index, name in enumerate(MODELS):
        prediction = predictions[name]
        row = index + 1

        axes[row, 0].imshow(image_b)
        axes[row, 0].imshow(
            prediction,
            cmap="Reds",
            alpha=0.45
        )
        axes[row, 0].set_title(f"{name} - Overlay")

        axes[row, 1].imshow(
            prediction,
            cmap="gray"
        )
        axes[row, 1].set_title(f"{name} - Predicted Mask")

        axes[row, 2].imshow(
            create_error_map(prediction, ground_truth)
        )
        axes[row, 2].set_title(
            f"{name} - Error Map\n"
            "Green=Correct, Red=False Positive, Blue=Missed"
        )

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(
        f"256 vs 512 Change Detection - {filename}",
        fontsize=16
    )

    plt.tight_layout()

    output_dir = Path("evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"comparison_{Path(filename).stem}.png"

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()

    print("\nComparison saved to:", output_path)


if __name__ == "__main__":
    main()
