
import argparse
from pathlib import Path

import torch
import numpy as np
from PIL import Image

from siamese_unet import SiameseUNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "models/siamese_unet_patch_best.pth"
PATCH_SIZE = 512
THRESHOLD = 0.10


def load_image(path):
    return np.array(
        Image.open(path).convert("RGB"),
        dtype=np.float32
    ) / 255.0


def predict(image_a, image_b, model):
    height, width, _ = image_a.shape

    if image_a.shape != image_b.shape:
        raise ValueError("Both images must have identical dimensions.")

    if height % PATCH_SIZE or width % PATCH_SIZE:
        raise ValueError("Image dimensions must be divisible by 512.")

    result = np.zeros((height, width), dtype=np.uint8)

    model.eval()

    with torch.no_grad():
        for top in range(0, height, PATCH_SIZE):
            for left in range(0, width, PATCH_SIZE):

                a = image_a[top:top+512, left:left+512]
                b = image_b[top:top+512, left:left+512]

                a = torch.from_numpy(a.copy()).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
                b = torch.from_numpy(b.copy()).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

                probabilities = torch.sigmoid(model(a, b))
                mask = (probabilities >= THRESHOLD).squeeze().cpu().numpy()

                result[top:top+512, left:left+512] = mask.astype(np.uint8) * 255

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_a", required=True)
    parser.add_argument("--image_b", required=True)
    parser.add_argument("--output", default="evaluation/patch_change_map.png")
    args = parser.parse_args()

    image_a = load_image(args.image_a)
    image_b = load_image(args.image_b)

    model = SiameseUNet().to(DEVICE)
    model.load_state_dict(torch.load(
        MODEL_PATH, map_location=DEVICE, weights_only=True
    ))

    change_map = predict(image_a, image_b, model)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(change_map).save(output)

    overlay = (image_b * 255).astype(np.uint8).copy()
    changed = change_map > 0
    overlay[changed] = (
        0.5 * overlay[changed] + 0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    overlay_path = output.with_name(output.stem + "_overlay.png")
    Image.fromarray(overlay).save(overlay_path)

    print("Prediction completed!")
    print("Change map:", output)
    print("Overlay:", overlay_path)


if __name__ == "__main__":
    main()
