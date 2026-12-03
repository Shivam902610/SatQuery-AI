
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

LABEL_DIR = ROOT / "data/LEVIR-CD/raw/val/label"
OUTPUT_DIR = ROOT / "evaluation/resolution_visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_NAMES = ["val_39.png", "val_51.png"]


def visualize(name):
    path = LABEL_DIR / name

    original = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if original is None:
        print(f"Could not load {name}")
        return

    # Convert original mask to binary.
    original_binary = (original > 127).astype(np.uint8)

    # Resize to 256x256.
    resized = cv2.resize(
        original,
        (256, 256),
        interpolation=cv2.INTER_NEAREST
    )

    resized_binary = (resized > 127).astype(np.uint8)

    # Upscale back to 1024x1024 for comparison.
    restored = cv2.resize(
        resized_binary,
        (1024, 1024),
        interpolation=cv2.INTER_NEAREST
    )

    # Find pixels lost and gained during resizing.
    lost = (original_binary == 1) & (restored == 0)
    gained = (original_binary == 0) & (restored == 1)

    # Create visualizations.
    original_rgb = cv2.cvtColor(
        original_binary * 255, cv2.COLOR_GRAY2BGR
    )

    restored_rgb = cv2.cvtColor(
        restored * 255, cv2.COLOR_GRAY2BGR
    )

    difference = np.zeros((1024, 1024, 3), dtype=np.uint8)
    difference[lost] = [0, 0, 255]       # Red: lost pixels
    difference[gained] = [255, 0, 0]     # Blue: gained pixels

    overlay = original_rgb.copy()
    overlay[lost] = [0, 0, 255]
    overlay[gained] = [255, 0, 0]

    # Resize panels for convenient viewing.
    def prepare(image):
        return cv2.resize(image, (512, 512))

    top = np.hstack([
        prepare(original_rgb),
        prepare(restored_rgb)
    ])

    bottom = np.hstack([
        prepare(difference),
        prepare(overlay)
    ])

    combined = np.vstack([top, bottom])

    output_path = OUTPUT_DIR / name.replace(".png", "_comparison.png")

    cv2.imwrite(str(output_path), combined)

    total = np.sum(original_binary)
    lost_count = np.sum(lost)
    gained_count = np.sum(gained)

    print(f"\n{name}")
    print(f"Original changed pixels: {total}")
    print(f"Lost pixels: {lost_count}")
    print(f"Gained pixels: {gained_count}")
    print(f"Loss percentage: {lost_count / max(total, 1) * 100:.2f}%")
    print(f"Saved: {output_path}")


for name in IMAGE_NAMES:
    visualize(name)

print("\nVisualization completed!")
