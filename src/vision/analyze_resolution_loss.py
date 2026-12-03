
from pathlib import Path
import csv
import cv2
import numpy as np
from PIL import Image

DATA_ROOT = Path("data/LEVIR-CD/raw/val")
OUTPUT_DIR = Path("evaluation/resolution_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES = [9, 33, 39, 48, 64]

results = []

for image_number in SAMPLES:

    files = sorted(
        p for p in (DATA_ROOT / "A").iterdir()
        if p.is_file()
    )

    filename = files[image_number - 1].name

    image_a = Image.open(
        DATA_ROOT / "A" / filename
    ).convert("RGB")

    image_b = Image.open(
        DATA_ROOT / "B" / filename
    ).convert("RGB")

    mask = Image.open(
        DATA_ROOT / "label" / filename
    ).convert("L")

    # Original resolution
    original_mask = np.array(mask) > 0

    # Same resizing used by our baseline
    resized_mask = mask.resize(
        (256, 256),
        Image.Resampling.NEAREST
    )

    resized_mask = np.array(resized_mask) > 0

    original_changed = int(original_mask.sum())
    resized_changed = int(resized_mask.sum())

    original_ratio = original_changed / original_mask.size * 100
    resized_ratio = resized_changed / resized_mask.size * 100

    # Compare changed-pixel proportions
    difference = resized_ratio - original_ratio

    results.append({
        "image": image_number,
        "original_changed_pixels": original_changed,
        "resized_changed_pixels": resized_changed,
        "original_changed_percent": original_ratio,
        "resized_changed_percent": resized_ratio,
        "percentage_point_difference": difference
    })

    # Create visual comparison
    a_256 = image_a.resize(
        (256, 256), Image.Resampling.BILINEAR
    )

    b_256 = image_b.resize(
        (256, 256), Image.Resampling.BILINEAR
    )

    fig_images = [
        ("Image A - Original", image_a),
        ("Image B - Original", image_b),
        ("Ground Truth - Original", mask),
        ("Image A - 256", a_256),
        ("Image B - 256", b_256),
        ("Ground Truth - 256", resized_mask.astype(np.uint8) * 255)
    ]

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))

    for ax, (title, img) in zip(axes.flat, fig_images):
        ax.imshow(img, cmap="gray" if "Ground Truth" in title else None)
        ax.set_title(title)
        ax.axis("off")

    plt.suptitle(f"Resolution Analysis - Validation {image_number}")
    plt.tight_layout()

    output = OUTPUT_DIR / f"resolution_{image_number}.png"
    plt.savefig(output, dpi=120)
    plt.close(fig)

    print(f"\nImage {image_number}")
    print(f"Original changed pixels: {original_changed}")
    print(f"Resized changed pixels: {resized_changed}")
    print(f"Original changed ratio: {original_ratio:.4f}%")
    print(f"Resized changed ratio: {resized_ratio:.4f}%")
    print(f"Difference: {difference:+.4f} percentage points")


# Save CSV report
csv_path = OUTPUT_DIR / "resolution_results.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\nResolution analysis completed!")
print("Results:", csv_path)
