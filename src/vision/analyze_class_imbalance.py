
from pathlib import Path
import cv2
import numpy as np

DATA_DIR = Path("data/LEVIR-CD/raw")

for split in ["train", "val", "test"]:
    label_dir = DATA_DIR / split / "label"

    total_pixels = 0
    changed_pixels = 0
    image_count = 0

    for path in label_dir.iterdir():
        if not path.is_file():
            continue

        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if mask is None:
            print(f"Could not read: {path}")
            continue

        changed = mask > 0

        total_pixels += mask.size
        changed_pixels += np.count_nonzero(changed)
        image_count += 1

    unchanged_pixels = total_pixels - changed_pixels

    changed_ratio = 100 * changed_pixels / total_pixels
    unchanged_ratio = 100 * unchanged_pixels / total_pixels

    print(f"\n--- {split.upper()} ---")
    print(f"Images: {image_count}")
    print(f"Changed pixels: {changed_ratio:.3f}%")
    print(f"Unchanged pixels: {unchanged_ratio:.3f}%")
    print(f"Changed-to-unchanged ratio: "
          f"1:{unchanged_pixels / max(changed_pixels, 1):.2f}")
