
import numpy as np
from pathlib import Path
from PIL import Image

DATA_ROOT = Path("data/LEVIR-CD/raw")
PATCH_SIZE = 512

for split in ["train", "val"]:
    label_dir = DATA_ROOT / split / "label"

    total = 0
    changed = 0
    empty = 0

    for path in sorted(label_dir.glob("*.png")):
        mask = np.array(Image.open(path).convert("L"))

        for top in range(0, mask.shape[0], PATCH_SIZE):
            for left in range(0, mask.shape[1], PATCH_SIZE):
                patch = mask[
                    top:top + PATCH_SIZE,
                    left:left + PATCH_SIZE
                ]

                total += 1

                if np.any(patch > 0):
                    changed += 1
                else:
                    empty += 1

    print(f"\n{split.upper()}")
    print("Total patches:", total)
    print("Patches with changes:", changed)
    print("Empty patches:", empty)
