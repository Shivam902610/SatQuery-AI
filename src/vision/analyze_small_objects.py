
import cv2
import csv
import numpy as np
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[2]

LABEL_DIR = ROOT / "data" / "LEVIR-CD" / "raw" / "val" / "label"
OUTPUT_DIR = ROOT / "evaluation" / "small_object_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESIZED_SIZE = 256
SMALL_OBJECT_THRESHOLD = 100


def get_components(mask):
    """Find connected changed regions and return their pixel areas."""

    binary = (mask > 127).astype(np.uint8)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )

    areas = []

    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]
        areas.append(int(area))

    return areas


def analyze_mask(path):
    """Compare connected components before and after resizing."""

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        print(f"Could not read: {path.name}")
        return None

    resized = cv2.resize(
        mask,
        (RESIZED_SIZE, RESIZED_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    original_components = get_components(mask)
    resized_components = get_components(resized)

    # Each resized pixel represents 16 original pixels.
    resized_equivalent = [area * 16 for area in resized_components]

    original_small = sum(
        area < SMALL_OBJECT_THRESHOLD
        for area in original_components
    )

    resized_small = sum(
        area < SMALL_OBJECT_THRESHOLD
        for area in resized_equivalent
    )

    return {
        "image": path.name,
        "original_objects": len(original_components),
        "resized_objects": len(resized_components),
        "original_small_objects": original_small,
        "resized_small_objects": resized_small,
        "original_changed_pixels": int(np.sum(mask > 127)),
        "resized_changed_pixels_equivalent": int(
            np.sum(resized > 127) * 16
        )
    }


def main():

    if not LABEL_DIR.exists():
        print(f"ERROR: Label directory not found: {LABEL_DIR}")
        return

    files = sorted(LABEL_DIR.glob("*.png"))

    if not files:
        print("ERROR: No PNG masks found.")
        return

    results = []

    print(f"Found {len(files)} validation masks.")
    print("\nStarting small-object analysis...\n")

    for path in files:
        result = analyze_mask(path)

        if result is not None:
            results.append(result)

    if not results:
        print("No results generated.")
        return

    # Save results using Python's built-in CSV module.
    output_file = OUTPUT_DIR / "small_object_results.csv"

    with open(output_file, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n========== RESULTS ==========\n")

    for row in results:
        print(
            f"{row['image']}: "
            f"Original objects={row['original_objects']}, "
            f"Resized objects={row['resized_objects']}, "
            f"Original small={row['original_small_objects']}, "
            f"Resized small={row['resized_small_objects']}"
        )

    print("\n========== SUMMARY ==========")

    print(
        "Total original objects:",
        sum(r["original_objects"] for r in results)
    )

    print(
        "Total resized objects:",
        sum(r["resized_objects"] for r in results)
    )

    print(
        "Total original small objects:",
        sum(r["original_small_objects"] for r in results)
    )

    print(
        "Total resized small objects:",
        sum(r["resized_small_objects"] for r in results)
    )

    print("\nAnalysis completed!")
    print(f"CSV saved at: {output_file}")


if __name__ == "__main__":
    main()
