
import cv2
import csv
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

LABEL_DIR = ROOT / "data/LEVIR-CD/raw/val/label"
PRED_DIR = ROOT / "evaluation/model_error_analysis"
OUTPUT_DIR = ROOT / "evaluation/model_error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SIZE_GROUPS = {
    "Small (<100)": (0, 100),
    "Medium (100-1000)": (100, 1000),
    "Large (>1000)": (1000, float("inf"))
}


def analyze_sample(name):
    gt_path = LABEL_DIR / name
    pred_path = PRED_DIR / name.replace(
        ".png", "_prediction.png"
    )

    gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    pred = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)

    if gt is None or pred is None:
        return None

    gt = (gt > 127).astype(np.uint8)
    pred = (pred > 127).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        gt, connectivity=8
    )

    results = []

    for group_name, (lower, upper) in SIZE_GROUPS.items():
        objects = 0
        missed_objects = 0
        total_gt_pixels = 0
        total_fn_pixels = 0

        for i in range(1, count):
            area = int(stats[i, cv2.CC_STAT_AREA])

            if not (lower <= area < upper):
                continue

            component = labels == i
            missed = int(np.logical_and(component, pred == 0).sum())

            objects += 1
            total_gt_pixels += area
            total_fn_pixels += missed

            if missed / area >= 0.5:
                missed_objects += 1

        results.append({
            "image": name,
            "size_group": group_name,
            "objects": objects,
            "mostly_missed_objects": missed_objects,
            "ground_truth_pixels": total_gt_pixels,
            "false_negative_pixels": total_fn_pixels,
            "missed_pixel_percentage": round(
                total_fn_pixels / total_gt_pixels * 100, 2
            ) if total_gt_pixels else 0
        })

    return results


def main():
    all_results = []
    skipped = []

    for gt_path in sorted(LABEL_DIR.glob("*.png")):
        name = gt_path.name

        results = analyze_sample(name)

        if results is None:
            skipped.append(name)
            continue

        all_results.extend(results)

    output_file = OUTPUT_DIR / "false_negative_size_results_all.csv"

    if not all_results:
        print("No results generated.")
        return

    with open(output_file, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(all_results)

    print("\n========== ALL VALIDATION RESULTS ==========")

    for group_name in SIZE_GROUPS:
        group = [
            r for r in all_results
            if r["size_group"] == group_name
        ]

        total_objects = sum(r["objects"] for r in group)
        missed_objects = sum(r["mostly_missed_objects"] for r in group)
        gt_pixels = sum(r["ground_truth_pixels"] for r in group)
        fn_pixels = sum(r["false_negative_pixels"] for r in group)

        missed_percentage = (
            fn_pixels / gt_pixels * 100 if gt_pixels else 0
        )

        print(f"\n{group_name}")
        print("Total objects:", total_objects)
        print("Mostly missed objects:", missed_objects)
        print("Ground truth pixels:", gt_pixels)
        print("False negative pixels:", fn_pixels)
        print(f"Missed pixel percentage: {missed_percentage:.2f}%")

    print("\nImages processed:", len(all_results) // 3)
    print("Images skipped:", len(skipped))

    if skipped:
        print("Missing predictions:", skipped)

    print("\nResults saved to:", output_file)


if __name__ == "__main__":
    main()
