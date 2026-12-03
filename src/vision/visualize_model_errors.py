
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

LABEL_DIR = ROOT / "data/LEVIR-CD/raw/val/label"
PRED_DIR = ROOT / "evaluation/model_error_analysis"
OUTPUT_DIR = ROOT / "evaluation/model_error_analysis/visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES = ["val_39.png", "val_51.png"]


def visualize_errors(name):

    gt_path = LABEL_DIR / name
    pred_path = PRED_DIR / name.replace(
        ".png", "_prediction.png"
    )

    gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    pred = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)

    if gt is None or pred is None:
        print(f"Could not load files for {name}")
        return

    gt = gt > 127
    pred = pred > 127

    # Calculate prediction errors
    false_positive = np.logical_and(pred, ~gt)
    false_negative = np.logical_and(gt, ~pred)

    # Convert masks to displayable images
    ground_truth = (gt * 255).astype(np.uint8)
    prediction = (pred * 255).astype(np.uint8)

    # Error visualization
    errors = np.zeros((gt.shape[0], gt.shape[1], 3), dtype=np.uint8)

    # Green = correctly detected changed pixels
    errors[np.logical_and(gt, pred)] = [0, 255, 0]

    # Red = false positives
    errors[false_positive] = [0, 0, 255]

    # Blue = false negatives
    errors[false_negative] = [255, 0, 0]

    # Convert grayscale images to BGR
    ground_truth = cv2.cvtColor(
        ground_truth, cv2.COLOR_GRAY2BGR
    )

    prediction = cv2.cvtColor(
        prediction, cv2.COLOR_GRAY2BGR
    )

    # Add labels
    panels = [
        ground_truth,
        prediction,
        errors,
        cv2.cvtColor(
            (false_positive * 255).astype(np.uint8),
            cv2.COLOR_GRAY2BGR
        )
    ]

    labels = [
        "Ground Truth",
        "Prediction",
        "Combined Errors",
        "False Positives"
    ]

    # Resize for display
    resized_panels = []

    for panel, label in zip(panels, labels):
        panel = cv2.resize(panel, (512, 512))

        cv2.putText(
            panel,
            label,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        resized_panels.append(panel)

    top = np.hstack(resized_panels[:2])
    bottom = np.hstack(resized_panels[2:])

    combined = np.vstack([top, bottom])

    output_path = OUTPUT_DIR / name.replace(
        ".png", "_errors.png"
    )

    cv2.imwrite(str(output_path), combined)

    print(f"\n{name}")
    print("False positives:", int(false_positive.sum()))
    print("False negatives:", int(false_negative.sum()))
    print("Visualization saved:", output_path)


for sample in SAMPLES:
    visualize_errors(sample)

print("\nError visualization completed!")
