
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

LABEL_DIR = ROOT / "data/LEVIR-CD/raw/val/label"
PRED_DIR = ROOT / "evaluation/model_error_analysis"

SAMPLES = ["val_39.png", "val_51.png"]


def evaluate(name):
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

    tp = np.logical_and(gt, pred).sum()
    fp = np.logical_and(~gt, pred).sum()
    fn = np.logical_and(gt, ~pred).sum()
    tn = np.logical_and(~gt, ~pred).sum()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    print(f"\n========== {name} ==========")
    print(f"True Positives:  {tp}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Negatives:  {tn}")
    print(f"Precision:       {precision:.4f}")
    print(f"Recall:          {recall:.4f}")
    print(f"F1-score:        {f1:.4f}")
    print(f"IoU:             {iou:.4f}")
    print(f"Accuracy:        {accuracy:.4f}")


for sample in SAMPLES:
    evaluate(sample)
