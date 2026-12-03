
from pathlib import Path
import cv2
import numpy as np
import csv

DATA_ROOT = Path("data/LEVIR-CD/raw/val")
OUTPUT_DIR = Path("evaluation/alignment_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES = [9, 33, 39, 48, 64]

orb = cv2.ORB_create(nfeatures=3000)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

results = []

for image_number in SAMPLES:

    files = sorted(
        (DATA_ROOT / "A").glob("*")
    )

    if image_number > len(files):
        continue

    image_path_a = files[image_number - 1]
    image_path_b = DATA_ROOT / "B" / image_path_a.name

    image_a = cv2.imread(str(image_path_a))
    image_b = cv2.imread(str(image_path_b))

    if image_a is None or image_b is None:
        print("Could not load:", image_number)
        continue

    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)

    kp_a, des_a = orb.detectAndCompute(gray_a, None)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)

    if des_a is None or des_b is None:
        print("Insufficient features:", image_number)
        continue

    matches = matcher.knnMatch(des_b, des_a, k=2)

    good = [
        m for pair in matches
        if len(pair) == 2
        for m, n in [pair]
        if m.distance < 0.75 * n.distance
    ]

    if len(good) < 10:
        print("Insufficient matches:", image_number)
        continue

    src = np.float32(
        [kp_b[m.queryIdx].pt for m in good]
    ).reshape(-1, 1, 2)

    dst = np.float32(
        [kp_a[m.trainIdx].pt for m in good]
    ).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(
        src, dst, cv2.RANSAC, 5.0
    )

    if H is None:
        print("Homography failed:", image_number)
        continue

    inliers = int(mask.sum())
    ratio = inliers / len(good)

    aligned_b = cv2.warpPerspective(
        image_b, H,
        (image_a.shape[1], image_a.shape[0])
    )

    overlay = cv2.addWeighted(
        image_a, 0.5, aligned_b, 0.5, 0
    )

    output_path = OUTPUT_DIR / f"alignment_{image_number}.jpg"
    cv2.imwrite(str(output_path), overlay)

    results.append({
        "image": image_number,
        "good_matches": len(good),
        "inliers": inliers,
        "inlier_ratio": ratio
    })

    print(
        f"Image {image_number}: "
        f"matches={len(good)}, "
        f"inliers={inliers}, "
        f"inlier_ratio={ratio:.3f}"
    )

if results:
    with open(
        OUTPUT_DIR / "alignment_results.csv",
        "w",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

print("\nAlignment analysis completed.")
