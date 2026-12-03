
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from predict_change_patch import load_image, predict, DEVICE, MODEL_PATH
from siamese_unet import SiameseUNet
import torch

name = "test_1.png"
root = Path("data/LEVIR-CD/raw/test")

image_a = load_image(root / "A" / name)
image_b = load_image(root / "B" / name)

ground_truth = np.array(
    Image.open(root / "label" / name).convert("L")
) > 0

model = SiameseUNet().to(DEVICE)
model.load_state_dict(torch.load(
    MODEL_PATH, map_location=DEVICE, weights_only=True
))

prediction = predict(image_a, image_b, model) > 0

tp = prediction & ground_truth
fp = prediction & ~ground_truth
fn = ~prediction & ground_truth

comparison = np.zeros((*ground_truth.shape, 3), dtype=np.uint8)
comparison[tp] = [0, 255, 0]
comparison[fp] = [255, 0, 0]
comparison[fn] = [0, 0, 255]

plt.figure(figsize=(14, 5))

plt.subplot(1, 4, 1)
plt.imshow(image_a)
plt.title("Earlier Image")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(image_b)
plt.title("Later Image")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(ground_truth, cmap="gray")
plt.title("Ground Truth")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(comparison)
plt.title("Patch Model Errors")
plt.axis("off")

plt.tight_layout()
Path("evaluation").mkdir(exist_ok=True)
plt.savefig("evaluation/patch_model_comparison.png", dpi=150)
plt.show()

print("TP:", tp.sum())
print("FP:", fp.sum())
print("FN:", fn.sum())
print("Saved: evaluation/patch_model_comparison.png")
