
import torch
from torch.utils.data import DataLoader

from levir_dataset import LEVIRDataset
from siamese_unet import SiameseUNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = LEVIRDataset("data/LEVIR-CD/raw", split="val")
loader = DataLoader(dataset, batch_size=2, shuffle=False)

models = {
    "Baseline": "models/siamese_unet_best.pth",
    "Augmented": "models/siamese_unet_augmented_best.pth"
}

for name, path in models.items():
    model = SiameseUNet().to(DEVICE)
    model.load_state_dict(
        torch.load(path, map_location=DEVICE, weights_only=True)
    )
    model.eval()

    predicted_changed = 0
    actual_changed = 0
    total_pixels = 0

    with torch.no_grad():
        for a, b, mask in loader:
            a, b = a.to(DEVICE), b.to(DEVICE)
            mask = mask.to(DEVICE)

            prediction = torch.sigmoid(model(a, b)) >= 0.30

            predicted_changed += prediction.sum().item()
            actual_changed += (mask >= 0.5).sum().item()
            total_pixels += mask.numel()

    print(f"\n{name}")
    print(f"Predicted changed pixels: {predicted_changed / total_pixels:.4%}")
    print(f"Actual changed pixels:    {actual_changed / total_pixels:.4%}")
