
import torch

from siamese_resnet34_unet import SiameseResNet34UNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SiameseResNet34UNet(pretrained=True).to(DEVICE)

image_a = torch.randn(1, 3, 256, 256).to(DEVICE)
image_b = torch.randn(1, 3, 256, 256).to(DEVICE)

model.eval()

with torch.no_grad():
    output = model(image_a, image_b)

print("Device:", DEVICE)
print("Input shape:", image_a.shape)
print("Output shape:", output.shape)
print("GPU memory:", round(torch.cuda.max_memory_allocated() / 1024**3, 2), "GB" if DEVICE.type == "cuda" else "N/A")

assert output.shape == (1, 1, 256, 256)

print("Architecture test passed!")
