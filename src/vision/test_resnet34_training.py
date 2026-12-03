
import torch
import torch.nn as nn

from siamese_resnet34_unet import SiameseResNet34UNet

DEVICE = torch.device("cuda")

model = SiameseResNet34UNet(pretrained=True).to(DEVICE)

encoder_modules = [
    model.conv1,
    model.bn1,
    model.layer1,
    model.layer2,
    model.layer3,
    model.layer4
]

for module in encoder_modules:
    for parameter in module.parameters():
        parameter.requires_grad = False

model.train()

for module in encoder_modules:
    module.eval()

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.001
)

criterion = nn.BCEWithLogitsLoss()

image_a = torch.randn(2, 3, 256, 256, device=DEVICE)
image_b = torch.randn(2, 3, 256, 256, device=DEVICE)
masks = torch.randint(
    0, 2, (2, 1, 256, 256), device=DEVICE
).float()

torch.cuda.reset_peak_memory_stats()

optimizer.zero_grad(set_to_none=True)

output = model(image_a, image_b)
loss = criterion(output, masks)

loss.backward()
optimizer.step()

print("Output shape:", output.shape)
print("Loss:", loss.item())
print(
    "Peak GPU memory:",
    round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    "GB"
)

print("Training memory test passed!")
