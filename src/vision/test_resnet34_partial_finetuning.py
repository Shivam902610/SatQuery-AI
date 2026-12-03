
import torch
import torch.nn as nn

from siamese_resnet34_unet import SiameseResNet34UNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SiameseResNet34UNet(
    pretrained=True,
    trainable_layers=("layer3", "layer4")
).to(DEVICE)

model.train()

# Check the model's actual encoder attribute names
print("Model attributes:")
print([name for name, _ in model.named_children()])

print("\nTrainable parameter groups:")

for name, param in model.named_parameters():
    if any(layer in name for layer in ("layer1", "layer2", "layer3", "layer4")):
        if param.requires_grad:
            print(f"Trainable: {name}")

# Create dummy input
image_a = torch.randn(2, 3, 256, 256, device=DEVICE)
image_b = torch.randn(2, 3, 256, 256, device=DEVICE)
mask = torch.randint(
    0, 2, (2, 1, 256, 256), device=DEVICE
).float()

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-4
)

optimizer.zero_grad()

output = model(image_a, image_b)
loss = criterion(output, mask)
loss.backward()

print(f"\nLoss: {loss.item():.4f}")

# Check gradients using parameter names
gradient_status = {}

for layer_name in ("layer1", "layer2", "layer3", "layer4"):
    params = [
        p for name, p in model.named_parameters()
        if layer_name in name
    ]

    gradient_status[layer_name] = any(
        p.grad is not None for p in params
    )

    print(
        f"{layer_name} gradients: "
        f"{gradient_status[layer_name]}"
    )

decoder_has_gradient = any(
    p.grad is not None
    for name, p in model.named_parameters()
    if any(x in name for x in ("dec", "output"))
)

print(f"Decoder gradients: {decoder_has_gradient}")

assert not gradient_status["layer1"]
assert not gradient_status["layer2"]
assert gradient_status["layer3"]
assert gradient_status["layer4"]
assert decoder_has_gradient

optimizer.step()

print("\nPartial fine-tuning test passed!")
