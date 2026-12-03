
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet34, ResNet34_Weights


class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class SiameseResNet34UNet(nn.Module):

    def __init__(
        self,
        pretrained=True,
        trainable_layers=("layer3", "layer4")
    ):
        super().__init__()

        weights = (
            ResNet34_Weights.DEFAULT if pretrained else None
        )

        backbone = resnet34(weights=weights)

        # Shared ResNet34 encoder
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        # Configure encoder trainability
        self.encoder_names = (
            "conv1", "bn1",
            "layer1", "layer2",
            "layer3", "layer4"
        )

        valid_layers = set(self.encoder_names)

        if not set(trainable_layers).issubset(valid_layers):
            raise ValueError("Invalid trainable encoder layer")

        self.trainable_layers = tuple(trainable_layers)

        for name in self.encoder_names:
            module = getattr(self, name)

            trainable = name in self.trainable_layers

            for parameter in module.parameters():
                parameter.requires_grad = trainable

        # U-Net decoder
        self.dec4 = ConvBlock(512, 256)
        self.dec3 = ConvBlock(512, 128)
        self.dec2 = ConvBlock(256, 64)
        self.dec1 = ConvBlock(128, 64)
        self.dec0 = ConvBlock(128, 32)

        self.output = nn.Conv2d(32, 1, kernel_size=1)

    def train(self, mode=True):
        super().train(mode)

        # Keep frozen encoder BatchNorm layers in evaluation mode
        for name in self.encoder_names:
            if name not in self.trainable_layers:
                getattr(self, name).eval()

        return self

    def encode(self, x):

        x0 = self.relu(self.bn1(self.conv1(x)))

        x1 = self.layer1(self.maxpool(x0))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        return x0, x1, x2, x3, x4

    def forward(self, image_a, image_b):

        # Extract features with gradient tracking only
        # through the trainable encoder layers.

        if not self.trainable_layers:
            with torch.no_grad():
                features_a = self.encode(image_a)
                features_b = self.encode(image_b)

        elif self.trainable_layers == self.encoder_names:
            features_a = self.encode(image_a)
            features_b = self.encode(image_b)

        else:
            # Run the frozen early encoder without gradients
            with torch.no_grad():

                def encode_early(x):
                    x0 = self.relu(self.bn1(self.conv1(x)))
                    x1 = self.layer1(self.maxpool(x0))
                    x2 = self.layer2(x1)
                    return x0, x1, x2

                a0, a1, a2 = encode_early(image_a)
                b0, b1, b2 = encode_early(image_b)

            # Trainable deeper encoder
            a3 = self.layer3(a2)
            a4 = self.layer4(a3)

            b3 = self.layer3(b2)
            b4 = self.layer4(b3)

            features_a = (a0, a1, a2, a3, a4)
            features_b = (b0, b1, b2, b3, b4)

        # Absolute feature differences
        differences = [
            torch.abs(a - b)
            for a, b in zip(features_a, features_b)
        ]

        d0, d1, d2, d3, d4 = differences

        # Decoder
        x = self.dec4(d4)

        x = F.interpolate(
            x, size=d3.shape[2:],
            mode="bilinear", align_corners=False
        )
        x = self.dec3(torch.cat([x, d3], dim=1))

        x = F.interpolate(
            x, size=d2.shape[2:],
            mode="bilinear", align_corners=False
        )
        x = self.dec2(torch.cat([x, d2], dim=1))

        x = F.interpolate(
            x, size=d1.shape[2:],
            mode="bilinear", align_corners=False
        )
        x = self.dec1(torch.cat([x, d1], dim=1))

        x = F.interpolate(
            x, size=d0.shape[2:],
            mode="bilinear", align_corners=False
        )
        x = self.dec0(torch.cat([x, d0], dim=1))

        x = F.interpolate(
            x, size=image_a.shape[2:],
            mode="bilinear", align_corners=False
        )

        return self.output(x)
