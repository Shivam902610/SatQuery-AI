
import torch
import torch.nn as nn


class BCEDiceLoss(nn.Module):

    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, predictions, targets):

        bce_loss = self.bce(predictions, targets)

        probabilities = torch.sigmoid(predictions)

        smooth = 1e-6

        probabilities = probabilities.reshape(-1)
        targets = targets.reshape(-1)

        intersection = (probabilities * targets).sum()

        dice_score = (
            (2.0 * intersection + smooth) /
            (probabilities.sum() + targets.sum() + smooth)
        )

        dice_loss = 1.0 - dice_score

        total_loss = (
            self.bce_weight * bce_loss +
            self.dice_weight * dice_loss
        )

        return total_loss
