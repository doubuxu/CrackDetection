# loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceBCELoss(nn.Module):
    def __init__(self, dice_weight=1.0, bce_weight=1.0):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight  = bce_weight

    def forward(self, preds, targets):
        # flatten
        preds  = preds.view(-1)
        targets = targets.view(-1)

        bce = F.binary_cross_entropy_with_logits(preds, targets)

        preds = torch.sigmoid(preds)
        inter = (preds * targets).sum()
        dice = 1 - (2.*inter + 1) / (preds.sum() + targets.sum() + 1)
        return self.bce_weight*bce + self.dice_weight*dice