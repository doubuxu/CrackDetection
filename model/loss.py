# loss.py
import segmentation_models_pytorch as smp

class DiceFocalLoss:
    def __init__(self, dice_weight=1.0, focal_weight=1.0):
        self.dice = smp.losses.DiceLoss(mode='binary')
        self.focal = smp.losses.FocalLoss(mode='binary')
        self.dw = dice_weight
        self.fw = focal_weight

    def __call__(self, logits, targets):
        loss_dice = self.dice(logits, targets)
        loss_focal = self.focal(logits, targets)
        return self.dw * loss_dice + self.fw * loss_focal
