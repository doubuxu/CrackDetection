import segmentation_models_pytorch as smp

def build_unet(pretrained=True):
    model = smp.Unet(
        encoder_name='resnet34',
        encoder_weights='imagenet' if pretrained else None,
        in_channels=3,
        classes=1,
        activation=None)          # 输出 logits
    return model