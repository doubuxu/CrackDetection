# train_loop.py
from loss import DiceFocalLoss
from tqdm import tqdm
import torch

def hflip(x):
    return torch.flip(x, dims=[3])

def vflip(x):
    return torch.flip(x, dims=[2])


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    running_loss = 0.
    running_dice = 0.
    for img, mask in tqdm(loader, leave=False):
        img, mask = img.to(device), mask.to(device)
        optimizer.zero_grad()
        logits = model(img)
        loss = loss_fn(logits, mask)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        running_dice += dice_score(logits, mask).item()
    return running_loss/len(loader), running_dice/len(loader)

@torch.no_grad()
def validate(model, loader, loss_fn, device):
    model.eval()
    running_loss = 0.
    running_dice = 0.
    for img, mask in loader:
        img, mask = img.to(device), mask.to(device)
        logits = model(img)
        loss = loss_fn(logits, mask)
        running_loss += loss.item()
        running_dice += dice_score(logits, mask).item()
    return running_loss/len(loader), running_dice/len(loader)

def dice_score(logits, targets, eps=1e-7):
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(2,3))
    union = probs.sum(dim=(2,3)) + targets.sum(dim=(2,3))
    dice  = (2.*inter + eps) / (union + eps)
    return dice.mean()

@torch.no_grad()
def inference_tta(model, img, device, threshold=0.3):
    """
    img: [B, 3, H, W]
    return:
        probs: [B, 1, H, W] averaged
        preds: binary mask
    """
    model.eval()
    img = img.to(device)

    probs_list = []

    # 原图
    logits = model(img)
    probs_list.append(torch.sigmoid(logits))

    # Horizontal flip
    logits = model(hflip(img))
    probs_list.append(hflip(torch.sigmoid(logits)))

    # Vertical flip
    logits = model(vflip(img))
    probs_list.append(vflip(torch.sigmoid(logits)))

    probs = torch.mean(torch.stack(probs_list, dim=0), dim=0)
    preds = (probs > threshold).float()

    return probs, preds
