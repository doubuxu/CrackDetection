# train_loop.py
from loss import DiceBCELoss
from tqdm import tqdm
import torch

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