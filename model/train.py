# train.py（完整）
import os, argparse
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from UnetModel import build_unet
from load import Crack500Whole   # 你写的整图Dataset
from train_loop import train_one_epoch, validate
from loss import DiceBCELoss
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--bs', type=int, default=8)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--size', type=int, default=512, help='crop size')
    parser.add_argument('--save_dir', type=str, default='runs/unet_baseline')
    return parser.parse_args()

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.save_dir, exist_ok=True)
    writer = SummaryWriter(args.save_dir)

    # 数据
    train_ds = Crack500Whole(args.data_root, 'train', crop_size=args.size)
    val_ds   = Crack500Whole(args.data_root, 'val',   crop_size=args.size)
    train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.bs, shuffle=False, num_workers=4, pin_memory=True)

    # 模型 & 优化
    model = build_unet(pretrained=True).to(device)
    loss_fn = DiceBCELoss(dice_weight=1.0, bce_weight=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best = 0.0
    for epoch in range(1, args.epochs+1):
        print(f'--- Epoch {epoch}/{args.epochs} ---')
        train_loss, train_dice = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss,   val_dice   = validate(model, val_loader, loss_fn, device)
        scheduler.step()

        # 记录
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Dice/train', train_dice, epoch)
        writer.add_scalar('Loss/val',   val_loss,   epoch)
        writer.add_scalar('Dice/val',   val_dice,   epoch)
        print(f'train Loss {train_loss:.4f} Dice {train_dice:.4f}  '
              f'val Loss {val_loss:.4f} Dice {val_dice:.4f}')

        # 保存最佳
        if val_dice > best:
            best = val_dice
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'best.pth'))
            print('*** best model saved ***')
    writer.close()

if __name__ == '__main__':
    args = get_args()
    main(args)