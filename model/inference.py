#!/usr/bin/env python3
import os, cv2, torch, numpy as np, argparse
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import f1_score
from albumentations import Compose, Normalize, Resize
from albumentations.pytorch import ToTensorV2

# --------------  导入你的模型构建函数  --------------
from UnetModel import build_unet          # 按你实际文件改
from load import mean, std   # 复用训练时的归一化参数

# --------------  TTA 工具  --------------
def hflip(x): return x.flip(dims=[3])
def vflip(x): return x.flip(dims=[2])

@torch.no_grad()
def tta_forward(model, img, device):
    """img: tensor [1,3,H,W] 已归一化  return: [1,1,H,W] 概率图"""
    model.eval()
    probs = []
    for f, g in [(lambda x: x, lambda x: x),
                 (hflip, hflip),
                 (vflip, vflip)]:
        l = model(f(img.to(device)))
        probs.append(g(torch.sigmoid(l)))
    return torch.mean(torch.stack(probs), dim=0)

# --------------  滑窗重叠拼接  --------------
@torch.no_grad()
def predict_slide(model, img_path, tile=256, overlap=64, device='cuda', tta=True):
    raw = cv2.imread(str(img_path))[:,:,::-1]
    h, w = raw.shape[:2]
    pred = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)

    transform = Compose([Normalize(mean=mean, std=std),
                         Resize(tile, tile),
                         ToTensorV2()])
    with torch.no_grad():
        for y in tqdm(range(0, h, tile-overlap), desc='slide', leave=False):
            for x in range(0, w, tile-overlap):
                y1, x1 = min(y+tile, h), min(x+tile, w)
                y0, x0 = y1-tile, x1-tile
                patch = raw[y0:y1, x0:x1]
                tensor = transform(image=patch)['image'].unsqueeze(0)  # 1,3,tile,tile
                if tta:
                    prob = tta_forward(model, tensor, device).squeeze(0).squeeze(0).cpu().numpy()
                else:
                    prob = torch.sigmoid(model(tensor.to(device))).squeeze(0).squeeze(0).cpu().numpy()
                pred[y0:y1, x0:x1] += prob
                count[y0:y1, x0:x1] += 1
    pred /= count
    return (pred > 0.5).astype(np.uint8), pred   # mask, prob

# --------------  主函数  --------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input',  type=str, required=True, help='img file or folder')
    parser.add_argument('-o', '--output', type=str, required=True, help='save folder')
    parser.add_argument('-w', '--weight',type=str, required=True, help='final.pth')
    parser.add_argument('--tile',   type=int, default=256, help='tile size')
    parser.add_argument('--overlap',type=int, default=64,  help='overlap pixels')
    parser.add_argument('--tta',    action='store_true', help='use flip TTA')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--gt',     type=str, help='optional GT folder for Dice')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    device = torch.device(args.device)

    # 加载模型（与训练时一致）
    ckpt = torch.load(args.weight, map_location=device)
    model = build_unet(pretrained=False).to(device)
    model.load_state_dict(ckpt)
    model.eval()

    # 文件列表
    in_path = Path(args.input)
    if in_path.is_file():
        imgs = [in_path]
        print(f'>>> 单张模式：{in_path}')
    else:
        imgs = list(in_path.rglob('*.jpg'))
        print(f'>>> 文件夹模式：共 {len(imgs)} 张')

    if len(imgs) == 0:
        raise FileNotFoundError('没有可处理的图片，请检查路径或后缀')
    
    dices = []
    for img_p in tqdm(imgs, desc='inference'):
        mask, prob = predict_slide(model, img_p, args.tile, args.overlap, device, args.tta)
        out_mask = Path(args.output) / (img_p.stem + '_mask.png')
        cv2.imwrite(str(out_mask), mask * 255)

        # 可选概率图
        # prob_out = Path(args.output) / (img_p.stem + '_prob.png')
        # cv2.imwrite(str(prob_out), (prob * 255).astype(np.uint8))

        # 如果有 GT，计算整图 Dice
        if args.gt:
            gt_path = Path(args.gt) / (img_p.stem + '.png')
            if gt_path.exists():
                gt = cv2.imread(str(gt_path), 0) > 0
                dc = f1_score(mask.ravel(), gt.ravel(), average='micro')
                dices.append(dc)

    if dices:
        print(f'Average Dice on {len(dices)} images: {np.mean(dices):.4f}')

    print(f'✅ 结果已保存至 {args.output}')

if __name__ == '__main__':
    main()