#!/usr/bin/env python3
import os, cv2, torch, numpy as np, pandas as pd, argparse
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
from albumentations import Compose, Normalize, Resize
from albumentations.pytorch import ToTensorV2

# --------------  导入你的模型构建函数  --------------
from UnetModel import build_unet          # 按实际修改
from load import mean, std   # 复用训练归一化

# --------------  TTA + 滑窗（同前）  --------------
def hflip(x): return x.flip(dims=[3])
def vflip(x): return x.flip(dims=[2])

def pad_to_divisible(img, div=32):
    """
    pad image so that H, W are divisible by div
    return padded_img, original_h, original_w
    """
    h, w = img.shape[:2]
    pad_h = (div - h % div) % div
    pad_w = (div - w % div) % div

    img_pad = cv2.copyMakeBorder(
        img,
        0, pad_h,
        0, pad_w,
        borderType=cv2.BORDER_REFLECT_101
    )
    return img_pad, h, w


@torch.no_grad()
def tta_forward(model, img, device):
    model.eval()
    probs = []
    for f, g in [(lambda x: x, lambda x: x),
                 (hflip, hflip),
                 (vflip, vflip)]:
        l = model(f(img.to(device)))
        probs.append(g(torch.sigmoid(l)))
    return torch.mean(torch.stack(probs), dim=0)

@torch.no_grad()
def predict_slide(
    model,
    img_path,
    args,
    tile=512,
    overlap=128,
    device="cuda",
    tta=True,
):
    # ---------- read image ----------
    raw = cv2.imread(str(img_path))
    if raw is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    raw = raw[:, :, ::-1]  # BGR -> RGB

    h, w = raw.shape[:2]

    pred  = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)

    stride = tile - overlap

    transform = Compose([
        Normalize(mean=mean, std=std),
        ToTensorV2()
    ])

    for y in range(0, h, stride):
        for x in range(0, w, stride):
            y1 = min(y + tile, h)
            x1 = min(x + tile, w)
            y0 = max(0, y1 - tile)
            x0 = max(0, x1 - tile)

            patch = raw[y0:y1, x0:x1]

            # ---------- pad patch ----------
            patch_pad, ph, pw = pad_to_divisible(patch, 32)

            tensor = transform(image=patch_pad)["image"].unsqueeze(0)

            # ---------- forward ----------
            if tta:
                prob_pad = (
                    tta_forward(model, tensor, device)
                    .squeeze(0)
                    .squeeze(0)
                    .cpu()
                    .numpy()
                )
            else:
                prob_pad = (
                    torch.sigmoid(model(tensor.to(device)))
                    .squeeze(0)
                    .squeeze(0)
                    .cpu()
                    .numpy()
                )

            # ---------- unpad ----------
            prob = prob_pad[:ph, :pw]

            # ---------- accumulate ----------
            pred[y0:y1, x0:x1] += prob
            count[y0:y1, x0:x1] += 1.0

    pred /= np.maximum(count, 1.0)

    mask = (pred > args.threshold).astype(np.uint8)

    return mask, pred


# --------------  指标  --------------
def metrics(mask, gt):
    # 确保类型和形状一致
    mask = mask.astype(np.uint8)
    gt   = gt.astype(np.uint8)
    if mask.shape != gt.shape:
        gt=gt.T
        if mask.shape != gt.shape:
        # 还不一致就 resize
            gt = cv2.resize(gt, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
        #raise ValueError(f"Shape mismatch: mask {mask.shape}, gt {gt.shape}")
    
    mask = mask.ravel()
    gt   = gt.ravel()

    # 明确标签顺序
    tn, fp, fn, tp = confusion_matrix(gt, mask, labels=[0,1]).ravel()
    
    dice = 2*tp / (2*tp + fp + fn + 1e-7)
    iou  = tp / (tp + fp + fn + 1e-7)
    sen  = tp / (tp + fn + 1e-7)
    spec = tn / (tn + fp + 1e-7)
    acc  = (tp + tn) / (tp + tn + fp + fn + 1e-7)
    return {'Dice': dice, 'IoU': iou, 'SEN': sen, 'SPEC': spec, 'ACC': acc}


# --------------  可视化  --------------
def draw_overlay(img, mask, gt):
    h, w = img.shape[:2]
    gt   = cv2.resize(gt.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    overlay = img.copy()
    overlay[mask == 1] = [0, 0, 255]   # 预测红
    overlay[gt == 1]   = [0, 255, 0]   # GT 绿
    return overlay

# --------------  主函数  --------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input',  type=str, required=True, help='test folder (jpg + mask.png/txt)')
    parser.add_argument('-o', '--output', type=str, required=True, help='csv + overlay output folder')
    parser.add_argument('-w', '--weight', type=str, required=True, help='best.pth')
    parser.add_argument('--tile',   type=int, default=512)
    parser.add_argument('--overlap',type=int, default=128)
    parser.add_argument('--tta',    action='store_true')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--threshold', type=float, default=0.5, help='binarization threshold')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    device = torch.device(args.device)

    # 加载模型
    ckpt = torch.load(args.weight, map_location=device)
    model = build_unet(pretrained=False).to(device)
    model.load_state_dict(ckpt)
    model.eval()

    in_path = Path(args.input)
    jpg_list = list(in_path.glob('*.jpg'))
    results = []

    for img_p in tqdm(jpg_list, desc='eval'):
        stem = img_p.stem
        # ========== 方案 A：先找 PNG，没有再找 TXT ==========
        gt_p_png = in_path / f'{stem}.png'      # 优先 PNG
        #gt_p_txt = in_path / f'{stem}_mask.txt'      # 备选 TXT
        if gt_p_png.exists():
            gt = cv2.imread(str(gt_p_png), 0) > 0
            #gt = cv2.imread(str(gt_p_png), 0)
            # 统一转换为 0/1
            #gt = (gt > 0).astype(np.uint8)

            # resize 到 mask 同样的 shape
            #gt = cv2.resize(gt, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
        #elif gt_p_txt.exists():
        #    gt = np.loadtxt(str(gt_p_txt), dtype=np.uint8, delimiter=',').T  # 0/1 文本
        else:
            continue  # 无 GT 跳过

        # 推理
        mask, prob = predict_slide(model, img_p,args, args.tile, args.overlap, device, args.tta)

        # 指标
        print(f'[{img_p.name}] 原图={cv2.imread(str(img_p)).shape[:2]} '
          f'滑窗mask={mask.shape} GT={gt.shape} '
          f'GT_sum={gt.sum()} mask_sum={mask.sum()}')
        res = metrics(mask, gt)
        res['img'] = img_p.name
        results.append(res)

        # 可视化
        overlay = draw_overlay(cv2.imread(str(img_p)), mask, gt)
        cv2.imwrite(str(Path(args.output) / f'{stem}_overlay.png'), overlay)

    # 汇总 CSV
    df = pd.DataFrame(results)
    df.to_csv(Path(args.output) / 'metrics.csv', index=False)
    print('\nAverage metrics:')
    print(df.select_dtypes(include=[np.number]).mean())

if __name__ == '__main__':
    main()