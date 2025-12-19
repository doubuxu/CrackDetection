import os, cv2, numpy as np
from torch.utils.data import Dataset
from pathlib import Path
from albumentations import Compose, Resize, Normalize, RandomCrop
from albumentations.pytorch import ToTensorV2

mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]

def get_transforms(train=True, crop_size=256):
    if train:
        return Compose([RandomCrop(crop_size, crop_size),
                        Normalize(mean=mean, std=std), ToTensorV2()])
    else:
        return Compose([Resize(crop_size, crop_size),
                        Normalize(mean=mean, std=std), ToTensorV2()])

class Crack500Whole(Dataset):
    def __init__(self, root, split='train', crop_size=256):
        self.root      = root
        self.split     = split
        self.img_dir   = os.path.join(root, split)
        # 掩码目录：训练用 'label'，验证用 'val_label'
        self.mask_dir  = os.path.join(root, 'label' if split == 'train' else 'val_label')
        self.crop_size = crop_size

        # ---- 统一过滤：只保留有对应掩码的样本 ----
        all_img = [f for f in os.listdir(self.img_dir)
                   if f.lower().endswith(('.jpg', '.png'))]
        self.ids = []
        for name in all_img:
            stem = Path(name).stem
            if any(os.path.isfile(os.path.join(self.mask_dir, stem + ext))
                   for ext in ['.png', '.jpg', '.jpeg']):
                self.ids.append(name)
        if len(self.ids) == 0:
            raise RuntimeError(f'No valid image-mask pairs in {split}/'
                               f'{os.path.basename(self.mask_dir)}')
        self.ids.sort()   # 保证 deterministic
        self.transform = get_transforms(train=(split == 'train'), crop_size=crop_size)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        name     = self.ids[idx]
        img_path = os.path.join(self.img_dir, name)
        stem     = Path(name).stem
        # 探测掩码文件
        for ext in ['.png', '.jpg', '.jpeg']:
            mask_path = os.path.join(self.mask_dir, stem + ext)
            if os.path.isfile(mask_path):
                break
        else:
            raise FileNotFoundError(f'No mask for {stem} in {self.mask_dir}')

        image = cv2.imread(img_path)[:, :, ::-1]
        mask  = cv2.imread(mask_path, 0)
        if mask is None:
            raise ValueError(f'Broken mask: {mask_path}')
        mask  = (mask > 0).astype(np.float32)

        aug   = self.transform(image=image, mask=mask)
        return aug['image'], aug['mask'].unsqueeze(0)