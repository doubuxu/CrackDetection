# union_csv_dataset.py
import cv2
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from albumentations import (
    Compose,
    Normalize,
    Resize,
    HorizontalFlip,
    VerticalFlip,
    RandomBrightnessContrast,
    RandomGamma
)
from albumentations.augmentations.crops.transforms import CropNonEmptyMaskIfExists
from albumentations.pytorch import ToTensorV2

mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]


class UnionCsvDataset(Dataset):
    def __init__(self, csv_file, crop_size=256, train=True):
        self.df = pd.read_csv(csv_file)
        self.train = train
        self.crop_size = crop_size
        self.transform = self._build_transform()

    def _build_transform(self):
        if self.train:
            return Compose([
                # 80% 概率裁到有裂缝区域
                CropNonEmptyMaskIfExists(
                    self.crop_size,
                    self.crop_size,
                    ignore_values=[0],
                    p=0.8
                ),
                Resize(self.crop_size, self.crop_size),
                HorizontalFlip(p=0.5),
                VerticalFlip(p=0.5),
                RandomBrightnessContrast(p=0.3),
                RandomGamma(p=0.3),
                Normalize(mean=mean, std=std),
                ToTensorV2()
            ])
        else:
            return Compose([
                Resize(self.crop_size, self.crop_size),
                Normalize(mean=mean, std=std),
                ToTensorV2()
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img = cv2.imread(row.img)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        msk = cv2.imread(row.label, 0)
        msk = (msk > 0).astype(np.uint8)

        aug = self.transform(image=img, mask=msk)

        image = aug['image']
        mask  = aug['mask'].unsqueeze(0).float()  # 1×H×W

        return image, mask
