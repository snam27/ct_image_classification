
"""데이터 불러오기 + 전처리(transform) + DataLoader"""

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from ct_image_classification import config


# 1. 데이터 불러오기 ------------------------------------------------------
def load_split(split):
    """split('train', 'val', 'test')의 이미지와 라벨을 불러온다.
       반환: images (N, 128, 128) uint8, labels (N,) int, df (CSV 원본)
    """
    data = np.load(config.NPZ_PATH)
    df = pd.read_csv(config.SPLIT_DIR / f"{split}.csv")   # image_index, target, class_name

    idx = df["image_index"].values
    images = data[f"{split}_images"][idx]
    labels = df["target"].values

    # CSV 라벨이 npz 원본 라벨과 같은지 확인
    npz_labels = data[f"{split}_labels"].reshape(-1)[idx]
    assert (npz_labels == labels).all(), f"{split}.csv의 target이 npz 라벨과 다름."

    return images, labels, df


# 2. 전처리 (transform) ----------------------------------------------------
'''
def get_transforms(train):
    """train=True면 증강 포함, False면 기본 전처리만"""
    steps = [
        transforms.Grayscale(num_output_channels=3),          # 1채널 -> 3채널 (같은 값 복사)
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    ]

    if train:
        # 좌우/상하 반전(Flip)은 쓰지 않는다.
        #  - 시상면 영상에서 반전하면 실제로는 없는 방향의 영상이 됨
        #  - 왼쪽/오른쪽 장기(대퇴골, 신장, 폐)를 구분하는 단서가 망가질 수 있음
        # 대신 장기 형태와 방향을 유지하는 '약한' 변형만 사용한다.
        steps += [
            transforms.RandomAffine(
                degrees=10,              # ±10° 회전(환자 자세 차이)
                translate=(0.05, 0.05),  # 상하좌우 5% 이동(슬라이스 위치 차이)
                scale=(0.95, 1.05),      # ±5% 확대/축소(장기 크기 차이)
            ),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),  # 촬영 장비별 밝기/대비 차이
        ]

    steps += [
        transforms.ToTensor(),                           # [0, 255] -> [0, 1], (3, H, W)
        transforms.Normalize(config.MEAN, config.STD),   # 정규화
    ]
    return transforms.Compose(steps)
'''

def get_transforms(train, augment="default"):
    """train=True면 증강 포함, False면 기본 전처리만

    augment (train=True일 때만 사용, 개선 실험용)
      "default"   : 약한 회전·이동·확대/축소 + 밝기·대비  ← baseline
      "intensity" : 밝기·대비만 (위치·형태는 그대로)
      "none"      : 증강 없음
    """
    steps = [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    ]

    if train and augment == "default":
        steps += [
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    elif train and augment == "intensity":
        steps.append(transforms.ColorJitter(brightness=0.1, contrast=0.1))

    steps += [
        transforms.ToTensor(),
        transforms.Normalize(config.MEAN, config.STD),
    ]
    return transforms.Compose(steps)

# 3. Dataset ---------------------------------------------------------------
class OrganDataset(Dataset):
    def __init__(self, split, transform=None):
        self.images, self.labels, _ = load_split(split)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = Image.fromarray(self.images[i])   # numpy -> PIL (흑백)
        if self.transform:
            img = self.transform(img)
        return img, int(self.labels[i])


# 4. DataLoader ------------------------------------------------------------
def get_dataloaders(batch_size=config.BATCH_SIZE, num_workers=0, augment="default"):
    """train/val/test DataLoader를 dictionary로 반환
    (Windows + Jupyter에서는 num_workers=0이 가장 안전)"""
    datasets = {
        "train": OrganDataset("train", get_transforms(train=True, augment=augment)),
        "val": OrganDataset("val", get_transforms(train=False)),
        "test": OrganDataset("test", get_transforms(train=False)),
    }

    loaders = {}
    for split, dataset in datasets.items():
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),   # train만 섞기
            num_workers=num_workers,
        )
    return datasets, loaders

