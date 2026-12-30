# -*- coding: utf-8 -*-
"""数据集加载与预处理：Dataset / DataLoader / transforms。
训练集用随机增强，验证/测试/推理用确定性变换，避免训练部署不一致。
"""
from pathlib import Path

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from config import CLASSES, MEAN, STD, DATA_DIR, IMG_SIZE, BATCH_SIZE


def get_transforms(split="train", img_size=IMG_SIZE):
    """split: train（含增强）| val | test | infer（确定性）。"""
    if split == "train":
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


class FruitDataset(Dataset):
    """从 dataset/{split}/{class}/ 目录读取图片。"""
    def __init__(self, root, split="train", transform=None, img_size=IMG_SIZE):
        self.root = Path(root)
        self.split = split
        self.transform = transform or get_transforms(split, img_size)
        self.samples = []          # (绝对路径, 类别索引)
        self.class_to_idx = {c: i for i, c in enumerate(CLASSES)}
        for cls in CLASSES:
            folder = self.root / split / cls
            if not folder.exists():
                continue
            for p in sorted(folder.iterdir()):
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                    self.samples.append((p, self.class_to_idx[cls]))
        if not self.samples:
            raise RuntimeError(
                f"未在 {self.root / split} 找到任何图片。请先运行 python src/prepare_data.py 准备数据。"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            image = img.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def build_dataloaders(root=DATA_DIR, batch_size=BATCH_SIZE, img_size=IMG_SIZE,
                      num_workers=0):
    """返回 train/val/test 三个 DataLoader 及各集合样本数。"""
    datasets = {
        split: FruitDataset(root, split, get_transforms(split, img_size), img_size)
        for split in ("train", "val", "test")
    }
    loaders = {
        split: DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                          num_workers=num_workers, pin_memory=False)
        for split, ds in datasets.items()
    }
    sizes = {split: len(ds) for split, ds in datasets.items()}
    return loaders, sizes
