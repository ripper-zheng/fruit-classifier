# -*- coding: utf-8 -*-
"""模型定义：轻量 CNN 基线 + ResNet18 迁移学习。
训练和推理共用 get_model()，保证结构完全一致。
"""
import torch
import torch.nn as nn
from torchvision import models

from config import NUM_CLASSES


class BaselineCNN(nn.Module):
    """轻量卷积网络，作为 E1 基线。输入 128x128。"""
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.Dropout(0.2), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_resnet18(num_classes=NUM_CLASSES, pretrained=True, freeze_backbone=False):
    """ResNet18：可用 ImageNet 预训练权重，也可冻结主干只训练分类头。"""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    if freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = False
    return model


def get_model(name="resnet18", num_classes=NUM_CLASSES,
              pretrained=True, freeze_backbone=False):
    """统一模型工厂。name: baseline_cnn | resnet18"""
    if name == "baseline_cnn":
        return BaselineCNN(num_classes)
    if name == "resnet18":
        return build_resnet18(num_classes, pretrained, freeze_backbone)
    raise ValueError(f"未知模型: {name}")


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
