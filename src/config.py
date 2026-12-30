# -*- coding: utf-8 -*-
"""全局配置：类别、路径、超参数、实验矩阵。
所有模块从这里读取配置，避免类别顺序/预处理参数在训练和推理之间不一致。
"""
from pathlib import Path

# ---------- 路径 ----------
ROOT = Path(__file__).resolve().parent.parent          # 项目根目录
DATA_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
RUNS_DIR = ROOT / "runs"
FRONTEND_DIR = ROOT / "frontend"
UPLOAD_DIR = ROOT / "uploads"
BEST_MODEL = MODEL_DIR / "best_model.pth"
MODEL_CONFIG = MODEL_DIR / "model_config.json"

# ---------- 类别 ----------
# 列表顺序即类别索引，训练、评估、推理都从这里读取
CLASSES = ["apple", "banana", "grape", "orange", "strawberry"]
CLASS_NAMES_CN = {
    "apple": "苹果", "banana": "香蕉", "grape": "葡萄",
    "orange": "橙子", "strawberry": "草莓",
}
NUM_CLASSES = len(CLASSES)

# ---------- 图像与归一化 ----------
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]   # ImageNet 归一化参数，与预训练权重一致
STD = [0.229, 0.224, 0.225]

# ---------- 训练默认参数 ----------
SEED = 42
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05
SCHEDULER = "cosine"           # cosine | step | none

# ---------- 三组实验矩阵：基线 / 冻结主干 / 全量微调 ----------
# name: 与 runs/ 下的日志目录名一致
EXPERIMENTS = {
    "E1_baseline_cnn": {
        "model": "baseline_cnn",
        "pretrained": False,
        "freeze_backbone": False,
        "img_size": 128,
        "lr": 1e-3,
        "epochs": 15,
        "batch_size": 32,
        "desc": "自定义轻量 CNN 基线，建立对照",
    },
    "E2_resnet18_frozen": {
        "model": "resnet18",
        "pretrained": True,
        "freeze_backbone": True,
        "img_size": 224,
        "lr": 1e-3,
        "epochs": 12,
        "batch_size": 32,
        "desc": "ResNet18 冻结主干，只训练分类头，验证特征迁移",
    },
    "E3_resnet18_finetune": {
        "model": "resnet18",
        "pretrained": True,
        "freeze_backbone": False,
        "img_size": 224,
        "lr": 3e-4,
        "epochs": 20,
        "batch_size": 32,
        "desc": "ResNet18 全量微调，作为最终模型",
    },
}

def ensure_dirs():
    for d in (MODEL_DIR, RUNS_DIR, UPLOAD_DIR, DATA_DIR):
        d.mkdir(parents=True, exist_ok=True)
