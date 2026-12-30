# -*- coding: utf-8 -*-
"""训练脚本：训练循环 + TensorBoard 记录 + 最佳权重保存。

用法：
  python src/train.py --exp E3_resnet18_finetune
  python src/train.py --exp E3_resnet18_finetune --epochs 2 --max-batches 3   # 快速验证
三组实验：
  python src/train.py --all
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import f1_score

from config import (SEED, CLASSES, NUM_CLASSES, MEAN, STD, WEIGHT_DECAY,
                    LABEL_SMOOTHING, BEST_MODEL, MODEL_CONFIG, RUNS_DIR,
                    EXPERIMENTS, MODEL_DIR, ensure_dirs)
from dataset import build_dataloaders
from model import get_model, count_parameters


def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def accuracy_from_logits(logits, y):
    return (logits.argmax(1) == y).float().mean().item()


def run_epoch(model, loader, criterion, optimizer, device, train=True, max_batches=None):
    model.train(train)
    total_loss, total_acc, n = 0.0, 0.0, 0
    all_y, all_pred = [], []
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        if train:
            optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        if train:
            loss.backward()
            optimizer.step()
        bs = y.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy_from_logits(logits, y) * bs
        n += bs
        all_y.extend(y.cpu().tolist())
        all_pred.extend(logits.argmax(1).cpu().tolist())
    f1 = f1_score(all_y, all_pred, average="macro", zero_division=0) if n else 0.0
    return total_loss / max(n, 1), total_acc / max(n, 1), f1


def train_one(exp_name, cfg, epochs=None, batch_size=None, max_batches=None,
              device=None, writer=None):
    set_seed(SEED)
    ensure_dirs()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ep = epochs or cfg["epochs"]
    bs = batch_size or cfg["batch_size"]
    img_size = cfg["img_size"]

    loaders, sizes = build_dataloaders(batch_size=bs, img_size=img_size)
    print(f"[{exp_name}] 样本数: {sizes} | 设备: {device}")

    model = get_model(cfg["model"], NUM_CLASSES, cfg["pretrained"], cfg["freeze_backbone"])
    model.to(device)
    total_p, train_p = count_parameters(model)
    print(f"[{exp_name}] 参数量: 总 {total_p:,} / 可训练 {train_p:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["lr"], weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=ep)

    log_dir = RUNS_DIR / exp_name
    writer = writer or SummaryWriter(str(log_dir))
    writer.add_text("experiment/desc", cfg["desc"])
    writer.add_text("experiment/config", json.dumps(cfg, ensure_ascii=False))

    best_f1 = -1.0
    best_state = None
    t0 = time.time()
    for epoch in range(1, ep + 1):
        tr_loss, tr_acc, tr_f1 = run_epoch(model, loaders["train"], criterion,
                                           optimizer, device, True, max_batches)
        va_loss, va_acc, va_f1 = run_epoch(model, loaders["val"], criterion,
                                           optimizer, device, False, max_batches)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        writer.add_scalar("Loss/train", tr_loss, epoch)
        writer.add_scalar("Loss/val", va_loss, epoch)
        writer.add_scalar("Accuracy/train", tr_acc, epoch)
        writer.add_scalar("Accuracy/val", va_acc, epoch)
        writer.add_scalar("F1/val", va_f1, epoch)
        writer.add_scalar("LR/lr", lr, epoch)
        print(f"[{exp_name}] E{epoch:02d}/{ep} "
              f"loss {tr_loss:.4f}/{va_loss:.4f} acc {tr_acc:.3f}/{va_acc:.3f} "
              f"valF1 {va_f1:.3f} lr {lr:.2e}")

        if va_f1 > best_f1:
            best_f1 = va_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    writer.close()
    elapsed = time.time() - t0
    print(f"[{exp_name}] 完成，用时 {elapsed:.1f}s，最佳验证 Macro-F1={best_f1:.4f}")

    # 最终实验（E3）或显式指定时，保存最佳权重与配置
    if best_state is not None:
        torch.save(best_state, BEST_MODEL)
        meta = {
            "model_name": cfg["model"], "num_classes": NUM_CLASSES,
            "classes": CLASSES, "img_size": img_size,
            "mean": MEAN, "std": STD, "best_val_macro_f1": best_f1,
            "experiment": exp_name, "total_params": total_p,
            "trainable_params": train_p,
        }
        with open(MODEL_CONFIG, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"[保存] {BEST_MODEL} 与 {MODEL_CONFIG}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=list(EXPERIMENTS), help="实验名")
    ap.add_argument("--all", action="store_true", help="按顺序跑完三组实验")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--max-batches", type=int, help="每轮最多批次数，用于快速验证")
    ap.add_argument("--device", choices=["cpu", "cuda"])
    args = ap.parse_args()
    if not args.exp and not args.all:
        ap.error("请指定 --exp 或 --all")
    device = torch.device(args.device) if args.device else None
    names = list(EXPERIMENTS) if args.all else [args.exp]
    for name in names:
        train_one(name, EXPERIMENTS[name], args.epochs, args.batch_size,
                  args.max_batches, device)


if __name__ == "__main__":
    main()
