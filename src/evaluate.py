# -*- coding: utf-8 -*-
"""评估脚本：测试集指标 + 混淆矩阵 + 正确/错误案例导出。

用法：python src/evaluate.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
# 配置中文字体，避免混淆矩阵中的中文显示为方块
for _font in ("Microsoft YaHei", "SimHei", "SimSun"):
    if any(_font.lower() in f.name.lower() for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_font]
        break
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

from config import (BEST_MODEL, MODEL_CONFIG, CLASSES, ROOT, NUM_CLASSES,
                    IMG_SIZE, MEAN, STD)
from dataset import FruitDataset, get_transforms
from model import get_model
from torch.utils.data import DataLoader


def load_model(device):
    with open(MODEL_CONFIG, encoding="utf-8") as f:
        meta = json.load(f)
    model = get_model(meta["model_name"], meta["num_classes"], pretrained=False)
    state = torch.load(BEST_MODEL, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, meta


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_model(device)
    ds = FruitDataset(ROOT / "dataset", "test",
                      get_transforms("test", meta.get("img_size", IMG_SIZE)))
    loader = DataLoader(ds, batch_size=32, shuffle=False)

    ys, preds, probs, paths = [], [], [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            p = torch.softmax(logits, 1)
            preds.extend(logits.argmax(1).cpu().tolist())
            probs.extend(p.cpu().numpy())
            ys.extend(y.tolist())
        paths = [str(p.relative_to(ROOT)).replace("\\", "/") for p, _ in ds.samples]

    acc = accuracy_score(ys, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        ys, preds, average="macro", zero_division=0)
    print(f"测试集：{len(ys)} 张 | Top-1 准确率 {acc:.4f} | "
          f"Macro-P {prec:.4f} R {rec:.4f} F1 {f1:.4f}")
    print(classification_report(ys, preds, target_names=CLASSES, zero_division=0))

    # 混淆矩阵
    cm = confusion_matrix(ys, preds, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
    ax.set_title("测试集混淆矩阵")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax); fig.tight_layout()
    cm_path = ROOT / "models" / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=150); plt.close(fig)
    print(f"[保存] 混淆矩阵 {cm_path}")

    # 案例：5 正确 + 2 错误
    cases = {"correct": [], "wrong": []}
    for i, (y, pr, prb, path) in enumerate(zip(ys, preds, probs, paths)):
        item = {"path": path, "true": CLASSES[y], "pred": CLASSES[pr],
                "confidence": round(float(prb[pr]), 4),
                "top3": [{"class": CLASSES[k], "score": round(float(prb[k]), 4)}
                         for k in np.argsort(prb)[-3:][::-1]]}
        key = "correct" if y == pr else "wrong"
        if len(cases[key]) < (5 if key == "correct" else 2):
            cases[key].append(item)
    case_path = ROOT / "models" / "error_analysis.json"
    with open(case_path, "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)
    print(f"[保存] 案例分析 {case_path}")


if __name__ == "__main__":
    main()
