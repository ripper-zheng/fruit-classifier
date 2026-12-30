# -*- coding: utf-8 -*-
"""单图推理：加载 best_model.pth 对一张图片预测，供命令行与 Flask 复用。

用法：python src/predict.py dataset/samples/sample_apple_0.jpg
"""
import json
import time
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from config import (BEST_MODEL, MODEL_CONFIG, CLASSES, CLASS_NAMES_CN,
                    MEAN, STD, IMG_SIZE)


class Predictor:
    def __init__(self, model_path=BEST_MODEL, config_path=MODEL_CONFIG, device=None):
        with open(config_path, encoding="utf-8") as f:
            self.meta = json.load(f)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        from model import get_model
        self.model = get_model(self.meta["model_name"], self.meta["num_classes"],
                               pretrained=False)
        state = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        size = self.meta.get("img_size", IMG_SIZE)
        mean = self.meta.get("mean", MEAN); std = self.meta.get("std", STD)
        self.transform = transforms.Compose([
            transforms.Resize((size, size)), transforms.ToTensor(),
            transforms.Normalize(mean, std)])
        self.size = size

    def predict(self, image_path):
        t0 = time.time()
        with Image.open(image_path) as img:
            x = self.transform(img.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, 1)[0].cpu().numpy()
        order = probs.argsort()[::-1]
        top3 = [{"class": CLASSES[k], "name": CLASS_NAMES_CN[CLASSES[k]],
                 "score": round(float(probs[k]), 4)} for k in order[:3]]
        top = int(order[0])
        return {
            "prediction": CLASSES[top],
            "category": CLASS_NAMES_CN[CLASSES[top]],
            "confidence": round(float(probs[top]), 4),
            "top3": top3,
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
            "model": self.meta.get("model_name", "unknown"),
        }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="待预测图片路径")
    a = ap.parse_args()
    p = Predictor()
    print(json.dumps(p.predict(a.image), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
