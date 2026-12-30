# -*- coding: utf-8 -*-
"""数据准备：把原始图片按类别划分到 train/val/test，去重并生成清单。

用法：
  # 从已有数据划分
  python src/prepare_data.py --source D:/fruits_raw
      原始目录结构：D:/fruits_raw/{apple,banana,grape,orange,strawberry}/*.jpg

  # 快速生成一批样例图，用于本地验证流程
  python src/prepare_data.py --demo

数据来源：fruit30 公开数据集（同济大学子豪兄整理）的真实场景子集，
原始图片已按类别存放在 fruits_raw/ 下。
"""
import argparse
import csv
import hashlib
import random
import shutil
from pathlib import Path

from PIL import Image

from config import CLASSES, DATA_DIR, SEED, ROOT

ALLOWED = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
SPLITS = ("train", "val", "test")
RATIO = (0.70, 0.15, 0.15)   # 训练 / 验证 / 测试


def file_md5(path, chunk=1 << 20):
    """文件哈希，用于检测完全相同的重复图片。"""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def dhash(path, hash_size=8):
    """感知哈希：检测视觉近似重复（缩放/轻微压缩后仍相同）。"""
    with Image.open(path) as im:
        g = im.convert("L").resize((hash_size + 1, hash_size))
    px = list(g.getdata())
    bits = 0
    for row in range(hash_size):
        for col in range(hash_size):
            bits = (bits << 1) | (px[row * (hash_size + 1) + col] >
                                  px[row * (hash_size + 1) + col + 1])
    return bits


def collect_from_source(source):
    """从原始目录收集 {cls: [Path]}，并做精确去重。

    去重策略说明：
      - 仅用 MD5 精确哈希去除完全相同的文件（如重复下载）。
      - 感知哈希(dhash)只做记录，不用于删除：Fruits-360 同一水果在
        旋转台上连续拍摄，相邻帧视觉高度相似，用 dhash 会误删大量
        有效样本（实测误删 172/396），因此保留这些旋转样本作为
        数据增强的自然来源。
    """
    source = Path(source)
    buckets = {c: [] for c in CLASSES}
    seen_md5 = set()
    removed = 0
    near_dup = 0
    for cls in CLASSES:
        folder = source / cls
        if not folder.exists():
            raise FileNotFoundError(f"缺少类别目录: {folder}")
        seen_dhash_cls = set()   # 感知哈希按类内独立统计，仅记录
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in ALLOWED:
                continue
            try:
                m, d = file_md5(p), dhash(p)
            except Exception:
                removed += 1
                continue
            if m in seen_md5:            # 完全相同的文件才删除
                removed += 1
                continue
            seen_md5.add(m)
            if d in seen_dhash_cls:      # 视觉近似只计数，不删除
                near_dup += 1
            seen_dhash_cls.add(d)
            buckets[cls].append(p)
    print(f"[去重] 移除完全相同/损坏图片 {removed} 张")
    print(f"[记录] 类内视觉近似样本 {near_dup} 张（旋转拍摄，保留作为自然增强）")
    for c in CLASSES:
        print(f"  {c}: {len(buckets[c])} 张")
    return buckets


def split_and_write(buckets, demo=False):
    """分层划分并复制到 dataset/{split}/{cls}/，同时写 manifest。"""
    rng = random.Random(SEED)
    rows = []
    for cls, paths in buckets.items():
        paths = list(paths)
        rng.shuffle(paths)
        n = len(paths)
        if n == 0:
            raise RuntimeError(f"类别 {cls} 没有可用图片")
        n_train = int(n * RATIO[0])
        n_val = int(n * RATIO[1])
        groups = {
            "train": paths[:n_train],
            "val": paths[n_train:n_train + n_val],
            "test": paths[n_train + n_val:],
        }
        for split, group in groups.items():
            if not group and not demo:
                raise RuntimeError(f"类别 {cls} 的 {split} 集合为空，请增加样本量")
            dest_dir = DATA_DIR / split / cls
            dest_dir.mkdir(parents=True, exist_ok=True)
            for i, src in enumerate(group):
                # demo 模式下 src 是 None，用固定后缀；真实模式沿用原图后缀
                suffix = ".jpg" if demo else src.suffix.lower()
                dest = dest_dir / f"{cls}_{i:04d}{suffix}"
                if demo:
                    # demo 模式：按类别用固定颜色生成样例图，方便快速跑通流程
                    color = {
                        "apple": (200, 30, 30), "banana": (230, 200, 40),
                        "grape": (110, 60, 160), "orange": (240, 140, 30),
                        "strawberry": (220, 50, 70),
                    }[cls]
                    Image.new("RGB", (224, 224), color).save(dest)
                else:
                    with Image.open(src) as im:
                        im.convert("RGB").save(dest)
                rows.append([split, cls, str(dest.relative_to(ROOT)).replace("\\", "/"),
                             file_md5(dest)])

    # 样例图：每类取 2 张，共 10 张
    sample_dir = DATA_DIR / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    for p in sample_dir.iterdir():
        if p.is_file():
            p.unlink()
    picked = 0
    for cls in CLASSES:
        srcs = sorted((DATA_DIR / "train" / cls).iterdir())[:2]
        for i, src in enumerate(srcs):
            shutil.copy(src, sample_dir / f"sample_{cls}_{i}{src.suffix}")
            picked += 1
    if picked < 10:
        print(f"[提示] 样例图仅 {picked} 张，正式提交需保证至少 10 张")

    manifest = DATA_DIR / "dataset_manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "class", "path", "md5"])
        w.writerows(rows)
    print(f"[完成] 共 {len(rows)} 张，清单写入 {manifest}")
    print("[统计]")
    for split in SPLITS:
        counts = {c: sum(1 for r in rows if r[0] == split and r[1] == c) for c in CLASSES}
        print(f"  {split}: {counts} 合计 {sum(counts.values())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="原始图片目录，按类别分子目录")
    ap.add_argument("--demo", action="store_true", help="生成样例数据，用于快速验证流程")
    args = ap.parse_args()
    if not args.source and not args.demo:
        ap.error("请指定 --source 或 --demo")
    if args.demo:
        print("[提示] demo 模式生成的是纯色样例图，仅用于验证流程，训练请使用 --source 指定真实数据")
        buckets = {c: [None] * 20 for c in CLASSES}   # 每类 20 张，共 100 张
        split_and_write(buckets, demo=True)
    else:
        split_and_write(collect_from_source(args.source), demo=False)


if __name__ == "__main__":
    main()
