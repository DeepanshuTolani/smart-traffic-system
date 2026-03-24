"""
=====================================================
 TrafficAI — Dataset Preparation Script
 Downloads + organises traffic detection datasets
=====================================================
 Usage:
   python scripts/prepare_dataset.py --source roboflow --api-key YOUR_KEY
   python scripts/prepare_dataset.py --source coco     --classes 2 5 7 9
   python scripts/prepare_dataset.py --source custom   --input /path/to/raw/
=====================================================
"""

import argparse
import logging
import os
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

logger = logging.getLogger("TrafficAI.DataPrep")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")

# COCO class IDs that map to our traffic classes
COCO_TRAFFIC_CLASSES = {
    2:  0,   # car        → 0
    7:  1,   # truck      → 1
    5:  2,   # bus        → 2
    3:  3,   # motorcycle → 3
    1:  4,   # bicycle    → 4
    0:  5,   # person     → 5
    9:  6,   # traffic light → 6
    11: 7,   # stop sign  → 7
}

SPLITS = {"train": 0.80, "val": 0.15, "test": 0.05}


# ════════════════════════════════════════════════════════════════════════════
#  Argument Parser
# ════════════════════════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser(description="Prepare traffic detection dataset")
    p.add_argument("--source", choices=["roboflow", "coco", "custom"],
                   default="custom", help="Dataset source")
    p.add_argument("--api-key", default="", help="Roboflow API key")
    p.add_argument("--workspace", default="", help="Roboflow workspace slug")
    p.add_argument("--project", default="", help="Roboflow project slug")
    p.add_argument("--version", type=int, default=1, help="Roboflow dataset version")
    p.add_argument("--input", default="data/raw", help="Raw input folder (custom)")
    p.add_argument("--output", default="data", help="Output dataset root")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--augment", action="store_true", help="Apply offline augmentations")
    return p.parse_args()


# ════════════════════════════════════════════════════════════════════════════
#  Roboflow Download
# ════════════════════════════════════════════════════════════════════════════
def download_from_roboflow(args):
    try:
        from roboflow import Roboflow
    except ImportError:
        logger.error("Install roboflow: pip install roboflow")
        sys.exit(1)

    logger.info(f"Downloading from Roboflow: {args.workspace}/{args.project} v{args.version}")
    rf = Roboflow(api_key=args.api_key)
    project = rf.workspace(args.workspace).project(args.project)
    dataset = project.version(args.version).download("yolov8")
    logger.info(f"  ✓ Downloaded to: {dataset.location}")
    return dataset.location


# ════════════════════════════════════════════════════════════════════════════
#  Custom Dataset Split
# ════════════════════════════════════════════════════════════════════════════
def split_custom_dataset(input_dir: str, output_dir: str, seed: int = 42):
    """Split images + labels into train/val/test."""
    input_p = Path(input_dir)
    img_dir  = input_p / "images"
    lbl_dir  = input_p / "labels"

    if not img_dir.exists():
        logger.error(f"Images folder not found: {img_dir}")
        sys.exit(1)

    img_files = sorted([
        p for p in img_dir.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ])
    logger.info(f"  Found {len(img_files)} images in {img_dir}")

    random.seed(seed)
    random.shuffle(img_files)

    n = len(img_files)
    n_train = int(n * SPLITS["train"])
    n_val   = int(n * SPLITS["val"])

    split_map = {
        "train": img_files[:n_train],
        "val":   img_files[n_train:n_train + n_val],
        "test":  img_files[n_train + n_val:],
    }

    output_p = Path(output_dir)
    stats = {}

    for split, files in split_map.items():
        out_img = output_p / "images" / split
        out_lbl = output_p / "labels" / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

        copied = 0
        for img_p in files:
            # Image
            shutil.copy2(img_p, out_img / img_p.name)
            # Label
            if lbl_dir.exists():
                lbl_p = lbl_dir / (img_p.stem + ".txt")
                if lbl_p.exists():
                    shutil.copy2(lbl_p, out_lbl / lbl_p.name)
            copied += 1

        stats[split] = copied
        logger.info(f"  {split:>5}: {copied:,} images → {out_img}")

    return stats


# ════════════════════════════════════════════════════════════════════════════
#  Offline Augmentation
# ════════════════════════════════════════════════════════════════════════════
def augment_dataset(train_img_dir: str, train_lbl_dir: str, multiplier: int = 2):
    """Simple offline augmentation: flip, brightness, blur."""
    logger.info(f"  Augmenting training set (×{multiplier})...")
    img_dir = Path(train_img_dir)
    lbl_dir = Path(train_lbl_dir)

    originals = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    added = 0

    for img_p in originals:
        img = cv2.imread(str(img_p))
        if img is None:
            continue

        lbl_p = lbl_dir / (img_p.stem + ".txt")
        lbl_text = lbl_p.read_text() if lbl_p.exists() else ""

        for i in range(1, multiplier):
            aug_img = _random_augment(img)
            aug_name = f"{img_p.stem}_aug{i}{img_p.suffix}"
            cv2.imwrite(str(img_dir / aug_name), aug_img)
            if lbl_text:
                (lbl_dir / (img_p.stem + f"_aug{i}.txt")).write_text(
                    _augment_labels(lbl_text, i)
                )
            added += 1

    logger.info(f"  ✓ Added {added} augmented images")


def _random_augment(img: np.ndarray) -> np.ndarray:
    # Random horizontal flip
    if random.random() > 0.5:
        img = cv2.flip(img, 1)
    # Random brightness
    factor = random.uniform(0.7, 1.3)
    img = np.clip(img.astype(float) * factor, 0, 255).astype(np.uint8)
    # Random Gaussian blur
    if random.random() > 0.7:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    # Random noise
    if random.random() > 0.8:
        noise = np.random.normal(0, 5, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def _augment_labels(lbl_text: str, aug_idx: int) -> str:
    """Adjust labels for horizontal flip (aug_idx 1 = flipped)."""
    if aug_idx != 1:
        return lbl_text
    lines = []
    for line in lbl_text.strip().splitlines():
        parts = line.split()
        if len(parts) == 5:
            cls_id, cx, cy, w, h = parts
            cx_new = round(1.0 - float(cx), 6)
            lines.append(f"{cls_id} {cx_new} {cy} {w} {h}")
        else:
            lines.append(line)
    return "\n".join(lines)


# ════════════════════════════════════════════════════════════════════════════
#  data.yaml Generator
# ════════════════════════════════════════════════════════════════════════════
def write_data_yaml(output_dir: str):
    p = Path(output_dir)
    cfg = {
        "path":  str(p.resolve()),
        "train": "images/train",
        "val":   "images/val",
        "test":  "images/test",
        "nc":    8,
        "names": {
            0: "car",         1: "truck",       2: "bus",
            3: "motorcycle",  4: "bicycle",      5: "person",
            6: "traffic_light", 7: "stop_sign",
        },
    }
    out = p / "data.yaml"
    with open(out, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    logger.info(f"  ✓ data.yaml written to: {out}")


# ════════════════════════════════════════════════════════════════════════════
#  Dataset Statistics
# ════════════════════════════════════════════════════════════════════════════
def print_dataset_stats(output_dir: str):
    p = Path(output_dir)
    logger.info("\n📊 Dataset Statistics:")
    logger.info("=" * 50)

    class_counts = {i: 0 for i in range(8)}
    total_imgs = 0

    for split in ["train", "val", "test"]:
        img_dir = p / "images" / split
        lbl_dir = p / "labels" / split
        n_imgs = len(list(img_dir.glob("*.jpg"))) + len(list(img_dir.glob("*.png"))) if img_dir.exists() else 0
        total_imgs += n_imgs

        n_labels = 0
        if lbl_dir.exists():
            for lf in lbl_dir.glob("*.txt"):
                for line in lf.read_text().strip().splitlines():
                    parts = line.split()
                    if parts:
                        cls_id = int(parts[0])
                        class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
                        n_labels += 1

        logger.info(f"  {split:<6}: {n_imgs:>5} images | {n_labels:>6} labels")

    logger.info(f"  {'TOTAL':<6}: {total_imgs:>5} images")
    logger.info("\n  Class distribution:")
    names = ["car","truck","bus","motorcycle","bicycle","person","traffic_light","stop_sign"]
    for i, name in enumerate(names):
        cnt = class_counts.get(i, 0)
        bar = "█" * min(40, cnt // max(1, sum(class_counts.values()) // 40))
        logger.info(f"    [{i}] {name:<16}: {cnt:>6}  {bar}")
    logger.info("=" * 50)


# ════════════════════════════════════════════════════════════════════════════
#  Main
# ════════════════════════════════════════════════════════════════════════════
def main():
    args = parse_args()
    logger.info("╔══════════════════════════════════════════════╗")
    logger.info("║    📦 TrafficAI — Dataset Preparation         ║")
    logger.info("╚══════════════════════════════════════════════╝")
    logger.info(f"  Source : {args.source}")
    logger.info(f"  Output : {args.output}")

    if args.source == "roboflow":
        loc = download_from_roboflow(args)
        logger.info(f"  Dataset ready at: {loc}")
    elif args.source == "custom":
        stats = split_custom_dataset(args.input, args.output, args.seed)
        if args.augment:
            augment_dataset(
                f"{args.output}/images/train",
                f"{args.output}/labels/train",
            )
        write_data_yaml(args.output)
        print_dataset_stats(args.output)

    logger.info("\n✅ Dataset preparation complete.")
    logger.info(f"  Next: python src/train.py --data {args.output}/data.yaml")


if __name__ == "__main__":
    main()
