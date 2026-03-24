"""
=====================================================
 TrafficAI — YOLOv8 Training Script
 Real-time Traffic Vehicle Detection
=====================================================
 Usage:
   python src/train.py
   python src/train.py --model yolov8s --epochs 100 --batch 16
   python src/train.py --resume runs/train/traffic_detection/weights/last.pt
=====================================================
"""

import argparse
import os
import sys
import time
import shutil
import logging
from pathlib import Path
from datetime import datetime

import yaml
import torch
from ultralytics import YOLO

# ─── Setup Paths ────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import (
    setup_logging,
    load_config,
    verify_dataset,
    log_training_summary,
    count_dataset_images,
    compute_class_weights,
    export_model,
)

# ─── Logger ─────────────────────────────────────────────────────────────────
logger = logging.getLogger("TrafficAI.Train")


# ════════════════════════════════════════════════════════════════════════════
#  Argument Parser
# ════════════════════════════════════════════════════════════════════════════
def parse_args():
    parser = argparse.ArgumentParser(
        description="🚗 TrafficAI YOLOv8 — Vehicle Detection Trainer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model
    parser.add_argument("--model",   type=str, default="yolov8n.pt",
                        help="Base model weights (yolov8n/s/m/l/x.pt)")
    parser.add_argument("--resume",  type=str, default=None,
                        help="Resume training from checkpoint path")

    # Data
    parser.add_argument("--data",    type=str, default="data/data.yaml",
                        help="Path to dataset YAML config")
    parser.add_argument("--config",  type=str, default="configs/config.yaml",
                        help="Path to project config YAML")

    # Hyperparameters
    parser.add_argument("--epochs",  type=int,   default=100)
    parser.add_argument("--batch",   type=int,   default=16)
    parser.add_argument("--img",     type=int,   default=640, help="Image size")
    parser.add_argument("--lr0",     type=float, default=0.01)
    parser.add_argument("--device",  type=str,   default="",  help="cuda:0 or cpu")
    parser.add_argument("--workers", type=int,   default=8)
    parser.add_argument("--patience",type=int,   default=20,  help="Early stop patience")

    # Output
    parser.add_argument("--project", type=str, default="runs/train")
    parser.add_argument("--name",    type=str, default="traffic_detection")
    parser.add_argument("--exist-ok",action="store_true")
    parser.add_argument("--export",  action="store_true",
                        help="Export best model to ONNX after training")
    parser.add_argument("--no-amp",  action="store_true", help="Disable AMP")

    return parser.parse_args()


# ════════════════════════════════════════════════════════════════════════════
#  Pre-Training Checks
# ════════════════════════════════════════════════════════════════════════════
def pre_flight_checks(data_yaml: str, cfg: dict) -> bool:
    """Run sanity checks before training starts."""
    logger.info("=" * 60)
    logger.info("  🔍 PRE-FLIGHT CHECKS")
    logger.info("=" * 60)

    # 1. Dataset YAML
    if not Path(data_yaml).exists():
        logger.error(f"  ✗ data.yaml not found: {data_yaml}")
        return False
    logger.info(f"  ✓ Dataset config found: {data_yaml}")

    # 2. Dataset images
    stats = count_dataset_images(data_yaml)
    logger.info(f"  ✓ Train images : {stats.get('train', 0):,}")
    logger.info(f"  ✓ Val images   : {stats.get('val',   0):,}")
    logger.info(f"  ✓ Test images  : {stats.get('test',  0):,}")

    if stats.get("train", 0) == 0:
        logger.warning("  ⚠ No training images found — using COCO pretrained demo mode")

    # 3. GPU / CPU
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"  ✓ GPU detected : {gpu} ({vram:.1f} GB VRAM)")
    else:
        logger.warning("  ⚠ No GPU found — training on CPU (will be slow)")

    # 4. Output dirs
    for d in ["runs/train", "model/yolov8", "logs"]:
        Path(d).mkdir(parents=True, exist_ok=True)
    logger.info("  ✓ Output directories ready")

    logger.info("=" * 60)
    return True


# ════════════════════════════════════════════════════════════════════════════
#  Build Training Arguments
# ════════════════════════════════════════════════════════════════════════════
def build_train_kwargs(args, cfg: dict) -> dict:
    """Merge CLI args + config YAML into YOLO training kwargs."""
    tc = cfg.get("training", {})

    kwargs = dict(
        data       = args.data,
        epochs     = args.epochs,
        batch      = args.batch,
        imgsz      = args.img,
        lr0        = args.lr0,
        lrf        = tc.get("lrf", 0.01),
        momentum   = tc.get("momentum", 0.937),
        weight_decay = tc.get("weight_decay", 0.0005),
        warmup_epochs = tc.get("warmup_epochs", 3),
        patience   = args.patience,
        optimizer  = tc.get("optimizer", "SGD"),
        device     = args.device or tc.get("device", ""),
        workers    = args.workers,
        project    = args.project,
        name       = args.name,
        exist_ok   = args.exist_ok,
        pretrained = tc.get("pretrained", True),
        verbose    = tc.get("verbose", True),
        seed       = tc.get("seed", 42),
        amp        = not args.no_amp,
        save_period = tc.get("save_period", 10),
        close_mosaic = tc.get("close_mosaic", 10),
        # Augmentation
        augment    = tc.get("augment", True),
        mosaic     = tc.get("mosaic", 1.0),
        mixup      = tc.get("mixup", 0.1),
        copy_paste = tc.get("copy_paste", 0.1),
        fliplr     = tc.get("fliplr", 0.5),
        translate  = tc.get("translate", 0.1),
        scale      = tc.get("scale", 0.5),
        hsv_h      = tc.get("hsv_h", 0.015),
        hsv_s      = tc.get("hsv_s", 0.7),
        hsv_v      = tc.get("hsv_v", 0.4),
    )

    if args.resume:
        kwargs["resume"] = True

    return kwargs


# ════════════════════════════════════════════════════════════════════════════
#  Main Training Loop
# ════════════════════════════════════════════════════════════════════════════
def train(args):
    setup_logging(log_file="logs/training.log")
    cfg = load_config(args.config)

    logger.info("╔══════════════════════════════════════════════╗")
    logger.info("║    🚗 TrafficAI — YOLOv8 Training Pipeline   ║")
    logger.info("╚══════════════════════════════════════════════╝")
    logger.info(f"  Start time : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"  Model      : {args.model}")
    logger.info(f"  Epochs     : {args.epochs}")
    logger.info(f"  Batch size : {args.batch}")
    logger.info(f"  Image size : {args.img}px")

    # Pre-flight
    if not pre_flight_checks(args.data, cfg):
        sys.exit(1)

    # ── Load Model ─────────────────────────────────────────────────────────
    t0 = time.time()
    if args.resume:
        logger.info(f"\n🔄 Resuming from: {args.resume}")
        model = YOLO(args.resume)
    else:
        logger.info(f"\n📦 Loading base model: {args.model}")
        model = YOLO(args.model)

    logger.info(f"  ✓ Model loaded in {time.time()-t0:.1f}s")
    logger.info(f"  ✓ Parameters: {sum(p.numel() for p in model.model.parameters()):,}")

    # ── Build Train Args ────────────────────────────────────────────────────
    train_kwargs = build_train_kwargs(args, cfg)
    logger.info("\n📋 Training Configuration:")
    for k, v in train_kwargs.items():
        logger.info(f"    {k:<18} = {v}")

    # ── Train ───────────────────────────────────────────────────────────────
    logger.info("\n🚀 Starting training...\n")
    t_start = time.time()

    try:
        results = model.train(**train_kwargs)
    except KeyboardInterrupt:
        logger.warning("\n⚠  Training interrupted by user")
        results = None

    elapsed = time.time() - t_start
    logger.info(f"\n⏱  Training completed in {elapsed/3600:.2f}h ({elapsed:.0f}s)")

    # ── Post-Training ───────────────────────────────────────────────────────
    best_pt = Path(args.project) / args.name / "weights" / "best.pt"
    if best_pt.exists():
        dest = Path("model/yolov8/best.pt")
        shutil.copy2(best_pt, dest)
        logger.info(f"✓ Best weights copied to: {dest}")

        # Validation
        logger.info("\n🔬 Running final validation...")
        val_results = model.val(data=args.data, conf=0.45, iou=0.50)
        logger.info(f"  mAP@0.5    : {val_results.box.map50:.4f}")
        logger.info(f"  mAP@0.5:95 : {val_results.box.map:.4f}")
        logger.info(f"  Precision  : {val_results.box.p:.4f}")
        logger.info(f"  Recall     : {val_results.box.r:.4f}")

        log_training_summary(results, elapsed)

        # Optional ONNX export
        if args.export:
            logger.info("\n📤 Exporting to ONNX...")
            export_model(model, format="onnx", imgsz=args.img)

    else:
        logger.warning("⚠  best.pt not found — training may have failed")

    logger.info("\n✅ Pipeline complete.")
    return results


# ════════════════════════════════════════════════════════════════════════════
#  Entry Point
# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    args = parse_args()
    train(args)
