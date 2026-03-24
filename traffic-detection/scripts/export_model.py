"""
=====================================================
 TrafficAI — Model Export Script
 Export YOLOv8 to ONNX, TensorRT, TFLite, CoreML
=====================================================
 Usage:
   python scripts/export_model.py --format onnx
   python scripts/export_model.py --format tensorrt --half
   python scripts/export_model.py --format tflite --int8
   python scripts/export_model.py --all
=====================================================
"""

import argparse
import logging
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.utils import setup_logging

logger = logging.getLogger("TrafficAI.Export")

FORMATS = {
    "onnx":      "ONNX — cross-platform inference",
    "torchscript": "TorchScript — PyTorch mobile",
    "tensorrt":  "TensorRT — NVIDIA GPU optimised",
    "coreml":    "CoreML — Apple Silicon / iOS",
    "tflite":    "TFLite — mobile / edge devices",
    "openvino":  "OpenVINO — Intel CPU/VPU",
    "paddle":    "PaddlePaddle",
}


def parse_args():
    p = argparse.ArgumentParser(description="Export TrafficAI YOLOv8 model")
    p.add_argument("--weights", default="model/yolov8/best.pt")
    p.add_argument("--format",  default="onnx", choices=list(FORMATS.keys()))
    p.add_argument("--imgsz",   type=int, default=640)
    p.add_argument("--half",    action="store_true", help="FP16 quantization")
    p.add_argument("--int8",    action="store_true", help="INT8 quantization")
    p.add_argument("--dynamic", action="store_true", help="Dynamic batch size (ONNX)")
    p.add_argument("--simplify",action="store_true", default=True,
                   help="Simplify ONNX graph")
    p.add_argument("--batch",   type=int, default=1)
    p.add_argument("--all",     action="store_true",
                   help="Export to all formats")
    return p.parse_args()


def export(weights: str, fmt: str, args):
    logger.info(f"  Exporting {weights} → {fmt.upper()} ({FORMATS.get(fmt, '')})")
    try:
        model = YOLO(weights)
        path = model.export(
            format  = fmt,
            imgsz   = args.imgsz,
            half    = args.half,
            int8    = args.int8,
            dynamic = args.dynamic,
            simplify= args.simplify,
            batch   = args.batch,
        )
        logger.info(f"  ✓ Exported to: {path}")
        return True
    except Exception as e:
        logger.error(f"  ✗ Export failed [{fmt}]: {e}")
        return False


def main():
    args = parse_args()
    setup_logging()

    logger.info("╔══════════════════════════════════════════════╗")
    logger.info("║   📤 TrafficAI — Model Export                ║")
    logger.info("╚══════════════════════════════════════════════╝")

    if not Path(args.weights).exists():
        logger.error(f"Weights not found: {args.weights}")
        sys.exit(1)

    if args.all:
        ok, fail = 0, 0
        for fmt in FORMATS:
            success = export(args.weights, fmt, args)
            (ok if success else fail) + 1
        logger.info(f"\n  Exported: {ok} ok, {fail} failed")
    else:
        export(args.weights, args.format, args)

    logger.info("\n✅ Export complete.")


if __name__ == "__main__":
    main()
