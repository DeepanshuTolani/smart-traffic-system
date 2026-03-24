"""
=====================================================
 TrafficAI — Model Evaluation & Benchmarking Script
=====================================================
 Usage:
   python scripts/evaluate.py
   python scripts/evaluate.py --weights model/yolov8/best.pt
   python scripts/evaluate.py --weights best.pt --split test
   python scripts/evaluate.py --benchmark --n-runs 100
=====================================================
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.utils import setup_logging

logger = logging.getLogger("TrafficAI.Eval")


def parse_args():
    p = argparse.ArgumentParser(description="TrafficAI Model Evaluation")
    p.add_argument("--weights",   default="model/yolov8/best.pt")
    p.add_argument("--data",      default="data/data.yaml")
    p.add_argument("--split",     default="val", choices=["train","val","test"])
    p.add_argument("--conf",      type=float, default=0.45)
    p.add_argument("--iou",       type=float, default=0.50)
    p.add_argument("--imgsz",     type=int,   default=640)
    p.add_argument("--device",    default="")
    p.add_argument("--benchmark", action="store_true",
                   help="Run latency benchmark")
    p.add_argument("--n-runs",    type=int, default=50,
                   help="Number of benchmark runs")
    p.add_argument("--export-report", action="store_true",
                   help="Export evaluation report to JSON")
    return p.parse_args()


def run_validation(model, args) -> dict:
    """Run standard YOLOv8 validation."""
    logger.info(f"Running validation on split: {args.split}")
    results = model.val(
        data   = args.data,
        split  = args.split,
        conf   = args.conf,
        iou    = args.iou,
        imgsz  = args.imgsz,
        device = args.device,
        verbose= True,
    )

    metrics = {
        "mAP50":       round(results.box.map50, 4),
        "mAP50_95":    round(results.box.map,   4),
        "precision":   round(results.box.p,     4),
        "recall":      round(results.box.r,     4),
        "f1":          round(2 * results.box.p * results.box.r /
                             max(results.box.p + results.box.r, 1e-6), 4),
        "per_class_ap": {},
    }

    # Per-class AP (if available)
    if hasattr(results.box, "ap_class_index"):
        class_names = ["car","truck","bus","motorcycle","bicycle",
                       "person","traffic_light","stop_sign"]
        for i, cls_idx in enumerate(results.box.ap_class_index):
            if i < len(results.box.ap50):
                name = class_names[cls_idx] if cls_idx < len(class_names) else str(cls_idx)
                metrics["per_class_ap"][name] = round(float(results.box.ap50[i]), 4)

    return metrics


def run_benchmark(model, args) -> dict:
    """Measure inference latency and throughput."""
    import numpy as np as np_local
    logger.info(f"Running benchmark: {args.n_runs} runs @ {args.imgsz}px")

    # Warmup
    dummy = np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8)
    for _ in range(5):
        model.predict(dummy, verbose=False)

    latencies = []
    for i in range(args.n_runs):
        t0 = time.perf_counter()
        model.predict(dummy, conf=args.conf, imgsz=args.imgsz, verbose=False)
        latencies.append((time.perf_counter() - t0) * 1000)

    lats = np.array(latencies)
    bench = {
        "n_runs":       args.n_runs,
        "imgsz":        args.imgsz,
        "mean_ms":      round(float(lats.mean()), 2),
        "median_ms":    round(float(np.median(lats)), 2),
        "p95_ms":       round(float(np.percentile(lats, 95)), 2),
        "p99_ms":       round(float(np.percentile(lats, 99)), 2),
        "min_ms":       round(float(lats.min()), 2),
        "max_ms":       round(float(lats.max()), 2),
        "fps_mean":     round(1000 / lats.mean(), 1),
        "fps_p95":      round(1000 / np.percentile(lats, 95), 1),
    }

    logger.info(f"  Mean latency : {bench['mean_ms']} ms")
    logger.info(f"  P95 latency  : {bench['p95_ms']} ms")
    logger.info(f"  Mean FPS     : {bench['fps_mean']}")
    return bench


def print_report(metrics: dict, bench: dict = None):
    logger.info("\n" + "═" * 55)
    logger.info("  📊 EVALUATION REPORT — TrafficAI YOLOv8")
    logger.info("═" * 55)
    logger.info(f"  mAP@0.5        : {metrics.get('mAP50', '—')}")
    logger.info(f"  mAP@0.5:0.95   : {metrics.get('mAP50_95', '—')}")
    logger.info(f"  Precision      : {metrics.get('precision', '—')}")
    logger.info(f"  Recall         : {metrics.get('recall', '—')}")
    logger.info(f"  F1 Score       : {metrics.get('f1', '—')}")

    if metrics.get("per_class_ap"):
        logger.info("\n  Per-Class AP@0.5:")
        for cls, ap in sorted(metrics["per_class_ap"].items(),
                              key=lambda x: x[1], reverse=True):
            bar = "█" * int(ap * 30)
            logger.info(f"    {cls:<16}: {ap:.4f}  {bar}")

    if bench:
        logger.info(f"\n  Benchmark ({bench['n_runs']} runs @ {bench['imgsz']}px):")
        logger.info(f"    Mean latency : {bench['mean_ms']} ms")
        logger.info(f"    P95  latency : {bench['p95_ms']} ms")
        logger.info(f"    Mean FPS     : {bench['fps_mean']}")
    logger.info("═" * 55)


def main():
    args = parse_args()
    setup_logging()

    logger.info("╔══════════════════════════════════════════════╗")
    logger.info("║   📊 TrafficAI — Model Evaluation            ║")
    logger.info("╚══════════════════════════════════════════════╝")
    logger.info(f"  Weights: {args.weights}")

    if not Path(args.weights).exists():
        logger.error(f"Weights not found: {args.weights}")
        logger.info("  → Train first: python src/train.py")
        sys.exit(1)

    model = YOLO(args.weights)

    metrics = {}
    bench   = {}

    if Path(args.data).exists():
        metrics = run_validation(model, args)
    else:
        logger.warning(f"  data.yaml not found: {args.data} — skipping validation")

    if args.benchmark:
        bench = run_benchmark(model, args)

    print_report(metrics, bench if args.benchmark else None)

    if args.export_report:
        import json
        from datetime import datetime
        report = {
            "timestamp": datetime.utcnow().isoformat(),
            "weights":   args.weights,
            "split":     args.split,
            "metrics":   metrics,
            "benchmark": bench,
        }
        out = Path("runs/eval_report.json")
        out.parent.mkdir(exist_ok=True)
        with open(out, "w") as f:
            json.dump(report, f, indent=2)
        logger.info(f"\n  ✓ Report saved: {out}")

    logger.info("\n✅ Evaluation complete.")


if __name__ == "__main__":
    main()
