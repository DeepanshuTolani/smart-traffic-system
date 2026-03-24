"""
=====================================================
 TrafficAI — YOLOv8 Inference & Detection Script
 Supports: images, videos, webcam, batch folders
=====================================================
 Usage:
   python src/detect.py --source data/images/test/img.jpg
   python src/detect.py --source data/images/test/
   python src/detect.py --source video.mp4 --save-video
   python src/detect.py --source 0        # webcam
   python src/detect.py --source data/images/test/ --count-traffic
=====================================================
"""

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# ─── Path Setup ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import (
    setup_logging,
    load_config,
    draw_detections,
    annotate_frame,
    TrafficCounter,
    compute_speed_estimate,
    nms_postprocess,
)

logger = logging.getLogger("TrafficAI.Detect")

# ─── Class Info ─────────────────────────────────────────────────────────────
CLASS_NAMES = {
    0: "car",
    1: "truck",
    2: "bus",
    3: "motorcycle",
    4: "bicycle",
    5: "person",
    6: "traffic_light",
    7: "stop_sign",
}

CLASS_COLORS = {
    0: (0,  229, 255),   # car        — cyan
    1: (255, 196,   0),  # truck      — yellow
    2: (162,  89, 255),  # bus        — purple
    3: (255,  61, 113),  # motorcycle — red
    4: (0,   230, 118),  # bicycle    — green
    5: (255, 255, 255),  # person     — white
    6: (255, 140,   0),  # traffic_light — orange
    7: (220,  20,  60),  # stop_sign  — crimson
}


# ════════════════════════════════════════════════════════════════════════════
#  Argument Parser
# ════════════════════════════════════════════════════════════════════════════
def parse_args():
    parser = argparse.ArgumentParser(
        description="🚗 TrafficAI — YOLOv8 Vehicle Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--weights",    type=str, default="model/yolov8/best.pt")
    parser.add_argument("--source",     type=str, default="data/images/test",
                        help="Image / video / folder / webcam index (0)")
    parser.add_argument("--conf",       type=float, default=0.45)
    parser.add_argument("--iou",        type=float, default=0.50)
    parser.add_argument("--img",        type=int,   default=640)
    parser.add_argument("--device",     type=str,   default="")
    parser.add_argument("--output",     type=str,   default="runs/detect")
    parser.add_argument("--save-img",   action="store_true", default=True)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--save-json",  action="store_true")
    parser.add_argument("--save-crops", action="store_true")
    parser.add_argument("--count-traffic", action="store_true",
                        help="Enable vehicle counting across a virtual line")
    parser.add_argument("--half",       action="store_true",  help="FP16 inference")
    parser.add_argument("--show",       action="store_true",  help="Display window")
    parser.add_argument("--classes",    nargs="+", type=int,  help="Filter class ids")
    parser.add_argument("--hide-conf",  action="store_true")
    parser.add_argument("--hide-labels",action="store_true")
    parser.add_argument("--line-thick", type=int, default=2)
    return parser.parse_args()


# ════════════════════════════════════════════════════════════════════════════
#  Single Image Detection
# ════════════════════════════════════════════════════════════════════════════
def detect_image(model: YOLO, source: str, args) -> dict:
    """Run detection on a single image and return structured results."""
    img = cv2.imread(source)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {source}")

    h, w = img.shape[:2]
    t0 = time.perf_counter()

    results = model.predict(
        source    = source,
        conf      = args.conf,
        iou       = args.iou,
        imgsz     = args.img,
        device    = args.device,
        classes   = args.classes,
        half      = args.half,
        verbose   = False,
    )

    latency_ms = (time.perf_counter() - t0) * 1000
    result = results[0]
    boxes  = result.boxes

    detections = []
    counts = defaultdict(int)

    for box in boxes:
        cls_id  = int(box.cls[0])
        conf_v  = float(box.conf[0])
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        name    = CLASS_NAMES.get(cls_id, f"class_{cls_id}")

        counts[name] += 1
        detections.append({
            "class_id"   : cls_id,
            "class_name" : name,
            "confidence" : round(conf_v, 4),
            "bbox"       : {
                "x1": round(x1), "y1": round(y1),
                "x2": round(x2), "y2": round(y2),
                "width":  round(x2 - x1),
                "height": round(y2 - y1),
                "cx": round((x1 + x2) / 2),
                "cy": round((y1 + y2) / 2),
            },
            "normalized_bbox": {
                "x1": round(x1/w, 4), "y1": round(y1/h, 4),
                "x2": round(x2/w, 4), "y2": round(y2/h, 4),
            },
        })

    # Draw annotated image
    annotated = draw_detections(
        img.copy(), detections,
        CLASS_COLORS, args.line_thick,
        hide_labels=args.hide_labels,
        hide_conf=args.hide_conf,
    )

    # Overlay stats
    annotated = annotate_frame(
        annotated, counts, latency_ms,
        total=len(detections)
    )

    structured = {
        "source"      : source,
        "image_size"  : {"width": w, "height": h},
        "total_detections": len(detections),
        "latency_ms"  : round(latency_ms, 2),
        "fps"         : round(1000 / latency_ms, 1) if latency_ms > 0 else 0,
        "class_counts": dict(counts),
        "detections"  : detections,
    }

    return structured, annotated


# ════════════════════════════════════════════════════════════════════════════
#  Video Detection
# ════════════════════════════════════════════════════════════════════════════
def detect_video(model: YOLO, source: str, args, out_dir: Path):
    """
    Run detection on a video file or webcam stream.
    Supports vehicle counting across a configurable virtual line.
    """
    is_webcam = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_webcam else source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")

    W  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    logger.info(f"  Video: {W}×{H} @ {fps_in:.1f} FPS — {total_frames} frames")

    # Output writer
    writer = None
    if args.save_video:
        out_path = out_dir / (Path(source).stem + "_detected.mp4")
        fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
        writer   = cv2.VideoWriter(str(out_path), fourcc, fps_in, (W, H))

    # Virtual counting line (horizontal, at 60% height)
    counter = TrafficCounter(line_y=int(H * 0.60))

    frame_idx  = 0
    total_vehicles = defaultdict(int)
    fps_list   = []

    logger.info("  🎬 Processing video frames...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        results = model.predict(
            source  = frame,
            conf    = args.conf,
            iou     = args.iou,
            imgsz   = args.img,
            device  = args.device,
            classes = args.classes,
            half    = args.half,
            verbose = False,
            stream  = True,
        )

        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf_v = float(box.conf[0])
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
                detections.append({
                    "class_id": cls_id,
                    "class_name": name,
                    "confidence": conf_v,
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                             "cx": (x1+x2)/2, "cy": (y1+y2)/2},
                })
                total_vehicles[name] += 1

        lat_ms = (time.perf_counter() - t0) * 1000
        fps_cur = 1000 / lat_ms if lat_ms > 0 else 0
        fps_list.append(fps_cur)

        # Draw
        annotated = draw_detections(frame.copy(), detections, CLASS_COLORS, args.line_thick)

        # Vehicle counting overlay
        if args.count_traffic:
            counts_today = counter.update(detections)
            annotated = counter.draw_line(annotated)
            annotated = counter.draw_counts(annotated, counts_today)

        # FPS overlay
        cv2.putText(annotated, f"FPS: {fps_cur:.1f}", (W-120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 229, 255), 2)
        cv2.putText(annotated, f"Frame: {frame_idx}", (10, H-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        if writer:
            writer.write(annotated)
        if args.show:
            cv2.imshow("TrafficAI Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1
        if frame_idx % 100 == 0:
            logger.info(f"  Frame {frame_idx}/{total_frames} | FPS: {fps_cur:.1f}")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    avg_fps = sum(fps_list) / len(fps_list) if fps_list else 0
    logger.info(f"\n  ✓ Video complete: {frame_idx} frames @ avg {avg_fps:.1f} FPS")
    logger.info(f"  Vehicle counts: {dict(total_vehicles)}")

    return {"total_frames": frame_idx, "avg_fps": avg_fps, "vehicle_counts": dict(total_vehicles)}


# ════════════════════════════════════════════════════════════════════════════
#  Batch Folder Detection
# ════════════════════════════════════════════════════════════════════════════
def detect_folder(model: YOLO, folder: str, args, out_dir: Path):
    """Run detection on all images in a folder."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    img_paths = [p for p in Path(folder).rglob("*") if p.suffix.lower() in exts]

    if not img_paths:
        logger.warning(f"  No images found in {folder}")
        return {}

    logger.info(f"  📂 Processing {len(img_paths)} images from {folder}")
    all_results = []
    t_all = time.time()

    for i, img_path in enumerate(img_paths, 1):
        try:
            result_dict, annotated = detect_image(model, str(img_path), args)
            all_results.append(result_dict)

            if args.save_img:
                out_file = out_dir / img_path.name
                cv2.imwrite(str(out_file), annotated)

            if args.save_crops:
                _save_crops(annotated, result_dict["detections"], out_dir, img_path.stem)

            if i % 10 == 0 or i == len(img_paths):
                elapsed = time.time() - t_all
                logger.info(f"  [{i:4d}/{len(img_paths)}] {img_path.name} | "
                            f"{result_dict['total_detections']} dets | "
                            f"{elapsed:.1f}s elapsed")
        except Exception as exc:
            logger.error(f"  ✗ Failed on {img_path.name}: {exc}")
            continue

    # Aggregate stats
    total_dets = sum(r["total_detections"] for r in all_results)
    all_counts = defaultdict(int)
    for r in all_results:
        for cls, cnt in r["class_counts"].items():
            all_counts[cls] += cnt

    summary = {
        "images_processed": len(all_results),
        "total_detections": total_dets,
        "avg_detections_per_image": round(total_dets / max(1, len(all_results)), 2),
        "total_class_counts": dict(all_counts),
        "avg_latency_ms": round(
            sum(r["latency_ms"] for r in all_results) / max(1, len(all_results)), 2
        ),
    }

    if args.save_json:
        json_out = out_dir / "batch_results.json"
        with open(json_out, "w") as f:
            json.dump({"summary": summary, "per_image": all_results}, f, indent=2)
        logger.info(f"  ✓ Results saved to: {json_out}")

    return summary


# ════════════════════════════════════════════════════════════════════════════
#  Helpers
# ════════════════════════════════════════════════════════════════════════════
def _save_crops(img, detections, out_dir, stem):
    crops_dir = out_dir / "crops" / stem
    crops_dir.mkdir(parents=True, exist_ok=True)
    for i, det in enumerate(detections):
        b = det["bbox"]
        crop = img[int(b["y1"]):int(b["y2"]), int(b["x1"]):int(b["x2"])]
        if crop.size > 0:
            cv2.imwrite(str(crops_dir / f"{det['class_name']}_{i}.jpg"), crop)


# ════════════════════════════════════════════════════════════════════════════
#  Main Entry
# ════════════════════════════════════════════════════════════════════════════
def main():
    args = parse_args()
    setup_logging()

    logger.info("╔══════════════════════════════════════════════╗")
    logger.info("║    🚗 TrafficAI — YOLOv8 Vehicle Detector    ║")
    logger.info("╚══════════════════════════════════════════════╝")
    logger.info(f"  Weights : {args.weights}")
    logger.info(f"  Source  : {args.source}")
    logger.info(f"  Conf    : {args.conf}")
    logger.info(f"  IOU     : {args.iou}")

    # Load model
    model = YOLO(args.weights)
    logger.info(f"  ✓ Model loaded: {args.weights}")

    # Output dir
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    src = args.source
    src_path = Path(src)

    # Route to correct mode
    if src.isdigit() or src.endswith((".mp4", ".avi", ".mov", ".mkv")):
        logger.info("\n🎬 VIDEO/WEBCAM MODE")
        detect_video(model, src, args, out_dir)

    elif src_path.is_dir():
        logger.info("\n📂 BATCH FOLDER MODE")
        summary = detect_folder(model, src, args, out_dir)
        logger.info("\n📊 Batch Summary:")
        for k, v in summary.items():
            logger.info(f"   {k}: {v}")

    elif src_path.is_file():
        logger.info("\n🖼  IMAGE MODE")
        result, annotated = detect_image(model, src, args)
        logger.info(f"  Detections: {result['total_detections']}")
        logger.info(f"  Latency   : {result['latency_ms']} ms")
        logger.info(f"  Classes   : {result['class_counts']}")

        out_file = out_dir / src_path.name
        if args.save_img:
            cv2.imwrite(str(out_file), annotated)
            logger.info(f"  ✓ Saved to: {out_file}")
        if args.save_json:
            json_out = out_dir / (src_path.stem + ".json")
            with open(json_out, "w") as f:
                json.dump(result, f, indent=2)
            logger.info(f"  ✓ JSON saved: {json_out}")
        if args.show:
            cv2.imshow("TrafficAI", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    else:
        logger.error(f"  ✗ Source not found: {src}")
        sys.exit(1)

    logger.info("\n✅ Detection complete.")


if __name__ == "__main__":
    main()
