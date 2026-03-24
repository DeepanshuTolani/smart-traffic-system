"""
=====================================================
 TrafficAI — Utility Functions & Helpers
=====================================================
"""

import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
import yaml


# ════════════════════════════════════════════════════════════════════════════
#  Logging Setup
# ════════════════════════════════════════════════════════════════════════════
def setup_logging(
    log_file: str = "logs/trafficai.log",
    level: int = logging.INFO,
) -> None:
    """Configure rich console + file logging."""
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    fmt = "%(asctime)s | %(levelname)-8s | %(name)s — %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(
        level=level,
        format=fmt,
        datefmt=datefmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode="a", encoding="utf-8"),
        ],
    )


# ════════════════════════════════════════════════════════════════════════════
#  Config Loader
# ════════════════════════════════════════════════════════════════════════════
def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load project YAML config."""
    p = Path(config_path)
    if not p.exists():
        logging.warning(f"Config not found: {config_path} — using defaults")
        return {}
    with open(p) as f:
        return yaml.safe_load(f) or {}


# ════════════════════════════════════════════════════════════════════════════
#  Dataset Utilities
# ════════════════════════════════════════════════════════════════════════════
def verify_dataset(data_yaml: str) -> bool:
    """Check dataset YAML + folder structure is valid."""
    logger = logging.getLogger("TrafficAI.Utils")
    p = Path(data_yaml)
    if not p.exists():
        logger.error(f"data.yaml not found: {data_yaml}")
        return False

    with open(p) as f:
        cfg = yaml.safe_load(f)

    root = Path(cfg.get("path", "."))
    for split in ["train", "val"]:
        img_dir = root / cfg.get(split, f"images/{split}")
        if not img_dir.exists():
            logger.warning(f"  Missing {split} images dir: {img_dir}")
    return True


def count_dataset_images(data_yaml: str) -> Dict[str, int]:
    """Count images per split from data.yaml."""
    try:
        with open(data_yaml) as f:
            cfg = yaml.safe_load(f)
        root = Path(cfg.get("path", "."))
        counts = {}
        for split in ["train", "val", "test"]:
            d = root / cfg.get(split, f"images/{split}")
            if d.exists():
                counts[split] = sum(
                    1 for p in d.rglob("*")
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
                )
            else:
                counts[split] = 0
        return counts
    except Exception:
        return {"train": 0, "val": 0, "test": 0}


def compute_class_weights(label_dir: str, nc: int) -> List[float]:
    """
    Compute inverse-frequency class weights for imbalanced datasets.
    Returns a list of weights per class index.
    """
    label_dir = Path(label_dir)
    counts = defaultdict(int)
    for lf in label_dir.rglob("*.txt"):
        for line in lf.read_text().strip().splitlines():
            parts = line.split()
            if parts:
                counts[int(parts[0])] += 1

    total = sum(counts.values()) or 1
    weights = []
    for i in range(nc):
        c = counts.get(i, 1)
        weights.append(round(total / (nc * c), 4))
    return weights


# ════════════════════════════════════════════════════════════════════════════
#  Visualization Utilities
# ════════════════════════════════════════════════════════════════════════════

# Colour palette for up to 80 classes (BGR)
_PALETTE = [
    (0, 229, 255), (255, 196, 0), (162, 89, 255), (255, 61, 113),
    (0, 230, 118), (255, 255, 255), (255, 140, 0), (220, 20, 60),
    (0, 191, 255), (50, 205, 50), (255, 69, 0), (255, 215, 0),
    (148, 0, 211), (0, 255, 127), (30, 144, 255), (255, 20, 147),
]


def get_color(class_id: int, custom: Optional[Dict] = None) -> Tuple[int, int, int]:
    if custom and class_id in custom:
        return custom[class_id]
    return _PALETTE[class_id % len(_PALETTE)]


def draw_detections(
    img: np.ndarray,
    detections: List[dict],
    class_colors: Optional[Dict] = None,
    line_thickness: int = 2,
    hide_labels: bool = False,
    hide_conf: bool = False,
) -> np.ndarray:
    """Draw bounding boxes + labels on an image."""
    for det in detections:
        b      = det["bbox"]
        cls_id = det["class_id"]
        name   = det["class_name"]
        conf   = det["confidence"]
        color  = get_color(cls_id, class_colors)

        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])

        # Bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, line_thickness)

        # Corner accents (makes it look sharper)
        corner_len = max(8, (x2 - x1) // 10)
        _draw_corner_accents(img, x1, y1, x2, y2, color, corner_len, line_thickness + 1)

        if not hide_labels:
            label = name if hide_conf else f"{name} {conf:.2f}"
            _put_label(img, label, x1, y1, color)

    return img


def _draw_corner_accents(img, x1, y1, x2, y2, color, length, thickness):
    """Draw L-shaped corner accents on a bounding box."""
    for (sx, sy, dx, dy) in [
        (x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)
    ]:
        cv2.line(img, (sx, sy), (sx + dx * length, sy), color, thickness)
        cv2.line(img, (sx, sy), (sx, sy + dy * length), color, thickness)


def _put_label(img: np.ndarray, text: str, x: int, y: int, color: Tuple) -> None:
    """Draw a filled label rectangle + text above a bounding box."""
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thick      = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thick)
    pad = 4
    bg_x1, bg_y1 = x, max(0, y - th - 2 * pad)
    bg_x2, bg_y2 = x + tw + 2 * pad, y

    # Semi-transparent background
    overlay = img.copy()
    cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

    cv2.putText(
        img, text,
        (x + pad, max(0, y - pad)),
        font, font_scale,
        (0, 0, 0),  # black text
        thick, cv2.LINE_AA,
    )


def annotate_frame(
    img: np.ndarray,
    class_counts: Dict[str, int],
    latency_ms: float,
    total: int,
) -> np.ndarray:
    """Overlay a HUD with detection stats in the top-left corner."""
    h, w = img.shape[:2]
    lines = [
        f"TrafficAI | {latency_ms:.1f}ms | {1000/max(latency_ms,1):.1f} FPS",
        f"Total: {total}",
        *[f"  {k}: {v}" for k, v in class_counts.items()],
    ]
    overlay = img.copy()
    pad = 8
    line_h = 22
    box_h = len(lines) * line_h + 2 * pad
    cv2.rectangle(overlay, (0, 0), (260, box_h), (10, 14, 26), -1)
    cv2.addWeighted(overlay, 0.80, img, 0.20, 0, img)

    for i, line in enumerate(lines):
        col = (0, 229, 255) if i == 0 else (200, 210, 230)
        cv2.putText(img, line, (pad, pad + (i + 1) * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

    # Timestamp
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(img, ts, (w - 200, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 90, 110), 1, cv2.LINE_AA)
    return img


# ════════════════════════════════════════════════════════════════════════════
#  Traffic Counter
# ════════════════════════════════════════════════════════════════════════════
class TrafficCounter:
    """
    Count vehicles crossing a horizontal virtual counting line.
    Uses centroid tracking across frames.
    """

    def __init__(self, line_y: int, tolerance: int = 15):
        self.line_y    = line_y
        self.tolerance = tolerance
        self.counts    = defaultdict(int)
        self._prev_cy  = {}  # track_id → prev_cy
        self._next_id  = 0

    def update(self, detections: List[dict]) -> Dict[str, int]:
        """Call each frame with current detections. Returns cumulative counts."""
        for det in detections:
            cx = det["bbox"].get("cx", 0)
            cy = det["bbox"].get("cy", 0)
            name = det["class_name"]

            # Simple centroid ID assignment (nearest previous centroid)
            matched_id = self._match_or_create(cx, cy)
            prev_cy = self._prev_cy.get(matched_id)

            # Crossed the line?
            if prev_cy is not None:
                if (prev_cy < self.line_y <= cy) or (prev_cy > self.line_y >= cy):
                    self.counts[name] += 1

            self._prev_cy[matched_id] = cy

        return dict(self.counts)

    def _match_or_create(self, cx: float, cy: float) -> int:
        best_id, best_dist = None, float("inf")
        for tid, pcy in self._prev_cy.items():
            d = abs(cy - pcy)
            if d < best_dist and d < 80:
                best_id, best_dist = tid, d
        if best_id is None:
            best_id = self._next_id
            self._next_id += 1
        return best_id

    def draw_line(self, img: np.ndarray) -> np.ndarray:
        """Draw the counting line on the frame."""
        h, w = img.shape[:2]
        cv2.line(img, (0, self.line_y), (w, self.line_y), (0, 229, 255), 2)
        cv2.putText(img, "COUNTING LINE", (10, self.line_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 229, 255), 1)
        return img

    def draw_counts(self, img: np.ndarray, counts: Dict[str, int]) -> np.ndarray:
        """Draw running vehicle counts in top-right corner."""
        h, w = img.shape[:2]
        y = 30
        cv2.putText(img, "COUNTS", (w - 130, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        y += 25
        for name, cnt in counts.items():
            cv2.putText(img, f"{name}: {cnt}", (w - 130, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 229, 255), 1)
            y += 20
        return img


# ════════════════════════════════════════════════════════════════════════════
#  Speed Estimation
# ════════════════════════════════════════════════════════════════════════════
def compute_speed_estimate(
    bbox_prev: dict,
    bbox_curr: dict,
    fps: float,
    pixels_per_meter: float = 10.0,
) -> float:
    """
    Rough speed estimate from two consecutive bounding boxes.
    Returns speed in km/h.
    """
    dx = bbox_curr["cx"] - bbox_prev["cx"]
    dy = bbox_curr["cy"] - bbox_prev["cy"]
    pixel_dist = (dx ** 2 + dy ** 2) ** 0.5
    meters = pixel_dist / pixels_per_meter
    speed_ms = meters * fps
    return round(speed_ms * 3.6, 1)


# ════════════════════════════════════════════════════════════════════════════
#  NMS Post-processing (manual, for custom pipelines)
# ════════════════════════════════════════════════════════════════════════════
def nms_postprocess(
    detections: List[dict],
    iou_threshold: float = 0.50,
) -> List[dict]:
    """Apply NMS to a list of detection dicts."""
    if not detections:
        return detections

    boxes = np.array([[
        d["bbox"]["x1"], d["bbox"]["y1"],
        d["bbox"]["x2"], d["bbox"]["y2"],
        d["confidence"],
    ] for d in detections])

    x1, y1, x2, y2, scores = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w   = np.maximum(0, xx2 - xx1)
        h   = np.maximum(0, yy2 - yy1)
        iou = w * h / np.maximum(areas[i] + areas[order[1:]] - w * h, 1e-6)
        order = order[np.where(iou <= iou_threshold)[0] + 1]

    return [detections[i] for i in keep]


# ════════════════════════════════════════════════════════════════════════════
#  Model Export
# ════════════════════════════════════════════════════════════════════════════
def export_model(model, format: str = "onnx", imgsz: int = 640) -> None:
    """Export a YOLO model to ONNX / TorchScript / TFLite."""
    logger = logging.getLogger("TrafficAI.Utils")
    logger.info(f"  Exporting to {format.upper()}...")
    try:
        model.export(format=format, imgsz=imgsz, simplify=True)
        logger.info(f"  ✓ Export complete")
    except Exception as e:
        logger.error(f"  ✗ Export failed: {e}")


# ════════════════════════════════════════════════════════════════════════════
#  Training Summary
# ════════════════════════════════════════════════════════════════════════════
def log_training_summary(results: Any, elapsed_sec: float) -> None:
    """Log a final training summary to console."""
    logger = logging.getLogger("TrafficAI.Train")
    logger.info("\n" + "=" * 60)
    logger.info("  🏁 TRAINING SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Total time    : {elapsed_sec/3600:.2f}h ({elapsed_sec:.0f}s)")

    if results is not None and hasattr(results, "results_dict"):
        rd = results.results_dict
        metrics = {
            "mAP@0.5"        : rd.get("metrics/mAP50(B)", "—"),
            "mAP@0.5:0.95"   : rd.get("metrics/mAP50-95(B)", "—"),
            "Precision"      : rd.get("metrics/precision(B)", "—"),
            "Recall"         : rd.get("metrics/recall(B)", "—"),
            "Box Loss (train)": rd.get("train/box_loss", "—"),
            "Cls Loss (train)": rd.get("train/cls_loss", "—"),
        }
        for k, v in metrics.items():
            if isinstance(v, float):
                logger.info(f"  {k:<24} : {v:.4f}")
            else:
                logger.info(f"  {k:<24} : {v}")

    logger.info("=" * 60)


# ════════════════════════════════════════════════════════════════════════════
#  Image Preprocessing
# ════════════════════════════════════════════════════════════════════════════
def preprocess_image(img: np.ndarray, size: int = 640) -> np.ndarray:
    """Resize with letterboxing, normalize to float32 [0,1]."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = int(h * scale), int(w * scale)
    img_resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_y = (size - nh) // 2
    pad_x = (size - nw) // 2
    canvas[pad_y:pad_y+nh, pad_x:pad_x+nw] = img_resized
    return canvas.astype(np.float32) / 255.0


def postprocess_image(img_rgb: np.ndarray) -> np.ndarray:
    """Convert from RGB float to BGR uint8 for OpenCV display."""
    return cv2.cvtColor((img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
