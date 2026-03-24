"""
TrafficAI — FastAPI Backend
Serves the YOLOv8 detection API + static frontend files.

Start:
    uvicorn app.app:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    GET  /                 → serves templates/index.html
    GET  /dashboard.html   → serves templates/dashboard.html
    GET  /health           → model + uptime status
    GET  /model/info       → architecture metadata
    GET  /classes          → supported class list
    POST /predict/image    → single image detection
    POST /predict/batch    → batch detection (max 20)
    GET  /stats            → usage statistics
    GET  /docs             → Swagger UI
"""

import logging
import os
import time
import uuid
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi.templating import Jinja2Templates
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from ultralytics import YOLO

# ─── Import Traffic Light Manager ─────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.traffic_light_manager import TrafficLightManager, LightState

# ─── Environment ─────────────────────────────────────────────────────────────
load_dotenv()
MODEL_PATH  = os.getenv("MODEL_PATH",   "model/yolov8/best.pt")
UPLOAD_DIR  = Path(os.getenv("UPLOAD_DIR",  "app/uploads"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "app/results"))
PORT        = int(os.getenv("PORT", 8000))

# ── Resolve templates dir relative to THIS file so it always works ────────────
BASE_DIR     = Path(__file__).resolve().parent.parent   # traffic-detection/
TEMPLATE_DIR = BASE_DIR / "templates"                   # traffic-detection/templates/

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger("TrafficAI")

# ─── Classes ──────────────────────────────────────────────────────────────────
CLASS_NAMES = {
    0: "car", 1: "truck", 2: "bus", 3: "motorcycle",
    4: "bicycle", 5: "person", 6: "traffic_light", 7: "stop_sign",
}

# ─── Global State ─────────────────────────────────────────────────────────────
_model: Optional[YOLO] = None
_traffic_manager: Optional[TrafficLightManager] = None
_stats: Dict = {
    "total_requests": 0,
    "total_detections": 0,
    "total_images": 0,
    "start_time": datetime.utcnow().isoformat(),
    "class_counts": defaultdict(int),
    "latencies_ms": [],
}


# ════════════════════════════════════════════════════════════════════════════
#  FastAPI App
# ════════════════════════════════════════════════════════════════════════════
app = FastAPI(
    title="TrafficAI — YOLOv8 Vehicle Detection API",
    description=(
        "Real-time traffic vehicle detection. "
        "Detects cars, trucks, buses, motorcycles, bicycles, "
        "persons, traffic lights and stop signs."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount results as static files
app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")

# Jinja2 templates
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))


# ════════════════════════════════════════════════════════════════════════════
#  Schemas
# ════════════════════════════════════════════════════════════════════════════
class BBox(BaseModel):
    x1: float; y1: float; x2: float; y2: float
    width: float; height: float; cx: float; cy: float

class Detection(BaseModel):
    class_id:   int
    class_name: str
    confidence: float = Field(..., ge=0, le=1)
    bbox:       BBox

class PredictResponse(BaseModel):
    request_id:          str
    filename:            str
    image_size:          Dict[str, int]
    total_detections:    int
    latency_ms:          float
    fps:                 float
    class_counts:        Dict[str, int]
    detections:          List[Detection]
    annotated_image_url: Optional[str] = None
    timestamp:           str

class HealthResponse(BaseModel):
    status: str; model_loaded: bool; uptime_sec: float; timestamp: str

class StatsResponse(BaseModel):
    total_requests: int; total_images: int; total_detections: int
    avg_latency_ms: float; class_counts: Dict[str, int]
    uptime_sec: float; start_time: str

class TrafficAnalysisRequest(BaseModel):
    detections: List[Detection]
    image_width: int
    image_height: int

class TrafficStatusResponse(BaseModel):
    light_state: str
    remaining_seconds: float
    elapsed_seconds: float
    traffic_vehicles: int
    traffic_density: float
    congestion_level: str
    recommendations: Dict


# ════════════════════════════════════════════════════════════════════════════
#  Startup
# ════════════════════════════════════════════════════════════════════════════
@app.on_event("startup")
async def startup():
    global _model, _traffic_manager
    logger.info("╔══════════════════════════════════════╗")
    logger.info("║    TrafficAI — YOLOv8 API Startup    ║")
    logger.info("╚══════════════════════════════════════╝")

    mp = Path(MODEL_PATH)
    if mp.exists():
        try:
            _model = YOLO(str(mp))
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            _model.predict(dummy, verbose=False)
            logger.info(f"  ✓ Model loaded + warmed up: {MODEL_PATH}")
        except Exception as e:
            logger.error(f"  ✗ Model load failed: {e}")
            _model = None
    else:
        logger.warning(f"  ⚠ Model not found: {MODEL_PATH}")

    _traffic_manager = TrafficLightManager(
        min_green_time=10, max_green_time=60,
        yellow_time=3, min_red_time=5
    )
    logger.info("✓ Traffic Light Manager initialized")
    logger.info(f"  Frontend  : http://localhost:{PORT}/")
    logger.info(f"  Dashboard : http://localhost:{PORT}/dashboard.html")
    logger.info(f"  Swagger   : http://localhost:{PORT}/docs")
    logger.info(f"  Templates : {TEMPLATE_DIR}  (exists={TEMPLATE_DIR.exists()})")


# ════════════════════════════════════════════════════════════════════════════
#  Frontend Routes  ← FIXED: uses absolute path via BASE_DIR
# ════════════════════════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_index():
    """Serve templates/index.html — login + home page."""
    idx = TEMPLATE_DIR / "index.html"
    if idx.exists():
        return HTMLResponse(content=idx.read_text(encoding="utf-8"), status_code=200)
    return HTMLResponse(
        content="<h1>TrafficAI</h1><p>index.html not found in templates/ folder.</p>",
        status_code=200
    )


@app.get("/dashboard.html", response_class=HTMLResponse, include_in_schema=False)
async def serve_dashboard():
    """Serve templates/dashboard.html."""
    dash = TEMPLATE_DIR / "dashboard.html"
    if dash.exists():
        return HTMLResponse(content=dash.read_text(encoding="utf-8"), status_code=200)
    return HTMLResponse(
        content="<h1>Dashboard</h1><p>dashboard.html not found in templates/ folder.</p>",
        status_code=200
    )


@app.get("/{page}.html", response_class=HTMLResponse, include_in_schema=False)
async def serve_any_html(page: str):
    """Serve any .html file from templates/ folder."""
    html_file = TEMPLATE_DIR / f"{page}.html"
    if html_file.exists():
        return HTMLResponse(content=html_file.read_text(encoding="utf-8"), status_code=200)
    return HTMLResponse(content=f"<h2>{page}.html not found</h2>", status_code=404)


# ════════════════════════════════════════════════════════════════════════════
#  Core detection helper
# ════════════════════════════════════════════════════════════════════════════
def _detect(img_bytes: bytes, filename: str, conf: float, iou: float,
            imgsz: int, cls_list: Optional[List[int]],
            save_img: bool) -> PredictResponse:
    global _model, _stats

    if _model is None:
        raise HTTPException(503, "Model not loaded. See startup logs.")

    nparr  = np.frombuffer(img_bytes, np.uint8)
    img    = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(422, f"Cannot decode image: {filename}")

    h, w   = img.shape[:2]
    t0     = time.perf_counter()
    results = _model.predict(source=img, conf=conf, iou=iou, imgsz=imgsz,
                             classes=cls_list, verbose=False)
    latency_ms = (time.perf_counter() - t0) * 1000

    result     = results[0]
    detections = []
    counts     = defaultdict(int)

    for box in result.boxes:
        cls_id  = int(box.cls[0])
        conf_v  = float(box.conf[0])
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        name    = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
        counts[name] += 1
        _stats["class_counts"][name] += 1
        detections.append(Detection(
            class_id=cls_id, class_name=name, confidence=round(conf_v, 4),
            bbox=BBox(x1=round(x1,1), y1=round(y1,1),
                      x2=round(x2,1), y2=round(y2,1),
                      width=round(x2-x1,1), height=round(y2-y1,1),
                      cx=round((x1+x2)/2,1), cy=round((y1+y2)/2,1)),
        ))

    ann_url = None
    if save_img:
        rid    = str(uuid.uuid4())[:8]
        stem   = Path(filename).stem
        ann    = result.plot(line_width=2)
        path   = RESULTS_DIR / f"{stem}_{rid}.jpg"
        cv2.imwrite(str(path), ann)
        ann_url = f"/results/{path.name}"

    _stats["total_requests"]   += 1
    _stats["total_images"]     += 1
    _stats["total_detections"] += len(detections)
    _stats["latencies_ms"].append(latency_ms)
    if len(_stats["latencies_ms"]) > 1000:
        _stats["latencies_ms"] = _stats["latencies_ms"][-1000:]

    return PredictResponse(
        request_id=str(uuid.uuid4()),
        filename=filename,
        image_size={"width": w, "height": h},
        total_detections=len(detections),
        latency_ms=round(latency_ms, 2),
        fps=round(1000 / max(latency_ms, 0.001), 1),
        class_counts=dict(counts),
        detections=detections,
        annotated_image_url=ann_url,
        timestamp=datetime.utcnow().isoformat(),
    )


# ════════════════════════════════════════════════════════════════════════════
#  API Endpoints
# ════════════════════════════════════════════════════════════════════════════

@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health():
    start  = datetime.fromisoformat(_stats["start_time"])
    uptime = (datetime.utcnow() - start).total_seconds()
    return HealthResponse(
        status       = "healthy" if _model else "degraded",
        model_loaded = _model is not None,
        uptime_sec   = round(uptime, 1),
        timestamp    = datetime.utcnow().isoformat(),
    )


@app.get("/model/info", tags=["Model"])
async def model_info():
    return {"model_path": MODEL_PATH, "architecture": "YOLOv8",
            "num_classes": len(CLASS_NAMES), "class_names": CLASS_NAMES,
            "input_size": 640, "loaded": _model is not None}


@app.get("/classes", tags=["Model"])
async def get_classes():
    return {"total_classes": len(CLASS_NAMES),
            "classes": [{"id": k, "name": v} for k, v in CLASS_NAMES.items()]}


@app.post("/predict/image", response_model=PredictResponse, tags=["Detection"],
          summary="Detect vehicles in a single image")
async def predict_image(
    file:         UploadFile = File(...),
    conf:         float      = Query(0.45, ge=0.01, le=1.0),
    iou:          float      = Query(0.50, ge=0.01, le=1.0),
    imgsz:        int        = Query(640,  ge=320,  le=1280),
    return_image: bool       = Query(True),
    classes:      Optional[str] = Query(None),
):
    allowed = {"image/jpeg","image/jpg","image/png","image/bmp","image/webp","image/gif"}
    if file.content_type not in allowed:
        raise HTTPException(422, f"Unsupported type: {file.content_type}")

    cls_list = None
    if classes:
        try:
            cls_list = [int(c.strip()) for c in classes.split(",")]
        except ValueError:
            raise HTTPException(422, "Invalid class IDs — use e.g. '0,1,2'")

    return _detect(await file.read(), file.filename or "upload.jpg",
                   conf, iou, imgsz, cls_list, return_image)


@app.post("/predict/batch", tags=["Detection"],
          summary="Detect vehicles in multiple images (max 20)")
async def predict_batch(
    files: List[UploadFile] = File(...),
    conf:  float = Query(0.45, ge=0.01, le=1.0),
    iou:   float = Query(0.50, ge=0.01, le=1.0),
):
    if len(files) > 20:
        raise HTTPException(422, "Max 20 files per batch request")
    out = []
    for f in files:
        try:
            out.append(_detect(await f.read(), f.filename or "img.jpg",
                               conf, iou, 640, None, True))
        except Exception as e:
            out.append({"filename": f.filename, "error": str(e)})

    total = sum(r.total_detections for r in out if isinstance(r, PredictResponse))
    return {"total_images": len(out), "total_detections": total,
            "results": out, "timestamp": datetime.utcnow().isoformat()}


@app.get("/stats", response_model=StatsResponse, tags=["General"])
async def stats():
    start  = datetime.fromisoformat(_stats["start_time"])
    uptime = (datetime.utcnow() - start).total_seconds()
    lats   = _stats["latencies_ms"]
    return StatsResponse(
        total_requests=_stats["total_requests"],
        total_images=_stats["total_images"],
        total_detections=_stats["total_detections"],
        avg_latency_ms=round(sum(lats)/len(lats), 2) if lats else 0.0,
        class_counts=dict(_stats["class_counts"]),
        uptime_sec=round(uptime, 1),
        start_time=_stats["start_time"],
    )


@app.delete("/results/clear", tags=["General"])
async def clear_results():
    n = 0
    for f in RESULTS_DIR.glob("*.jpg"):
        f.unlink(missing_ok=True)
        n += 1
    return {"deleted": n, "message": f"Cleared {n} result images"}


# ════════════════════════════════════════════════════════════════════════════
#  SMART TRAFFIC LIGHT CONTROL ENDPOINTS
# ════════════════════════════════════════════════════════════════════════════

@app.post("/traffic/analyze", tags=["Traffic Light"],
          summary="Analyze traffic from detections and update light state")
async def analyze_traffic(request: TrafficAnalysisRequest):
    global _traffic_manager
    if _traffic_manager is None:
        raise HTTPException(503, "Traffic manager not initialized")

    detection_dicts = [
        {"class_id": det.class_id, "class_name": det.class_name,
         "confidence": det.confidence, "bbox": det.bbox.dict()}
        for det in request.detections
    ]
    analysis = _traffic_manager.analyze_traffic(
        detection_dicts, (request.image_width, request.image_height)
    )
    status = _traffic_manager.update_light_state()
    return {"traffic_analysis": analysis, "light_control": status,
            "timestamp": datetime.utcnow().isoformat()}


@app.get("/traffic/status", tags=["Traffic Light"],
         summary="Get current traffic light state and traffic status")
async def get_traffic_status():
    global _traffic_manager
    if _traffic_manager is None:
        raise HTTPException(503, "Traffic manager not initialized")

    status = _traffic_manager.get_status()
    return {
        "light_state":       status["light"]["state"],
        "remaining_seconds": status["light"]["remaining_seconds"],
        "elapsed_seconds":   status["light"]["elapsed_seconds"],
        "traffic_vehicles":  status["traffic"]["total_vehicles"],
        "waiting_vehicles":  status["traffic"]["waiting_vehicles"],
        "traffic_density":   status["traffic"]["density"],
        "congestion_level":  status["traffic"]["congestion"],
        "vehicle_breakdown": status["traffic"]["vehicle_types"],
        "recommendation":    status["recommendations"]["description"],
        "history":           status["history"],
        "timestamp":         datetime.utcnow().isoformat(),
    }


@app.post("/traffic/force-light/{state}", tags=["Traffic Light"],
          summary="Manually force traffic light state (emergency override)")
async def force_light_state(state: str):
    global _traffic_manager
    if _traffic_manager is None:
        raise HTTPException(503, "Traffic manager not initialized")

    result = _traffic_manager.force_light_state(state)
    if result["success"]:
        return {"success": True,
                "message": f"🚨 Traffic light forced to {state}",
                "state": result["state"],
                "timestamp": datetime.utcnow().isoformat()}
    raise HTTPException(400, result["error"])


@app.post("/traffic/simulate", tags=["Traffic Light"],
          summary="Simulate traffic flow with vehicle count")
async def simulate_traffic(
    vehicle_count: int = Query(5, ge=0, le=30),
    vehicle_types: Optional[str] = Query(None)
):
    global _traffic_manager
    if _traffic_manager is None:
        raise HTTPException(503, "Traffic manager not initialized")

    simulated_detections = []
    types = (vehicle_types or "car,truck,car").split(",")
    for i in range(vehicle_count):
        v_type = types[i % len(types)].strip()
        simulated_detections.append({
            "class_id": 0, "class_name": v_type, "confidence": 0.95,
            "bbox": {"x1": 100+i*20, "y1": 100, "x2": 150+i*20, "y2": 150,
                     "width": 50, "height": 50, "cx": 125+i*20, "cy": 125},
        })

    analysis = _traffic_manager.analyze_traffic(simulated_detections, (640, 480))
    status   = _traffic_manager.update_light_state()
    return {"simulation": {"simulated_vehicles": vehicle_count,
                           "simulated_types": dict(analysis["vehicle_types"])},
            "traffic_analysis": analysis, "light_control": status,
            "timestamp": datetime.utcnow().isoformat()}


@app.get("/traffic/reset", tags=["Traffic Light"],
         summary="Reset traffic light to initial state")
async def reset_traffic():
    global _traffic_manager
    if _traffic_manager is None:
        raise HTTPException(503, "Traffic manager not initialized")

    _traffic_manager.reset()
    return {"success": True,
            "message": "🔄 Traffic light system reset to RED state",
            "timestamp": datetime.utcnow().isoformat()}