# 🚗 TrafficAI — YOLOv8 Real-Time Traffic Vehicle Detection

> **End-to-end deep learning pipeline for intelligent traffic monitoring.**
> Detect cars, trucks, buses, motorcycles, bicycles, persons, traffic lights
> and stop signs in real-time using state-of-the-art YOLOv8.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-0.116-green?style=flat-square&logo=fastapi)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [Architecture](#-architecture)
3. [Project Structure](#-project-structure)
4. [Quick Start](#-quick-start)
5. [Dataset Preparation](#-dataset-preparation)
6. [Model Training](#-model-training)
7. [Inference & Detection](#-inference--detection)
8. [REST API](#-rest-api)
9. [Docker Deployment](#-docker-deployment)
10. [Evaluation & Benchmarking](#-evaluation--benchmarking)
11. [Model Export](#-model-export)
12. [Testing](#-testing)
13. [Results](#-results)
14. [Configuration Reference](#-configuration-reference)
15. [Future Roadmap](#-future-roadmap)

---

## 🎯 Project Overview

**TrafficAI** is a production-ready deep learning system for real-time traffic
analysis. It provides the complete pipeline — from raw data collection through
annotated dataset creation, model training, live inference, REST API serving,
and Docker containerisation.

### Detected Classes

| ID | Class          | Description                        |
|----|----------------|------------------------------------|
| 0  | `car`          | Passenger vehicles                 |
| 1  | `truck`        | Heavy goods vehicles               |
| 2  | `bus`          | Public transport buses             |
| 3  | `motorcycle`   | Two-wheeled motorised vehicles     |
| 4  | `bicycle`      | Pedal cycles                       |
| 5  | `person`       | Pedestrians                        |
| 6  | `traffic_light`| Traffic signal lights              |
| 7  | `stop_sign`    | Stop signs                         |

### Key Capabilities

- **Real-time detection** at 30+ FPS on GPU, 5–10 FPS on CPU
- **Vehicle counting** across configurable virtual lines
- **Speed estimation** from consecutive frame centroids
- **Batch processing** for entire image folders
- **Video analysis** with frame-by-frame annotation
- **REST API** with Swagger UI for easy integration
- **Anomaly detection** from the traffic CSV dataset
- **ONNX / TensorRT export** for edge deployment

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     TrafficAI Pipeline                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   Raw Data          Dataset           Training                  │
│  ┌────────┐        ┌────────┐        ┌────────────────┐        │
│  │Roboflow│──────▶│Annotate│──────▶ │ YOLOv8 Fine-   │        │
│  │ Kaggle │        │ YOLO   │        │ tune (100 ep.) │        │
│  │  CCTV  │        │ format │        │ + Augmentation │        │
│  └────────┘        └────────┘        └───────┬────────┘        │
│                                              │                  │
│                                              ▼                  │
│   Inference                          model/yolov8/best.pt       │
│  ┌──────────────────────────────────────────────────────┐      │
│  │  detect.py  ──▶  Image / Video / Webcam / Folder    │      │
│  │               ──▶  Bounding boxes + labels + conf   │      │
│  │               ──▶  Vehicle counting (virtual line)  │      │
│  │               ──▶  Speed estimation                 │      │
│  └──────────────────────────────────────────────────────┘      │
│                                                                 │
│   REST API (FastAPI)          Docker                            │
│  ┌────────────────────┐      ┌────────────────────────┐        │
│  │ POST /predict/image│      │ docker build            │        │
│  │ POST /predict/batch│ ──▶ │ docker run -p 8000:8000 │        │
│  │ GET  /health       │      │ → http://localhost:8000 │        │
│  │ GET  /stats        │      └────────────────────────┘        │
│  └────────────────────┘                                         │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
traffic-detection/
│
├── 📂 app/                         # FastAPI REST API
│   ├── app.py                      # All endpoints, schemas, inference logic
│   ├── uploads/                    # Uploaded images (runtime)
│   └── results/                    # Annotated result images (runtime)
│
├── 📂 configs/
│   └── config.yaml                 # Central project configuration
│
├── 📂 data/
│   ├── data.yaml                   # YOLO dataset spec (classes + paths)
│   ├── images/
│   │   ├── train/                  # Training images
│   │   ├── val/                    # Validation images
│   │   └── test/                   # Test images
│   └── labels/
│       ├── train/                  # YOLO .txt label files
│       ├── val/
│       └── test/
│
├── 📂 model/
│   └── yolov8/
│       ├── best.pt                 # Best trained weights (after training)
│       ├── last.pt                 # Last epoch weights
│       └── .gitkeep
│
├── 📂 notebooks/
│   └── traffic_detection_yolov8.ipynb   # Interactive training notebook
│
├── 📂 scripts/
│   ├── prepare_dataset.py          # Dataset download + split + augmentation
│   ├── evaluate.py                 # Validation metrics + benchmark
│   └── export_model.py             # ONNX / TensorRT / TFLite export
│
├── 📂 src/
│   ├── __init__.py
│   ├── train.py                    # Full training pipeline
│   ├── detect.py                   # Inference: image / video / folder
│   └── utils.py                    # Drawing, counters, preprocessing, logging
│
├── 📂 tests/
│   └── test_api.py                 # Pytest API + utils test suite
│
├── 📂 runs/                        # Auto-generated training/detect outputs
│   ├── train/
│   └── detect/
│
├── 📂 logs/                        # Training + API logs
│
├── .env                            # Environment variables
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md                       # ← You are here
```

---

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yourname/traffic-detection.git
cd traffic-detection

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Prepare Dataset

**Option A — Roboflow (recommended):**
```bash
python scripts/prepare_dataset.py \
  --source roboflow \
  --api-key YOUR_API_KEY \
  --workspace your-workspace \
  --project traffic-detection \
  --version 1
```

**Option B — Custom images:**
```bash
# Place images in data/raw/images/ and labels in data/raw/labels/
python scripts/prepare_dataset.py --source custom --input data/raw --augment
```

### 3. Train

```bash
python src/train.py --model yolov8n.pt --epochs 100 --batch 16
```

### 4. Detect

```bash
# Single image
python src/detect.py --source data/images/test/road.jpg --save-img

# Webcam stream with vehicle counting
python src/detect.py --source 0 --show --count-traffic

# Full video
python src/detect.py --source traffic.mp4 --save-video --save-json
```

### 5. Launch API

```bash
uvicorn app.app:app --host 0.0.0.0 --port 8000 --reload
# → http://localhost:8000/docs
```

---

## 📦 Dataset Preparation

### Label Format (YOLO .txt)

Each image has a corresponding `.txt` file with one detection per line:

```
<class_id> <x_center> <y_center> <width> <height>
```

All values are **normalised** to `[0, 1]` relative to image dimensions.

**Example** (`road_001.txt`):
```
0 0.512 0.634 0.215 0.180   ← car
1 0.723 0.598 0.320 0.240   ← truck
5 0.234 0.712 0.048 0.130   ← person
```

### Recommended Annotation Tools

| Tool       | Platform | Notes                              |
|------------|----------|------------------------------------|
| LabelImg   | Desktop  | Simple, exports YOLO format        |
| Roboflow   | Web      | Team collaboration + augmentation  |
| CVAT       | Web/Self | Advanced polygon + track support   |
| Label Studio | Web   | Open source, flexible              |

### Dataset Statistics

After preparation, inspect your dataset:
```bash
python scripts/prepare_dataset.py --source custom --input data/raw
# Prints class distribution, split counts, and bar chart
```

---

## 🏋️ Model Training

### Basic Training

```bash
python src/train.py
```

### Advanced Options

```bash
python src/train.py \
  --model yolov8s.pt \          # yolov8n|s|m|l|x (n=fastest, x=most accurate)
  --epochs 150 \
  --batch 32 \
  --img 640 \
  --lr0 0.005 \
  --device 0 \                  # GPU id
  --patience 30 \
  --export                      # Auto-export to ONNX after training
```

### Resume from Checkpoint

```bash
python src/train.py \
  --resume runs/train/traffic_detection/weights/last.pt
```

### Model Size Guide

| Model      | Params | mAP@0.5 | Speed (GPU) | Use Case              |
|------------|--------|---------|-------------|-----------------------|
| YOLOv8n   | 3.2M   | ~0.50   | 80+ FPS     | Edge / real-time      |
| YOLOv8s   | 11.2M  | ~0.56   | 60+ FPS     | Balanced              |
| YOLOv8m   | 25.9M  | ~0.60   | 40+ FPS     | Higher accuracy       |
| YOLOv8l   | 43.7M  | ~0.63   | 25+ FPS     | Server deployment     |
| YOLOv8x   | 68.2M  | ~0.65   | 15+ FPS     | Maximum accuracy      |

### Training Outputs

```
runs/train/traffic_detection/
├── weights/
│   ├── best.pt          ← Use this for inference
│   └── last.pt
├── results.csv          ← Per-epoch metrics
├── confusion_matrix.png
├── F1_curve.png
├── PR_curve.png
├── results.png
└── val_batch*.jpg       ← Sample validation predictions
```

---

## 🔍 Inference & Detection

### Image Detection

```bash
python src/detect.py \
  --weights model/yolov8/best.pt \
  --source data/images/test/junction.jpg \
  --conf 0.45 \
  --iou 0.50 \
  --save-img \
  --save-json
```

### Video with Vehicle Counting

```bash
python src/detect.py \
  --source traffic_footage.mp4 \
  --save-video \
  --count-traffic \   # Draws virtual counting line
  --show              # Display window
```

### Batch Folder Processing

```bash
python src/detect.py \
  --source data/images/test/ \
  --save-img \
  --save-json \
  --save-crops        # Save cropped detections
```

### Webcam Stream

```bash
python src/detect.py --source 0 --show --count-traffic
# Press 'Q' to quit
```

### Python API (Programmatic)

```python
from ultralytics import YOLO

model = YOLO("model/yolov8/best.pt")

# Image
results = model.predict(
    source="data/images/test/road.jpg",
    conf=0.45,
    iou=0.50,
    save=True,
    save_txt=True,
)

for r in results:
    for box in r.boxes:
        cls_id = int(box.cls[0])
        conf   = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        print(f"Class: {cls_id} | Conf: {conf:.2f} | Box: {x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}")
```

---

## 🌐 REST API

### Start Server

```bash
uvicorn app.app:app --host 0.0.0.0 --port 8000 --reload
```

Visit **http://localhost:8000/docs** for the interactive Swagger UI.

### Endpoints

| Method | Endpoint            | Description                        |
|--------|---------------------|------------------------------------|
| GET    | `/`                 | API info & available endpoints     |
| GET    | `/health`           | Health check + model status        |
| GET    | `/model/info`       | Architecture, classes, input size  |
| GET    | `/classes`          | List all 8 detection classes       |
| POST   | `/predict/image`    | Detect in single uploaded image    |
| POST   | `/predict/batch`    | Detect in up to 20 images at once  |
| GET    | `/results/{file}`   | View/download annotated result     |
| GET    | `/stats`            | Request stats and class counts     |
| DELETE | `/results/clear`    | Clear saved result images          |

### Example: Single Image via curl

```bash
curl -X POST \
  -F "file=@junction.jpg" \
  "http://localhost:8000/predict/image?conf=0.45&iou=0.5" \
  | python -m json.tool
```

### Example Response

```json
{
  "request_id": "a1b2c3d4",
  "filename": "junction.jpg",
  "image_size": {"width": 1280, "height": 720},
  "total_detections": 7,
  "latency_ms": 18.3,
  "fps": 54.6,
  "class_counts": {
    "car": 4,
    "truck": 1,
    "person": 2
  },
  "detections": [
    {
      "class_id": 0,
      "class_name": "car",
      "confidence": 0.9321,
      "bbox": {
        "x1": 102.0, "y1": 214.0, "x2": 388.0, "y2": 365.0,
        "width": 286.0, "height": 151.0,
        "cx": 245.0, "cy": 289.5
      }
    }
  ],
  "annotated_image_url": "/results/junction_a1b2c3d4.jpg",
  "timestamp": "2025-06-01T12:00:00.000Z"
}
```

### Example: Batch via Python

```python
import requests

files = [
    ("files", ("img1.jpg", open("img1.jpg", "rb"), "image/jpeg")),
    ("files", ("img2.jpg", open("img2.jpg", "rb"), "image/jpeg")),
]
resp = requests.post(
    "http://localhost:8000/predict/batch?conf=0.45",
    files=files,
)
data = resp.json()
print(f"Total detections: {data['total_detections']}")
```

---

## 🐳 Docker Deployment

### Build & Run

```bash
# Build image
docker build -t trafficai:latest .

# Run container
docker run -d \
  -p 8000:8000 \
  -v $(pwd)/model:/app/model \
  -v $(pwd)/app/results:/app/app/results \
  --name trafficai \
  trafficai:latest

# Check logs
docker logs -f trafficai
```

### With GPU (NVIDIA)

```bash
docker run -d \
  --gpus all \
  -p 8000:8000 \
  -v $(pwd)/model:/app/model \
  --name trafficai-gpu \
  trafficai:latest
```

### Docker Compose

```yaml
# docker-compose.yml
version: "3.9"
services:
  trafficai:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./model:/app/model
      - ./app/results:/app/app/results
    environment:
      - MODEL_PATH=model/yolov8/best.pt
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
```

```bash
docker-compose up -d
```

---

## 📊 Evaluation & Benchmarking

### Run Validation

```bash
python scripts/evaluate.py \
  --weights model/yolov8/best.pt \
  --data data/data.yaml \
  --split val
```

### Latency Benchmark

```bash
python scripts/evaluate.py \
  --weights model/yolov8/best.pt \
  --benchmark \
  --n-runs 200 \
  --export-report
```

**Sample output:**
```
═══════════════════════════════════════════════════════
  📊 EVALUATION REPORT — TrafficAI YOLOv8
═══════════════════════════════════════════════════════
  mAP@0.5        : 0.8423
  mAP@0.5:0.95   : 0.6187
  Precision      : 0.8760
  Recall         : 0.8114
  F1 Score       : 0.8425

  Per-Class AP@0.5:
    car              : 0.9210  ████████████████████████████
    truck            : 0.8740  ██████████████████████████
    bus              : 0.8512  █████████████████████████
    person           : 0.8100  ████████████████████████
    motorcycle       : 0.7820  ███████████████████████
    bicycle          : 0.7340  ██████████████████████
    traffic_light    : 0.8900  ██████████████████████████
    stop_sign        : 0.9100  ████████████████████████████

  Benchmark (200 runs @ 640px):
    Mean latency : 16.2 ms
    P95  latency : 19.4 ms
    Mean FPS     : 61.7
═══════════════════════════════════════════════════════
```

---

## 📤 Model Export

```bash
# ONNX (recommended for production)
python scripts/export_model.py --format onnx --simplify

# TensorRT (NVIDIA GPU — maximum performance)
python scripts/export_model.py --format tensorrt --half

# TFLite (mobile / Raspberry Pi)
python scripts/export_model.py --format tflite --int8

# CoreML (iOS / macOS)
python scripts/export_model.py --format coreml

# Export ALL formats
python scripts/export_model.py --all
```

### Inference with ONNX

```python
from ultralytics import YOLO

model = YOLO("model/yolov8/best.onnx")
results = model.predict("road.jpg", conf=0.45)
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run API tests only
pytest tests/test_api.py -v --tb=short

# With coverage report
pytest tests/ --cov=src --cov=app --cov-report=html
open htmlcov/index.html
```

---

## 📈 Results

### Expected Performance (YOLOv8s, trained 100 epochs)

| Metric        | Score  |
|---------------|--------|
| mAP@0.5       | ~0.84  |
| mAP@0.5:0.95  | ~0.62  |
| Precision     | ~0.88  |
| Recall        | ~0.81  |
| GPU FPS       | 60+    |
| CPU FPS       | 8–12   |

---

## ⚙️ Configuration Reference

Edit `configs/config.yaml` to adjust all training and inference parameters.

### Key Training Parameters

| Parameter      | Default | Description                                |
|----------------|---------|--------------------------------------------|
| `model`        | yolov8n | Architecture (n/s/m/l/x)                  |
| `epochs`       | 100     | Training epochs                            |
| `batch_size`   | 16      | Images per batch                           |
| `img_size`     | 640     | Input resolution (px)                      |
| `lr0`          | 0.01    | Initial learning rate                      |
| `patience`     | 20      | Early stopping patience (epochs)           |
| `optimizer`    | SGD     | SGD / Adam / AdamW                         |
| `mosaic`       | 1.0     | Mosaic augmentation probability            |
| `mixup`        | 0.1     | Mixup augmentation probability             |
| `amp`          | true    | Automatic mixed precision (FP16)           |

### Key Inference Parameters

| Parameter      | Default | Description                                |
|----------------|---------|--------------------------------------------|
| `conf`         | 0.45    | Minimum confidence threshold               |
| `iou`          | 0.50    | IoU threshold for NMS                      |
| `max_det`      | 300     | Maximum detections per image               |
| `imgsz`        | 640     | Inference image size (px)                  |
| `half`         | false   | FP16 inference (GPU only)                  |

---

## 🔮 Future Roadmap

- [ ] **Speed estimation** — real-world km/h from calibrated pixel distances
- [ ] **Multi-camera fusion** — aggregate detections from multiple feeds
- [ ] **Traffic density heatmaps** — accumulated position heatmaps per session
- [ ] **Re-identification** — track individual vehicles across camera zones
- [ ] **Sound/dashboard alerts** — configurable congestion threshold alerts
- [ ] **Streamlit dashboard** — interactive web UI for live monitoring
- [ ] **Edge deployment** — Jetson Nano / Raspberry Pi optimisation
- [ ] **Helmet detection integration** — extend to PPE compliance checking
- [ ] **WebSocket streaming** — push live detections to front-end clients
- [ ] **A/B model comparison** — compare multiple model checkpoints in one run

---

## 📄 License

MIT License — see `LICENSE` for details.

---

## 🙏 Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Roboflow](https://roboflow.com/) — dataset tooling
- [COCO Dataset](https://cocodataset.org/) — pretrained weights
