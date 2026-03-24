# TrafficAI — Frontend + Backend Integration Guide

## Overview
This is a complete end-to-end system for **real-time traffic vehicle detection** using:
- **Backend**: FastAPI (Python) + YOLOv8 model
- **Frontend**: Modern interactive web dashboard

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
cd traffic-detection
pip install -r requirements.txt
```

### 2. Start the API Server
```bash
uvicorn app.app:app --host 0.0.0.0 --port 8000 --reload
```

The server will start at `http://localhost:8000`

### 3. Open the Frontend
Open your browser and navigate to:
```
http://localhost:8000/
```

---

## 🔐 Login

**Default Access Token**: `deep27`

After logging in, you'll be taken to the detection dashboard.

---

## 🎯 How to Use

### 1. **Upload an Image**
   - Click the upload area or drag-and-drop an image
   - Supported formats: JPG, PNG, WEBP, BMP

### 2. **Adjust Detection Thresholds** (Optional)
   - **Confidence**: Minimum confidence score (0.1 - 1.0, default: 0.45)
   - **IoU**: Intersection over Union threshold for NMS (0.1 - 1.0, default: 0.50)

### 3. **Run Detection**
   - Click the **"⚡ Detect Vehicles"** button
   - Wait for processing (usually 50-200ms on GPU)

### 4. **View Results**
   - **Detection Stats**: Total detections, latency, FPS, image size
   - **Vehicle Classes**: Count of each detected object type
   - **Detailed Detections**: Confidence scores and bounding box coordinates
   - **Annotated Image**: Visual display of detection results

---

## 📊 Detected Classes

| ID | Class | Description |
|----|-------|-------------|
| 0 | car | Passenger vehicles |
| 1 | truck | Heavy goods vehicles |
| 2 | bus | Public transport buses |
| 3 | motorcycle | Two-wheeled motorized vehicles |
| 4 | bicycle | Pedal cycles |
| 5 | person | Pedestrians |
| 6 | traffic_light | Traffic signal lights |
| 7 | stop_sign | Stop signs |

---

## 🔌 API Endpoints

### Health Check
```bash
GET http://localhost:8000/health
```
Returns: API status, model loaded status, uptime

### Model Info
```bash
GET http://localhost:8000/model/info
```
Returns: Architecture, number of classes, input size

### Supported Classes
```bash
GET http://localhost:8000/classes
```
Returns: List of all detection classes

### Single Image Detection
```bash
POST http://localhost:8000/predict/image
```
**Parameters:**
- `file` (UploadFile): Image file
- `conf` (float, optional): Confidence threshold (default: 0.45)
- `iou` (float, optional): IoU threshold (default: 0.50)
- `imgsz` (int, optional): Image size (default: 640)
- `return_image` (bool, optional): Save annotated image (default: true)

**Response:**
```json
{
  "request_id": "abc123",
  "filename": "road.jpg",
  "image_size": {"width": 1280, "height": 720},
  "total_detections": 15,
  "latency_ms": 85.5,
  "fps": 11.7,
  "class_counts": {"car": 8, "person": 3, "truck": 2, "bicycle": 2},
  "detections": [
    {
      "class_id": 0,
      "class_name": "car",
      "confidence": 0.9234,
      "bbox": {
        "x1": 100.5, "y1": 50.2, "x2": 450.3, "y2": 300.8,
        "width": 349.8, "height": 250.6, "cx": 275.4, "cy": 175.5
      }
    }
  ],
  "annotated_image_url": "/results/road_abc123.jpg",
  "timestamp": "2026-03-22T14:30:45.123456"
}
```

### Batch Detection
```bash
POST http://localhost:8000/predict/batch
```
**Parameters:**
- `files` (List[UploadFile]): Multiple image files (max 20)
- `conf` (float, optional): Confidence threshold
- `iou` (float, optional): IoU threshold

### Statistics
```bash
GET http://localhost:8000/stats
```
Returns: Total requests, images processed, detections, average latency, class counts

### Clear Results
```bash
DELETE http://localhost:8000/results/clear
```
Clears all saved annotated images

### API Docs
```bash
GET http://localhost:8000/docs
```
Interactive Swagger UI documentation

---

## 📁 Project Structure

```
traffic-detection/
├── app/
│   ├── app.py                 # FastAPI server + all endpoints
│   ├── uploads/               # Uploaded images (runtime)
│   └── results/               # Annotated result images (runtime)
├── templates/
│   ├── index.html             # Login page
│   └── dashboard.html         # Detection dashboard (connects to backend)
├── model/
│   └── yolov8/
│       └── best.pt            # Trained YOLOv8 weights
├── data/
│   └── data.yaml              # Dataset configuration
├── configs/
│   └── config.yaml            # Project configuration
├── src/
│   ├── train.py               # Training script
│   ├── detect.py              # CLI inference
│   └── utils.py               # Utilities
└── requirements.txt           # Python dependencies
```

---

## 🔧 Troubleshooting

### API not responding
1. Check if the server is running:
   ```bash
   curl http://localhost:8000/health
   ```
2. Ensure port 8000 is not in use
3. Check firewall settings

### Model not loading
1. Verify `model/yolov8/best.pt` exists
2. If missing, download a pre-trained YOLOv8 model:
   ```bash
   python -c "from ultralytics import YOLO; model = YOLO('yolov8n.pt')"
   ```
3. Copy it to the correct location:
   ```bash
   cp yolov8n.pt model/yolov8/best.pt
   ```
4. Restart the server

### Frontend not connecting to backend
1. Ensure CORS is enabled (already configured in `app.py`)
2. Check browser console for errors (F12)
3. Verify the API URL is correct: `http://localhost:8000`
4. Try accessing `/health` endpoint directly

### Detection is slow
1. Check if GPU is available:
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```
2. If CPU: Consider using a smaller model (`yolov8n.pt` instead of `yolov8l.pt`)
3. Reduce image size (`imgsz` parameter)

---

## 🎓 Training a Custom Model

To train on your own dataset:

```bash
python src/train.py \
  --model yolov8n.pt \
  --data data/data.yaml \
  --epochs 100 \
  --batch 16 \
  --patience 20
```

After training, the best weights are saved to `model/yolov8/best.pt` and the API will use them.

---

## 📝 Notes

- The default login token is **`deep27`** (hardcoded in `index.html` for demo purposes)
- Results are automatically cleared on API restart
- Maximum batch size is 20 images per request
- Confidence and IoU thresholds can be adjusted per-request

---

## 🔗 Links

- **Frontend Dashboard**: `http://localhost:8000/`
- **API Swagger Docs**: `http://localhost:8000/docs`
- **API ReDoc**: `http://localhost:8000/redoc`

---

## 📧 Support

For issues or questions, check the logs in the terminal running the API server.

---

**Happy detecting! 🚗✨**
