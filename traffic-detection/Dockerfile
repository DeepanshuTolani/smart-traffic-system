# ==============================================
# Dockerfile — TrafficAI YOLOv8 Vehicle Detector
# ==============================================

FROM python:3.10-slim

WORKDIR /app

# System dependencies for OpenCV + YOLOv8 + video processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgl1 \
    libgstreamer1.0-0 \
    libgstreamer-plugins-base1.0-0 \
    ffmpeg \
    wget \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps (layer cached unless requirements change)
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy full project
COPY . .

# Create runtime dirs
RUN mkdir -p app/uploads app/results logs model/yolov8 runs/train runs/detect

# Env defaults (overridable at runtime)
ENV MODEL_PATH=model/yolov8/best.pt \
    UPLOAD_DIR=app/uploads \
    RESULTS_DIR=app/results \
    HOST=0.0.0.0 \
    PORT=8000 \
    PYTHONUNBUFFERED=1

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
