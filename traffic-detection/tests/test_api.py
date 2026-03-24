"""
=====================================================
 TrafficAI — API Test Suite
 Tests for FastAPI endpoints
=====================================================
 Run: pytest tests/ -v
      pytest tests/test_api.py -v --tb=short
=====================================================
"""

import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient


# ─── Fixtures ────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def client():
    """Create FastAPI test client with mocked model."""
    with patch("app.app._model") as mock_model:
        # Mock YOLO prediction
        mock_box = MagicMock()
        mock_box.cls  = [[0]]
        mock_box.conf = [[0.92]]
        mock_box.xyxy = [[100, 150, 300, 280]]

        mock_result = MagicMock()
        mock_result.boxes = [mock_box]
        mock_result.plot.return_value = np.zeros((640, 640, 3), dtype=np.uint8)

        mock_model.predict.return_value = [mock_result]

        from app.app import app
        from app.app import _model as model_ref
        import app.app as app_module
        app_module._model = mock_model

        yield TestClient(app)


@pytest.fixture
def sample_image_bytes():
    """Generate a simple test image as bytes."""
    import cv2
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Draw a simple car-like rectangle
    cv2.rectangle(img, (100, 150), (300, 280), (200, 200, 200), -1)
    success, encoded = cv2.imencode(".jpg", img)
    return encoded.tobytes()


# ════════════════════════════════════════════════════════════════════════════
#  Root / Health Tests
# ════════════════════════════════════════════════════════════════════════════
class TestRootEndpoints:
    def test_root(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert "service" in data
        assert "TrafficAI" in data["service"]
        assert "endpoints" in data

    def test_health_endpoint(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "uptime_sec" in data

    def test_classes_endpoint(self, client):
        resp = client.get("/classes")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_classes"] == 8
        names = [c["name"] for c in data["classes"]]
        assert "car" in names
        assert "truck" in names
        assert "bus" in names


# ════════════════════════════════════════════════════════════════════════════
#  Model Info Tests
# ════════════════════════════════════════════════════════════════════════════
class TestModelInfo:
    def test_model_info_structure(self, client):
        resp = client.get("/model/info")
        assert resp.status_code == 200
        data = resp.json()
        assert "model_path" in data
        assert "num_classes" in data
        assert data["num_classes"] == 8
        assert "class_names" in data
        assert "input_size" in data
        assert data["input_size"] == 640


# ════════════════════════════════════════════════════════════════════════════
#  Prediction Tests
# ════════════════════════════════════════════════════════════════════════════
class TestPredictImage:
    def test_predict_returns_200(self, client, sample_image_bytes):
        resp = client.post(
            "/predict/image",
            files={"file": ("test.jpg", io.BytesIO(sample_image_bytes), "image/jpeg")},
        )
        assert resp.status_code == 200

    def test_predict_response_schema(self, client, sample_image_bytes):
        resp = client.post(
            "/predict/image",
            files={"file": ("car.jpg", io.BytesIO(sample_image_bytes), "image/jpeg")},
        )
        data = resp.json()
        # Required fields
        assert "request_id" in data
        assert "filename" in data
        assert "total_detections" in data
        assert "latency_ms" in data
        assert "fps" in data
        assert "class_counts" in data
        assert "detections" in data
        assert isinstance(data["detections"], list)

    def test_predict_detection_fields(self, client, sample_image_bytes):
        resp = client.post(
            "/predict/image",
            files={"file": ("img.jpg", io.BytesIO(sample_image_bytes), "image/jpeg")},
        )
        data = resp.json()
        if data["detections"]:
            det = data["detections"][0]
            assert "class_id" in det
            assert "class_name" in det
            assert "confidence" in det
            assert "bbox" in det
            bbox = det["bbox"]
            for field in ["x1", "y1", "x2", "y2", "width", "height", "cx", "cy"]:
                assert field in bbox

    def test_predict_with_conf_filter(self, client, sample_image_bytes):
        resp = client.post(
            "/predict/image?conf=0.9",
            files={"file": ("img.jpg", io.BytesIO(sample_image_bytes), "image/jpeg")},
        )
        assert resp.status_code == 200

    def test_predict_invalid_file_type(self, client):
        resp = client.post(
            "/predict/image",
            files={"file": ("doc.pdf", io.BytesIO(b"fake pdf"), "application/pdf")},
        )
        assert resp.status_code == 422

    def test_predict_conf_out_of_range(self, client, sample_image_bytes):
        resp = client.post(
            "/predict/image?conf=2.0",
            files={"file": ("img.jpg", io.BytesIO(sample_image_bytes), "image/jpeg")},
        )
        assert resp.status_code == 422


# ════════════════════════════════════════════════════════════════════════════
#  Stats Tests
# ════════════════════════════════════════════════════════════════════════════
class TestStats:
    def test_stats_endpoint(self, client):
        resp = client.get("/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert "total_requests" in data
        assert "total_detections" in data
        assert "avg_latency_ms" in data
        assert "uptime_sec" in data

    def test_stats_accumulate(self, client, sample_image_bytes):
        # Make a request, then check stats increased
        before = client.get("/stats").json()["total_images"]
        client.post(
            "/predict/image",
            files={"file": ("img.jpg", io.BytesIO(sample_image_bytes), "image/jpeg")},
        )
        after = client.get("/stats").json()["total_images"]
        assert after >= before


# ════════════════════════════════════════════════════════════════════════════
#  Utils Unit Tests
# ════════════════════════════════════════════════════════════════════════════
class TestUtils:
    def test_preprocess_image(self):
        from src.utils import preprocess_image
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        out = preprocess_image(img, size=640)
        assert out.shape == (640, 640, 3)
        assert out.dtype == np.float32
        assert 0.0 <= out.max() <= 1.0

    def test_nms_postprocess(self):
        from src.utils import nms_postprocess
        dets = [
            {"class_id": 0, "class_name": "car", "confidence": 0.9,
             "bbox": {"x1": 10, "y1": 10, "x2": 100, "y2": 100}},
            {"class_id": 0, "class_name": "car", "confidence": 0.8,
             "bbox": {"x1": 12, "y1": 12, "x2": 102, "y2": 102}},  # high overlap
        ]
        result = nms_postprocess(dets, iou_threshold=0.5)
        assert len(result) == 1
        assert result[0]["confidence"] == 0.9

    def test_compute_speed_estimate(self):
        from src.utils import compute_speed_estimate
        prev = {"cx": 100, "cy": 100}
        curr = {"cx": 110, "cy": 100}
        speed = compute_speed_estimate(prev, curr, fps=30, pixels_per_meter=10)
        assert speed > 0

    def test_traffic_counter(self):
        from src.utils import TrafficCounter
        counter = TrafficCounter(line_y=300)
        # Simulate vehicle crossing
        detections_before = [{"class_name": "car",
                               "bbox": {"cx": 200, "cy": 280}}]
        detections_after  = [{"class_name": "car",
                               "bbox": {"cx": 200, "cy": 320}}]
        counter.update(detections_before)
        counts = counter.update(detections_after)
        assert counts.get("car", 0) >= 1

    def test_load_config(self, tmp_path):
        from src.utils import load_config
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text("model:\n  epochs: 50\n")
        cfg = load_config(str(cfg_file))
        assert cfg["model"]["epochs"] == 50

    def test_load_config_missing_file(self):
        from src.utils import load_config
        cfg = load_config("nonexistent/path/config.yaml")
        assert cfg == {}
