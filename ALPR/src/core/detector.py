from pathlib import Path
from typing import TypeAlias

import numpy as np
import torch
from ultralytics import YOLO

from src.models.schemas import Detection

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "license_plate_detector.pt"
IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
MAX_DETECTIONS = 20
Device: TypeAlias = str | int


class LicensePlateDetector:
    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        confidence: float = CONFIDENCE_THRESHOLD,
        image_size: int = IMAGE_SIZE,
        device: Device | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model weights not found: {self.model_path}")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        self.confidence = confidence
        self.image_size = image_size
        self.device: Device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        self.model = YOLO(str(self.model_path))

    def detect(self, image: np.ndarray) -> list[Detection]:
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a NumPy array")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Image must have shape (H, W, 3) in BGR format")
        if image.size == 0:
            raise ValueError("Image must not be empty")
        if not np.issubdtype(image.dtype, np.number):
            raise TypeError("Image values must be numeric")

        height, width = image.shape[:2]
        results = self.model.predict(
            source=image,
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            max_det=MAX_DETECTIONS,
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].detach().cpu().tolist()
                x1 = max(0, min(int(x1), width))
                y1 = max(0, min(int(y1), height))
                x2 = max(0, min(int(x2), width))
                y2 = max(0, min(int(y2), height))
                if x2 <= x1 or y2 <= y1:
                    continue
                detections.append(
                    Detection(
                        bbox=(x1, y1, x2, y2),
                        confidence=float(box.conf[0].detach().cpu().item()),
                    )
                )
        return detections


_detector: LicensePlateDetector | None = None


def detect_plates(image: np.ndarray) -> list[Detection]:
    """Detect plates using one lazily initialized process-wide model."""
    global _detector
    if _detector is None:
        _detector = LicensePlateDetector()
    return _detector.detect(image)
