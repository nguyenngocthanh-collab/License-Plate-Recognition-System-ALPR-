from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO


MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "license_plate_detector.pt"
)

IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
MAX_DETECTIONS = 20


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]
    confidence: float


class LicensePlateDetector:
    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        confidence: float = CONFIDENCE_THRESHOLD,
        image_size: int = IMAGE_SIZE,
        device: str | int = "auto",
    ):
        self.model_path = Path(model_path)
        self.confidence = confidence
        self.image_size = image_size

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model weights not found: {self.model_path}"
            )

        if device == "auto":
            import torch

            self.device = 0 if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = YOLO(str(self.model_path))

    def detect(self, image: np.ndarray) -> list[Detection]:
        if image is None:
            return []

        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a NumPy array")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Image must have shape (H, W, 3) in BGR format")

        if image.size == 0:
            return []

        results = self.model.predict(
            source=image,
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            max_det=MAX_DETECTIONS,
            verbose=False,
        )

        detections = []
        height, width = image.shape[:2]

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()

                x1 = max(0, min(int(x1), width))
                y1 = max(0, min(int(y1), height))
                x2 = max(0, min(int(x2), width))
                y2 = max(0, min(int(y2), height))

                if x2 <= x1 or y2 <= y1:
                    continue

                detections.append(
                    Detection(
                        bbox=(x1, y1, x2, y2),
                        confidence=float(box.conf[0].cpu()),
                    )
                )

        return detections


_detector = None


def detect_plates(image: np.ndarray) -> list[Detection]:
    global _detector

    if _detector is None:
        _detector = LicensePlateDetector()

    return _detector.detect(image)