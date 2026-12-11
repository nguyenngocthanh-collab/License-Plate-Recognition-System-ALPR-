from pathlib import Path

import numpy as np
from ultralytics import YOLO

from src.models.schemas import Detection


MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "license_plate_detector.pt"
)

IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 20


class LicensePlateDetector:
    """Detect vehicle license plate bounding boxes using Ultralytics YOLO."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        confidence: float = CONFIDENCE_THRESHOLD,
        iou: float = IOU_THRESHOLD,
        image_size: int = IMAGE_SIZE,
        max_detections: int = MAX_DETECTIONS,
        device: str | int = "auto",
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.max_detections = max_detections

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model weights not found: {self.model_path}"
            )

        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")

        if not 0.0 <= self.iou <= 1.0:
            raise ValueError("iou must be between 0.0 and 1.0")

        if self.image_size <= 0:
            raise ValueError("image_size must be positive")

        if device == "auto":
            import torch

            self.device = 0 if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = YOLO(str(self.model_path))

    def detect(
        self,
        image: np.ndarray,
        confidence: float | None = None,
        iou: float | None = None,
        image_size: int | None = None,
        max_detections: int | None = None,
    ) -> list[Detection]:
        """Run YOLO inference on a BGR NumPy image and return clipped detections."""
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a NumPy array")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Image must have shape (H, W, 3) in BGR format")

        if image.size == 0:
            raise ValueError("Image must not be empty")

        conf_val = self.confidence if confidence is None else confidence
        iou_val = self.iou if iou is None else iou
        imgsz_val = self.image_size if image_size is None else image_size
        max_det_val = self.max_detections if max_detections is None else max_detections

        results = self.model.predict(
            source=image,
            conf=conf_val,
            iou=iou_val,
            imgsz=imgsz_val,
            device=self.device,
            max_det=max_det_val,
            verbose=False,
        )

        detections: list[Detection] = []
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

                conf_tensor = box.conf[0].cpu()
                conf_score = float(
                    conf_tensor.item()
                    if hasattr(conf_tensor, "item")
                    else conf_tensor
                )
                conf_score = max(0.0, min(1.0, conf_score))

                detections.append(
                    Detection(
                        bbox=(x1, y1, x2, y2),
                        confidence=conf_score,
                    )
                )

        detections.sort(key=lambda det: det.confidence, reverse=True)
        return detections


_detector = None


def detect_plates(image: np.ndarray) -> list[Detection]:
    """Convenience singleton wrapper for plate detection."""
    global _detector

    if _detector is None:
        _detector = LicensePlateDetector()

    return _detector.detect(image)
