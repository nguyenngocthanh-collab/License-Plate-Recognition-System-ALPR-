from collections.abc import Callable

import numpy as np

from src.core.detector import detect_plates
from src.core.image_processor import ImageProcessor
from src.core.ocr import EasyOCRReader
from src.models.schemas import Detection, RecognitionResult


class RecognitionService:
    """Orchestrate detection, plate preprocessing, and OCR."""

    def __init__(
        self,
        detector: Callable[[np.ndarray], list[Detection]] | object | None = None,
        image_processor: ImageProcessor | None = None,
        ocr: EasyOCRReader | None = None,
    ) -> None:
        self.detector = detector or detect_plates
        self.image_processor = image_processor or ImageProcessor()
        self.ocr = ocr or EasyOCRReader()

    def recognize(self, image: np.ndarray) -> list[RecognitionResult]:
        detections = (
            self.detector.detect(image)
            if hasattr(self.detector, "detect")
            else self.detector(image)
        )
        results: list[RecognitionResult] = []
        for detection in detections:
            try:
                crop = self.image_processor.crop_plate(image, detection)
                if crop is None:
                    results.append(RecognitionResult(detection, None, "Bounding box is outside the image"))
                    continue
                processed = self.image_processor.preprocess(crop)
                text = self.ocr.read(processed)
                results.append(RecognitionResult(detection, text))
            except Exception as error:
                results.append(RecognitionResult(detection, None, str(error)))
        return results
