import numpy as np

from src.models.schemas import Detection, RecognitionResult
from src.services.recognition_service import RecognitionService


class Detector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, image):
        return self.detections


class Processor:
    def crop_plate(self, image, detection):
        return np.ones((5, 10, 3), dtype=np.uint8)

    def preprocess(self, crop):
        return crop


class OCR:
    def __init__(self, texts):
        self.texts = iter(texts)

    def read(self, image):
        value = next(self.texts)
        if isinstance(value, Exception):
            raise value
        return value


def test_service_runs_all_stages_for_every_detection():
    detections = [Detection((0, 0, 2, 2), 0.9), Detection((2, 2, 4, 4), 0.8)]
    service = RecognitionService(Detector(detections), Processor(), OCR(["AB123", None]))
    assert service.recognize(np.ones((5, 5, 3), dtype=np.uint8)) == [
        RecognitionResult(detections[0], "AB123"), RecognitionResult(detections[1], None)
    ]


def test_service_handles_no_detections_and_ocr_failure():
    image = np.ones((5, 5, 3), dtype=np.uint8)
    assert RecognitionService(Detector([]), Processor(), OCR([])).recognize(image) == []
    detection = Detection((0, 0, 2, 2), 0.9)
    output = RecognitionService(Detector([detection]), Processor(), OCR([RuntimeError("ocr failed")])).recognize(image)
    assert output[0].text is None
    assert output[0].error == "ocr failed"
