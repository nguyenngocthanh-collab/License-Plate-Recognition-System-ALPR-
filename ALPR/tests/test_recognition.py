import numpy as np

from src.models.schemas import (
    DetectorConfig,
    Detection,
    OCRConfig,
    OCRDetail,
    PreprocessConfig,
    RecognitionResult,
)
from src.services.recognition_service import RecognitionService


class Detector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, image):
        return self.detections


class Processor:
    def crop_plate(self, image, detection, padding_x=0.0, padding_y=0.0):
        return np.ones((5, 10, 3), dtype=np.uint8)

    def preprocess(self, crop):
        return crop

    def preprocess_with_steps(self, crop, config=None):
        return crop, []


class OCR:
    def __init__(self, texts):
        self.texts = iter(texts)

    def read(self, image):
        value = next(self.texts)
        if isinstance(value, Exception):
            raise value
        return value

    def read_detailed(self, image, config=None):
        value = self.read(image)
        return OCRDetail(
            raw_text=value,
            normalized_text=value,
            final_text=value,
            avg_confidence=0.9 if value else 0.0,
        )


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


def test_service_detailed_trace_and_baseline():
    detections = [Detection((0, 0, 4, 4), 0.95)]
    service = RecognitionService(Detector(detections), Processor(), OCR(["30A56789", "30A5678"]))
    trace = service.recognize_detailed(
        np.ones((10, 10, 3), dtype=np.uint8),
        detector_config=DetectorConfig(),
        preprocess_config=PreprocessConfig(),
        ocr_config=OCRConfig(),
    )
    assert len(trace.plate_traces) == 1
    assert trace.plate_traces[0].final_text == "30A56789"
    detail, elapsed_ms, err = service.run_ocr_baseline(np.ones((5, 10, 3), dtype=np.uint8))
    assert err is None
    assert elapsed_ms >= 0.0
    assert detail is not None and detail.final_text == "30A5678"
