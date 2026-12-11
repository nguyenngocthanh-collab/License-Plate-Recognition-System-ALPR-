import inspect
import time
from typing import Any

import numpy as np

from src.core.detector import LicensePlateDetector
from src.core.image_processor import ImageProcessor
from src.core.ocr import EasyOCRReader
from src.models.schemas import (
    Detection,
    DetectorConfig,
    OCRConfig,
    OCRDetail,
    PipelineTrace,
    PlatePipelineTrace,
    PreprocessConfig,
    RecognitionResult,
)


class RecognitionService:
    """Coordinate YOLO detection, image preprocessing, and EasyOCR recognition."""

    def __init__(
        self,
        detector: Any | None = None,
        image_processor: ImageProcessor | None = None,
        ocr_reader: EasyOCRReader | None = None,
    ) -> None:
        self.detector = detector if detector is not None else LicensePlateDetector()
        self.image_processor = (
            image_processor if image_processor is not None else ImageProcessor()
        )
        self.ocr_reader = ocr_reader if ocr_reader is not None else EasyOCRReader()

    def detect_plates(
        self, image: np.ndarray, config: DetectorConfig | None = None
    ) -> list[Detection]:
        """Run stage-1 plate detection with optional detector configuration."""
        detect_fn = (
            self.detector.detect
            if hasattr(self.detector, "detect")
            else self.detector
        )
        if config is None:
            return list(detect_fn(image))

        kwargs = {
            "confidence": config.confidence,
            "iou": config.iou,
            "image_size": config.image_size,
            "max_detections": config.max_detections,
        }
        try:
            params = inspect.signature(detect_fn).parameters
            supported = {k: v for k, v in kwargs.items() if k in params}
            return list(detect_fn(image, **supported))
        except (TypeError, ValueError):
            return list(detect_fn(image))

    def recognize(self, image: np.ndarray) -> list[RecognitionResult]:
        """Run default recognition pipeline and return RecognitionResult per detection."""
        detections = self.detect_plates(image)
        if not detections:
            return []

        results: list[RecognitionResult] = []
        for detection in detections:
            try:
                plate = self.image_processor.crop_plate(image, detection)
                if plate is None or plate.size == 0:
                    results.append(
                        RecognitionResult(
                            detection=detection,
                            text=None,
                            error="Empty cropped plate region",
                        )
                    )
                    continue

                processed = self.image_processor.preprocess(plate)
                text = self.ocr_reader.read(processed)
                results.append(RecognitionResult(detection=detection, text=text))
            except Exception as exc:
                results.append(
                    RecognitionResult(
                        detection=detection,
                        text=None,
                        error=str(exc),
                    )
                )

        return results

    def recognize_detailed(
        self,
        image: np.ndarray,
        detector_config: DetectorConfig | None = None,
        preprocess_config: PreprocessConfig | None = None,
        ocr_config: OCRConfig | None = None,
    ) -> PipelineTrace:
        """Run full configurable ALPR pipeline and capture step-by-step trace."""
        t_start = time.perf_counter()

        det_cfg = detector_config or DetectorConfig()
        prep_cfg = preprocess_config or PreprocessConfig()
        ocr_cfg = ocr_config or OCRConfig()

        t_yolo_start = time.perf_counter()
        detections = self.detect_plates(image, det_cfg)
        yolo_time_ms = (time.perf_counter() - t_yolo_start) * 1000.0

        plate_traces: list[PlatePipelineTrace] = []
        results: list[RecognitionResult] = []

        for idx, detection in enumerate(detections, start=1):
            cropped: np.ndarray | None = None
            steps = []
            preprocessed: np.ndarray | None = None
            ocr_detail: OCRDetail | None = None
            final_text: str | None = None
            prep_time_ms = 0.0
            ocr_time_ms = 0.0
            error_msg: str | None = None

            try:
                t_prep_start = time.perf_counter()
                cropped = self.image_processor.crop_plate(
                    image,
                    detection,
                    padding_x=prep_cfg.padding_x,
                    padding_y=prep_cfg.padding_y,
                )
                if cropped is None or cropped.size == 0:
                    error_msg = "Không thể cắt vùng biển số hợp lệ."
                    prep_time_ms = (time.perf_counter() - t_prep_start) * 1000.0
                else:
                    preprocessed, steps = self.image_processor.preprocess_with_steps(
                        cropped, config=prep_cfg
                    )
                    prep_time_ms = (time.perf_counter() - t_prep_start) * 1000.0

                    t_ocr_start = time.perf_counter()
                    ocr_detail = self.ocr_reader.read_detailed(
                        preprocessed, config=ocr_cfg
                    )
                    ocr_time_ms = (time.perf_counter() - t_ocr_start) * 1000.0
                    final_text = ocr_detail.final_text
            except Exception as exc:
                error_msg = str(exc)

            results.append(
                RecognitionResult(
                    detection=detection,
                    text=final_text,
                    error=error_msg,
                )
            )
            plate_traces.append(
                PlatePipelineTrace(
                    plate_index=idx,
                    detection=detection,
                    cropped_plate=cropped,
                    preprocess_steps=steps,
                    preprocessed_plate=preprocessed,
                    ocr_detail=ocr_detail,
                    final_text=final_text,
                    preprocess_time_ms=prep_time_ms,
                    ocr_time_ms=ocr_time_ms,
                    error=error_msg,
                )
            )

        total_time_ms = (time.perf_counter() - t_start) * 1000.0
        return PipelineTrace(
            detections=detections,
            yolo_time_ms=yolo_time_ms,
            total_time_ms=total_time_ms,
            plate_traces=plate_traces,
            results=results,
        )

    def run_ocr_baseline(
        self,
        cropped_plate: np.ndarray,
        ocr_config: OCRConfig | None = None,
    ) -> tuple[OCRDetail | None, float, str | None]:
        """Run OCR directly on raw cropped plate (no preprocessing) for A/B comparison."""
        t_start = time.perf_counter()
        try:
            detail = self.ocr_reader.read_detailed(cropped_plate, config=ocr_config)
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            return detail, elapsed_ms, None
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            return None, elapsed_ms, str(exc)
