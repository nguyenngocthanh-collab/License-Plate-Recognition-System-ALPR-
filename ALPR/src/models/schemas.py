from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Detection:
    """A detected license plate bounding box and model confidence."""

    bbox: tuple[int, int, int, int]
    confidence: float

    def __post_init__(self) -> None:
        if len(self.bbox) != 4:
            raise ValueError("bbox must contain (x1, y1, x2, y2)")
        x1, y1, x2, y2 = self.bbox
        if any(not isinstance(value, int) for value in self.bbox):
            raise TypeError("bbox coordinates must be integers")
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            raise ValueError("bbox must be a non-empty, non-negative rectangle")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class RecognitionResult:
    """OCR result associated with one detected license plate."""

    detection: Detection
    text: str | None
    error: str | None = None


@dataclass(slots=True)
class DetectorConfig:
    """Configurable parameters for YOLO license plate detection."""

    confidence: float = 0.25
    iou: float = 0.45
    image_size: int = 640
    max_detections: int = 20


@dataclass(slots=True)
class PreprocessConfig:
    """Minimal, single-method-per-stage plate preprocessing parameters."""

    enabled: bool = True
    padding_x: float = 0.04
    padding_y: float = 0.06
    use_clahe: bool = True
    clahe_clip_limit: float = 2.0
    use_denoise: bool = False
    scale_factor: float = 2.0


@dataclass(slots=True)
class OCRConfig:
    """Configurable parameters for Fast Plate OCR reading and VN post-processing."""

    min_confidence: float = 0.15
    normalize_output: bool = True
    fix_vn_confusions: bool = True
    plate_format: str = "auto"


@dataclass(frozen=True, slots=True)
class ImageMetrics:
    """Quantitative image quality metrics for evaluating preprocessing effects."""

    width: int
    height: int
    mean_brightness: float
    contrast_std: float
    sharpness_laplacian: float
    entropy: float
    histogram: tuple[int, ...]


@dataclass(slots=True)
class PreprocessStep:
    """Snapshot of a single image processing stage with its metrics."""

    key: str
    title: str
    description: str
    image: Any
    metrics: ImageMetrics
    extra_info: str | None = None


@dataclass(frozen=True, slots=True)
class OCRBoxResult:
    """Optional text region box (kept for schema compatibility)."""

    bbox_points: tuple[tuple[int, int], ...]
    raw_text: str
    confidence: float
    center_x: float
    center_y: float


@dataclass(slots=True)
class OCRDetail:
    """Detailed OCR output including raw text, per-character confidences, and post-processing notes."""

    raw_text: str | None
    normalized_text: str | None
    final_text: str | None
    avg_confidence: float
    boxes: list[OCRBoxResult] = field(default_factory=list)
    char_confidences: list[tuple[str, float]] = field(default_factory=list)
    postprocess_notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class PlatePipelineTrace:
    """Full step-by-step execution trace for a single detected plate."""

    plate_index: int
    detection: Detection
    cropped_plate: Any
    preprocess_steps: list[PreprocessStep]
    preprocessed_plate: Any
    ocr_detail: OCRDetail | None
    final_text: str | None
    preprocess_time_ms: float
    ocr_time_ms: float
    rectification: Any = None
    error: str | None = None


@dataclass(slots=True)
class PipelineTrace:
    """Complete ALPR pipeline trace across detection, rectification, preprocessing, and OCR."""

    detections: list[Detection]
    yolo_time_ms: float
    total_time_ms: float
    plate_traces: list[PlatePipelineTrace]
    results: list[RecognitionResult]
