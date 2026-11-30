from dataclasses import dataclass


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
