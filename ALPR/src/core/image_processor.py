import cv2
import numpy as np

from src.models.schemas import Detection


class ImageProcessor:
    """Crop and prepare detected plate regions for OCR."""

    def crop_plate(
        self, image: np.ndarray, bbox: Detection | tuple[int, int, int, int]
    ) -> np.ndarray | None:
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a NumPy array")
        if image.ndim not in (2, 3) or image.size == 0:
            raise ValueError("Image must be a non-empty grayscale or color image")
        coordinates = bbox.bbox if isinstance(bbox, Detection) else bbox
        if len(coordinates) != 4 or any(not isinstance(v, int) for v in coordinates):
            raise ValueError("bbox must contain four integer coordinates")
        x1, y1, x2, y2 = coordinates
        if x2 <= x1 or y2 <= y1:
            raise ValueError("bbox must have positive width and height")
        height, width = image.shape[:2]
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x1 >= x2 or y1 >= y2:
            return None
        return image[y1:y2, x1:x2].copy()

    def preprocess(self, plate: np.ndarray) -> np.ndarray:
        if not isinstance(plate, np.ndarray):
            raise TypeError("Plate must be a NumPy array")
        if plate.size == 0:
            raise ValueError("Plate must not be empty")
        if plate.ndim == 2:
            gray = plate
        elif plate.ndim == 3 and plate.shape[2] == 3:
            gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError("Plate must be grayscale or a 3-channel BGR image")
        return cv2.resize(
            gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC
        )
