
import cv2
import numpy as np

from numbers import Real
from src.models.schemas import Detection


class ImageProcessor:
    """Crop and prepare detected plate regions for OCR."""

    def crop_plate(
        self,
        image: np.ndarray,
        bbox: Detection | tuple[int, int, int, int],
        padding_x: float = 0.08,
        padding_y: float = 0.15
    ) -> np.ndarray | None:

        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a NumPy array")

        if image.ndim not in (2, 3) or image.size == 0:
            raise ValueError("Invalid input image")

        coordinates = bbox.bbox if isinstance(bbox, Detection) else bbox

        if len(coordinates) != 4:
            raise ValueError("bbox must contain four coordinates")

        if not all(
            isinstance(v, Real) and np.isfinite(v)
            for v in coordinates
        ):
            raise ValueError("bbox coordinates must be finite numbers")

        x1, y1, x2, y2 = map(int, coordinates)

        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid bounding box")

        height, width = image.shape[:2]

        # Add padding around the detected plate.
        pad_x = int((x2 - x1) * padding_x)
        pad_y = int((y2 - y1) * padding_y)

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(width, x2 + pad_x)
        y2 = min(height, y2 + pad_y)

        if x2 <= x1 or y2 <= y1:
            return None

        return image[y1:y2, x1:x2].copy()

    def preprocess(self, plate: np.ndarray) -> np.ndarray:
        """Enhance plate image before OCR."""

        if not isinstance(plate, np.ndarray):
            raise TypeError("Plate must be a NumPy array")

        if plate.size == 0:
            raise ValueError("Plate must not be empty")

        if plate.ndim == 2:
            gray = plate.copy()

        elif plate.ndim == 3 and plate.shape[2] == 3:
            gray = cv2.cvtColor(
                plate, cv2.COLOR_BGR2GRAY
            )

        else:
            raise ValueError("Plate must be grayscale or BGR")

        # Improve local contrast.
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )
        enhanced = clahe.apply(gray)

        # Reduce noise while preserving character edges.
        denoised = cv2.bilateralFilter(
            enhanced, 7, 50, 50
        )

        # Enlarge image for better OCR recognition.
        resized = cv2.resize(
            denoised,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_CUBIC
        )

        return np.ascontiguousarray(resized)

