import re
from typing import Any

import numpy as np
import torch
import easyocr


class EasyOCRReader:
    """EasyOCR adapter that returns normalized uppercase alphanumeric text."""

    def __init__(self, reader: Any | None = None) -> None:
        self.reader = reader or easyocr.Reader(["en"], gpu=torch.cuda.is_available())

    def read(self, image: np.ndarray) -> str | None:
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a NumPy array")
        if image.size == 0:
            raise ValueError("Image must not be empty")
        if image.ndim not in (2, 3):
            raise ValueError("Image must be grayscale or color")
        results = self.reader.readtext(image)
        if not results:
            return None
        ordered = sorted(results, key=lambda item: (item[0][0][1], item[0][0][0]))
        normalized = re.sub(r"[^A-Za-z0-9]", "", "".join(item[1] for item in ordered))
        return normalized.upper() or None
