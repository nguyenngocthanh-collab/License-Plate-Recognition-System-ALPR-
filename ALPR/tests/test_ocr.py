import numpy as np
import pytest

from src.core.ocr import EasyOCRReader


class Reader:
    def __init__(self, output):
        self.output = output

    def readtext(self, image):
        return self.output


def test_ocr_normalizes_and_orders_text():
    left = ([[0, 0], [5, 0], [5, 5], [0, 5]], "ab-12", 0.9)
    right = ([[6, 0], [10, 0], [10, 5], [6, 5]], "c 34", 0.9)
    ocr = EasyOCRReader(reader=Reader([right, left]))
    assert ocr.read(np.ones((10, 20), dtype=np.uint8)) == "AB12C34"


def test_ocr_returns_none_for_empty_or_non_alphanumeric_result():
    image = np.ones((5, 5), dtype=np.uint8)
    assert EasyOCRReader(reader=Reader([])).read(image) is None
    assert EasyOCRReader(reader=Reader([([[0, 0]], "---", 0.5)])).read(image) is None


def test_ocr_rejects_empty_image():
    with pytest.raises(ValueError):
        EasyOCRReader(reader=Reader([])).read(np.empty((0, 0), dtype=np.uint8))
