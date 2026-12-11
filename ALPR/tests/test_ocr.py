import numpy as np
import pytest

from src.core.ocr import EasyOCRReader
from src.models.schemas import OCRConfig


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


def test_ocr_detailed_keeps_format_and_fixes_vn_confusions():
    top = ([[0, 0], [10, 0], [10, 5], [0, 5]], "29-81", 0.85)
    bottom = ([[0, 10], [10, 10], [10, 15], [0, 15]], "456.7O", 0.92)
    ocr = EasyOCRReader(reader=Reader([bottom, top]))

    raw_fmt = ocr.read_detailed(
        np.ones((20, 20), dtype=np.uint8),
        config=OCRConfig(normalize_output=False, fix_vn_confusions=False),
    )
    assert raw_fmt.final_text == "29-81 456.7O"
    assert len(raw_fmt.boxes) == 2

    fixed = ocr.read_detailed(
        np.ones((20, 20), dtype=np.uint8),
        config=OCRConfig(normalize_output=True, fix_vn_confusions=True),
    )
    assert fixed.final_text == "29B145670"


def test_ocr_fixes_z_and_2_by_position():
    # Pos 0-1 (province) should turn Z->2; pos 2 (series) turns 2->Z; pos 3+ on 8-char car turns Z->2
    row = ([[0, 0], [20, 0], [20, 10], [0, 10]], "Z92Z1234", 0.90)
    ocr = EasyOCRReader(reader=Reader([row]))
    detail = ocr.read_detailed(
        np.ones((20, 40), dtype=np.uint8),
        config=OCRConfig(normalize_output=True, fix_vn_confusions=True, plate_format="car_1_letter"),
    )
    assert detail.final_text == "29Z21234"
