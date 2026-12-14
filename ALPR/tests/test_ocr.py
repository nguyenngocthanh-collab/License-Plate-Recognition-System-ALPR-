from types import SimpleNamespace

import numpy as np
import pytest

from src.core.ocr import PlateOCRReader
from src.models.schemas import OCRConfig


class FakeRecognizer:
    def __init__(self, predictions):
        self.predictions = predictions
        self.config = SimpleNamespace(pad_char="_")
        self.last_image = None

    def run(self, image, return_confidence=True):
        self.last_image = image
        return self.predictions


def test_ocr_reads_plate_and_strips_padding():
    pred = SimpleNamespace(
        plate="51F79512__",
        char_probs=np.array([0.99, 0.98, 0.97, 0.99, 0.98, 0.96, 0.99, 0.99, 1.0, 1.0]),
        region="Vietnam",
        region_prob=0.99,
    )
    rec = FakeRecognizer([pred])
    ocr = PlateOCRReader(recognizer=rec)
    detail = ocr.read_detailed(np.ones((32, 96, 3), dtype=np.uint8))
    assert detail.raw_text == "51F79512"
    assert detail.final_text == "51F79512"
    assert len(detail.char_confidences) == 8
    assert detail.avg_confidence > 0.95
    assert rec.last_image.shape == (32, 96, 3)


def test_ocr_accepts_grayscale_and_converts_to_rgb():
    pred = SimpleNamespace(plate="30A5204", char_probs=np.ones(7) * 0.95)
    rec = FakeRecognizer([pred])
    ocr = PlateOCRReader(recognizer=rec)
    assert ocr.read(np.ones((24, 64), dtype=np.uint8)) == "30A5204"
    assert rec.last_image.shape == (24, 64, 3)


def test_ocr_returns_none_for_empty_predictions():
    image = np.ones((10, 20, 3), dtype=np.uint8)
    assert PlateOCRReader(recognizer=FakeRecognizer([])).read(image) is None
    empty_pred = SimpleNamespace(plate="____", char_probs=np.ones(4))
    assert PlateOCRReader(recognizer=FakeRecognizer([empty_pred])).read(image) is None


def test_ocr_rejects_empty_image():
    with pytest.raises(ValueError):
        PlateOCRReader(recognizer=FakeRecognizer([])).read(np.empty((0, 0), dtype=np.uint8))


def test_ocr_fixes_z_and_2_by_position_and_preserves_9char_moto():
    # 8-char car plate: pos 0-1 Z->2, pos 2 2->Z, pos 3 Z->2
    pred_car = SimpleNamespace(plate="Z92Z1234", char_probs=np.ones(8) * 0.95)
    ocr_car = PlateOCRReader(recognizer=FakeRecognizer([pred_car]))
    detail_car = ocr_car.read_detailed(
        np.ones((20, 40, 3), dtype=np.uint8),
        config=OCRConfig(fix_vn_confusions=True, plate_format="car_1_letter"),
    )
    assert detail_car.final_text == "29Z21234"

    # 9-char moto plate in auto mode: keeps pos 3 whether digit (37M107918) or letter (17AE01789)
    pred_moto = SimpleNamespace(plate="37M107918", char_probs=np.ones(9) * 0.95)
    ocr_moto = PlateOCRReader(recognizer=FakeRecognizer([pred_moto]))
    assert ocr_moto.read(
        np.ones((40, 40, 3), dtype=np.uint8),
        config=OCRConfig(fix_vn_confusions=True, plate_format="auto"),
    ) == "37M107918"
