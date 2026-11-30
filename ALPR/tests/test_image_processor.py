import numpy as np
import pytest

from src.core.image_processor import ImageProcessor
from src.models.schemas import Detection


def test_crop_clips_bounds_and_preserves_original():
    image = np.zeros((10, 12, 3), dtype=np.uint8)
    image[2:8, 3:10] = (1, 2, 3)
    original = image.copy()
    crop = ImageProcessor().crop_plate(image, (-1, 2, 6, 8))
    assert crop.shape == (6, 6, 3)
    crop[:] = 0
    assert np.array_equal(image, original)
    assert ImageProcessor().crop_plate(image, (20, 20, 25, 25)) is None


def test_crop_accepts_shared_detection():
    image = np.ones((8, 9, 3), dtype=np.uint8)
    assert ImageProcessor().crop_plate(image, Detection((1, 2, 5, 7), 0.9)).shape == (5, 4, 3)


def test_preprocess_grayscale_and_color():
    processor = ImageProcessor()
    gray = np.zeros((4, 5), dtype=np.uint8)
    bgr = np.zeros((4, 5, 3), dtype=np.uint8)
    assert processor.preprocess(gray).shape == (8, 10)
    assert processor.preprocess(bgr).shape == (8, 10)
    with pytest.raises(ValueError):
        processor.preprocess(np.empty((0, 0), dtype=np.uint8))
