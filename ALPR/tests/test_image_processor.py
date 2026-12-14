import numpy as np
import pytest

from src.core.image_processor import ImageProcessor
from src.models.schemas import Detection, PreprocessConfig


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
    assert processor.preprocess(bgr).shape == (8, 10, 3)
    with pytest.raises(ValueError):
        processor.preprocess(np.empty((0, 0), dtype=np.uint8))


def test_preprocess_with_steps_minimal_pipeline():
    processor = ImageProcessor()
    plate = np.tile(np.linspace(40, 210, 40, dtype=np.uint8), (20, 1))
    plate_bgr = np.stack([plate, plate, plate], axis=2)

    cfg = PreprocessConfig(
        enabled=True,
        use_clahe=True,
        clahe_clip_limit=2.0,
        use_denoise=True,
        scale_factor=2.0,
    )
    out, steps = processor.preprocess_with_steps(plate_bgr, cfg)
    assert out.shape == (40, 80, 3)
    assert [s.key for s in steps] == [
        "crop",
        "clahe",
        "denoise",
        "resize",
    ]


def test_preprocess_disabled_returns_raw_crop():
    processor = ImageProcessor()
    plate = np.full((12, 24, 3), 120, dtype=np.uint8)
    out, steps = processor.preprocess_with_steps(plate, PreprocessConfig(enabled=False))
    assert out.shape == (12, 24, 3)
    assert len(steps) == 1
    assert steps[0].key == "raw_crop"
