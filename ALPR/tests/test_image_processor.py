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
    assert processor.preprocess(bgr).shape == (8, 10)
    with pytest.raises(ValueError):
        processor.preprocess(np.empty((0, 0), dtype=np.uint8))


def test_preprocess_with_steps_all_dip_filters():
    processor = ImageProcessor()
    plate = np.tile(np.linspace(40, 210, 40, dtype=np.uint8), (20, 1))
    plate_bgr = np.stack([plate, plate, plate], axis=2)

    cfg = PreprocessConfig(
        enabled=True,
        color_mode="gray",
        denoise_method="gaussian",
        denoise_kernel=3,
        contrast_method="gamma",
        gamma=0.7,
        sharpen_method="unsharp",
        sharpen_strength=1.0,
        threshold_method="otsu",
        scale_factor=2.0,
        interpolation="cubic",
    )
    out, steps = processor.preprocess_with_steps(plate_bgr, cfg)
    assert out.shape == (40, 80)
    assert [s.key for s in steps] == [
        "crop",
        "color",
        "denoise",
        "contrast",
        "sharpen",
        "threshold",
        "resize",
    ]
    assert steps[5].extra_info is not None and "Otsu" in steps[5].extra_info


def test_preprocess_disabled_returns_raw_crop():
    processor = ImageProcessor()
    plate = np.full((12, 24, 3), 120, dtype=np.uint8)
    out, steps = processor.preprocess_with_steps(plate, PreprocessConfig(enabled=False))
    assert out.shape == (12, 24, 3)
    assert len(steps) == 1
    assert steps[0].key == "raw_crop"


def test_segment_plate_characters_extracts_characters():
    import cv2
    from src.core.visualizer import segment_plate_characters

    plate = np.full((80, 260), 240, dtype=np.uint8)
    cv2.putText(plate, "30A56", (15, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 15, 4, cv2.LINE_AA)
    annotated, chars = segment_plate_characters(plate)
    assert annotated.shape == (80, 260, 3)
    assert len(chars) >= 5
