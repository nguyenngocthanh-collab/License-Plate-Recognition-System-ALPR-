import numpy as np
import pytest

from src.core.detector import LicensePlateDetector
from src.models.schemas import Detection


def test_detector_returns_detection_objects_and_clips_boxes(tmp_path, monkeypatch):
    weights = tmp_path / "model.pt"
    weights.touch()

    class Tensor:
        def __init__(self, values):
            self.values = values

        def __getitem__(self, index):
            return Tensor(self.values[index])

        def detach(self):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return self.values

        def item(self):
            return self.values

    class Box:
        xyxy = Tensor([[-2, 1, 15, 8]])
        conf = Tensor([0.87])

    class Model:
        def __init__(self, path):
            self.path = path

        def predict(self, **kwargs):
            assert kwargs["source"].shape == (10, 12, 3)
            return [type("Result", (), {"boxes": [Box()]})()]

    monkeypatch.setattr("src.core.detector.YOLO", Model)
    detector = LicensePlateDetector(weights, device="cpu")
    output = detector.detect(np.zeros((10, 12, 3), dtype=np.uint8))
    assert output == [Detection((0, 1, 12, 8), 0.87)]


def test_detector_rejects_bad_images(tmp_path, monkeypatch):
    weights = tmp_path / "model.pt"
    weights.touch()
    monkeypatch.setattr("src.core.detector.YOLO", lambda path: object())
    detector = LicensePlateDetector(weights, device="cpu")
    with pytest.raises(TypeError):
        detector.detect(None)
    with pytest.raises(ValueError):
        detector.detect(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        detector.detect(np.empty((0, 10, 3), dtype=np.uint8))


def test_detection_rejects_invalid_coordinates():
    with pytest.raises(ValueError):
        Detection((5, 1, 4, 8), 0.5)
