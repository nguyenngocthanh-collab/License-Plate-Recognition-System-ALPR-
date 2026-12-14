from numbers import Real

import cv2
import numpy as np

from src.models.schemas import (
    Detection,
    ImageMetrics,
    PreprocessConfig,
    PreprocessStep,
)


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError("Image must be grayscale or 3-channel BGR")


def compute_image_metrics(image: np.ndarray) -> ImageMetrics:
    """Compute basic digital image processing quality metrics."""
    gray = _to_gray(image)
    height, width = gray.shape[:2]

    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist_int = tuple(int(v) for v in hist)

    total_pixels = max(1, gray.size)
    probs = hist / total_pixels
    nonzero = probs[probs > 0]
    entropy = float(-np.sum(nonzero * np.log2(nonzero)))

    return ImageMetrics(
        width=width,
        height=height,
        mean_brightness=float(np.mean(gray)),
        contrast_std=float(np.std(gray)),
        sharpness_laplacian=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        entropy=entropy,
        histogram=hist_int,
    )


class ImageProcessor:
    """Crop and apply a single minimal preprocessing pipeline (CLAHE + optional Bilateral + Bicubic)."""

    def crop_plate(
        self,
        image: np.ndarray,
        bbox: Detection | tuple[int, int, int, int],
        padding_x: float = 0.0,
        padding_y: float = 0.0,
    ) -> np.ndarray | None:
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a NumPy array")
        if image.ndim not in (2, 3) or image.size == 0:
            raise ValueError("Invalid input image")

        coordinates = bbox.bbox if isinstance(bbox, Detection) else bbox
        if len(coordinates) != 4:
            raise ValueError("bbox must contain four coordinates")
        if not all(isinstance(v, Real) and np.isfinite(v) for v in coordinates):
            raise ValueError("bbox coordinates must be finite numbers")

        x1, y1, x2, y2 = map(int, coordinates)
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid bounding box")

        height, width = image.shape[:2]
        pad_x = int((x2 - x1) * max(0.0, padding_x))
        pad_y = int((y2 - y1) * max(0.0, padding_y))

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(width, x2 + pad_x)
        y2 = min(height, y2 + pad_y)
        if x2 <= x1 or y2 <= y1:
            return None

        return image[y1:y2, x1:x2].copy()

    def preprocess(
        self,
        plate: np.ndarray,
        config: PreprocessConfig | None = None,
    ) -> np.ndarray:
        """Enhance plate image before OCR and return final NumPy array."""
        final_image, _ = self.preprocess_with_steps(plate, config=config)
        return final_image

    def preprocess_with_steps(
        self,
        plate: np.ndarray,
        config: PreprocessConfig | None = None,
    ) -> tuple[np.ndarray, list[PreprocessStep]]:
        """Run clean single-path preprocessing and return final image + step snapshots."""
        if not isinstance(plate, np.ndarray):
            raise TypeError("Plate must be a NumPy array")
        if plate.size == 0:
            raise ValueError("Plate must not be empty")
        if plate.ndim not in (2, 3) or (plate.ndim == 3 and plate.shape[2] != 3):
            raise ValueError("Plate must be grayscale or BGR")

        cfg = config or PreprocessConfig()
        steps: list[PreprocessStep] = []

        if not cfg.enabled:
            raw = np.ascontiguousarray(plate.copy())
            steps.append(
                PreprocessStep(
                    key="raw_crop",
                    title="Ảnh gốc (Không tiền xử lý)",
                    description="Giữ nguyên ảnh biển số đầu vào, bỏ qua tiền xử lý.",
                    image=raw,
                    metrics=compute_image_metrics(raw),
                )
            )
            return raw, steps

        current = plate.copy()
        steps.append(
            PreprocessStep(
                key="crop",
                title="1. Ảnh biển số đầu vào",
                description=f"Kích thước gốc {current.shape[1]}×{current.shape[0]} px.",
                image=current.copy(),
                metrics=compute_image_metrics(current),
            )
        )

        if cfg.use_clahe:
            clip = max(0.5, float(cfg.clahe_clip_limit))
            clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
            if current.ndim == 3:
                lab = cv2.cvtColor(current, cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = clahe.apply(lab[:, :, 0])
                current = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            else:
                current = clahe.apply(current)
            steps.append(
                PreprocessStep(
                    key="clahe",
                    title="2. Cân bằng tương phản CLAHE",
                    description=f"CLAHE trên kênh độ sáng L* (clipLimit={clip:.1f}, grid=8×8).",
                    image=current.copy(),
                    metrics=compute_image_metrics(current),
                )
            )

        if cfg.use_denoise:
            current = cv2.bilateralFilter(current, d=5, sigmaColor=35.0, sigmaSpace=35.0)
            steps.append(
                PreprocessStep(
                    key="denoise",
                    title="3. Khử nhiễu giữ cạnh (Bilateral)",
                    description="Lọc Bilateral nhẹ (d=5, σ=35) làm mịn nền nhưng giữ nét ký tự.",
                    image=current.copy(),
                    metrics=compute_image_metrics(current),
                )
            )

        scale = max(1.0, float(cfg.scale_factor))
        if abs(scale - 1.0) > 1e-6:
            current = cv2.resize(current, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            steps.append(
                PreprocessStep(
                    key="resize",
                    title="Phóng đại Bicubic",
                    description=f"Phóng đại ×{scale:.1f} bằng nội suy INTER_CUBIC ({current.shape[1]}×{current.shape[0]} px).",
                    image=current.copy(),
                    metrics=compute_image_metrics(current),
                )
            )

        return np.ascontiguousarray(current), steps
