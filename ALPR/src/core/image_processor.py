from numbers import Real

import cv2
import numpy as np

from src.models.schemas import (
    Detection,
    ImageMetrics,
    PreprocessConfig,
    PreprocessStep,
)


INTERPOLATION_MAP = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
}


def _ensure_odd(value: int, minimum: int = 3) -> int:
    value = max(minimum, int(value))
    return value if value % 2 == 1 else value + 1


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

    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    sharpness_laplacian = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    return ImageMetrics(
        width=width,
        height=height,
        mean_brightness=mean_brightness,
        contrast_std=contrast_std,
        sharpness_laplacian=sharpness_laplacian,
        entropy=entropy,
        histogram=hist_int,
    )


class ImageProcessor:
    """Crop and apply configurable digital image processing to license plates."""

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

        if not all(
            isinstance(v, Real) and np.isfinite(v)
            for v in coordinates
        ):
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
        """Run configurable DIP pipeline and return final image + per-step snapshots."""
        if not isinstance(plate, np.ndarray):
            raise TypeError("Plate must be a NumPy array")

        if plate.size == 0:
            raise ValueError("Plate must not be empty")

        if plate.ndim not in (2, 3) or (plate.ndim == 3 and plate.shape[2] != 3):
            raise ValueError("Plate must be grayscale or BGR")

        if config is None:
            cfg = PreprocessConfig(border_margin=0)
        else:
            cfg = config
        steps: list[PreprocessStep] = []

        if not cfg.enabled:
            raw = np.ascontiguousarray(plate.copy())
            steps.append(
                PreprocessStep(
                    key="raw_crop",
                    title="Ảnh cắt gốc (Không tiền xử lý)",
                    description="Giữ nguyên vùng cắt từ YOLO, bỏ qua toàn bộ tiền xử lý.",
                    image=raw,
                    metrics=compute_image_metrics(raw),
                )
            )
            return raw, steps

        steps.append(
            PreprocessStep(
                key="crop",
                title="1. Vùng cắt gốc (ROI)",
                description=f"Ảnh cắt từ bounding box (padding X={cfg.padding_x:.0%}, Y={cfg.padding_y:.0%}).",
                image=plate.copy(),
                metrics=compute_image_metrics(plate),
            )
        )

        current, color_desc = self._apply_color_conversion(plate, cfg.color_mode)
        steps.append(
            PreprocessStep(
                key="color",
                title="2. Chuyển không gian màu",
                description=color_desc,
                image=current.copy(),
                metrics=compute_image_metrics(current),
            )
        )

        if cfg.denoise_method != "none":
            current, denoise_desc = self._apply_denoise(current, cfg)
            steps.append(
                PreprocessStep(
                    key="denoise",
                    title="3. Khử nhiễu & Làm mịn",
                    description=denoise_desc,
                    image=current.copy(),
                    metrics=compute_image_metrics(current),
                )
            )

        if cfg.contrast_method != "none":
            current, contrast_desc = self._apply_contrast(current, cfg)
            steps.append(
                PreprocessStep(
                    key="contrast",
                    title="4. Tăng cường tương phản",
                    description=contrast_desc,
                    image=current.copy(),
                    metrics=compute_image_metrics(current),
                )
            )

        if cfg.sharpen_method != "none" and cfg.sharpen_strength > 0:
            current, sharpen_desc = self._apply_sharpen(current, cfg)
            steps.append(
                PreprocessStep(
                    key="sharpen",
                    title="5. Làm sắc nét biên ký tự",
                    description=sharpen_desc,
                    image=current.copy(),
                    metrics=compute_image_metrics(current),
                )
            )

        if cfg.threshold_method != "none":
            current, thresh_desc, extra = self._apply_threshold(current, cfg)
            steps.append(
                PreprocessStep(
                    key="threshold",
                    title="6. Phân ngưỡng nhị phân hóa",
                    description=thresh_desc,
                    image=current.copy(),
                    metrics=compute_image_metrics(current),
                    extra_info=extra,
                )
            )

        if cfg.morphology_method != "none":
            current, morph_desc = self._apply_morphology(current, cfg)
            steps.append(
                PreprocessStep(
                    key="morphology",
                    title="7. Phép toán hình thái học",
                    description=morph_desc,
                    image=current.copy(),
                    metrics=compute_image_metrics(current),
                )
            )

        current, resize_desc = self._apply_resize(current, cfg)
        if cfg.border_margin > 0:
            m = int(cfg.border_margin)
            border_val = 255 if current.ndim == 2 else (255, 255, 255)
            # Replicate edge pixels to avoid cutting off border digits for CRAFT.
            current = cv2.copyMakeBorder(
                current, m, m, m, m, cv2.BORDER_REPLICATE, value=border_val
            )
            resize_desc += f" + đệm viền an toàn {m} px."

        steps.append(
            PreprocessStep(
                key="resize",
                title="8. Phóng đại & Đệm viền",
                description=resize_desc,
                image=current.copy(),
                metrics=compute_image_metrics(current),
            )
        )

        return np.ascontiguousarray(current), steps

    def _apply_color_conversion(
        self, plate: np.ndarray, color_mode: str
    ) -> tuple[np.ndarray, str]:
        if plate.ndim == 2:
            return plate.copy(), "Ảnh đã ở thang độ xám (Grayscale)."

        if color_mode == "bgr":
            return plate.copy(), "Giữ nguyên ảnh màu 3 kênh BGR."
        if color_mode == "lab_l":
            lab = cv2.cvtColor(plate, cv2.COLOR_BGR2LAB)
            return lab[:, :, 0], "Tách kênh độ sáng L* trong không gian CIE LAB."
        if color_mode == "hsv_v":
            hsv = cv2.cvtColor(plate, cv2.COLOR_BGR2HSV)
            return hsv[:, :, 2], "Tách kênh cường độ sáng V trong không gian HSV."

        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        return gray, "Chuyển BGR -> Grayscale (0.299R + 0.587G + 0.114B)."

    def _apply_denoise(
        self, image: np.ndarray, cfg: PreprocessConfig
    ) -> tuple[np.ndarray, str]:
        method = cfg.denoise_method
        if method == "gaussian":
            k = _ensure_odd(cfg.denoise_kernel, 3)
            out = cv2.GaussianBlur(image, (k, k), sigmaX=max(0.1, cfg.gaussian_sigma))
            return out, f"Lọc Gaussian Blur (kernel={k}×{k}, σ={cfg.gaussian_sigma:.1f})."

        if method == "median":
            k = _ensure_odd(cfg.denoise_kernel, 3)
            out = cv2.medianBlur(image, k)
            return out, f"Lọc trung vị Median Filter (kernel={k}×{k}) khử nhiễu muối tiêu."

        if method == "bilateral":
            d = max(1, int(cfg.bilateral_d))
            out = cv2.bilateralFilter(
                image,
                d=d,
                sigmaColor=max(1.0, cfg.bilateral_sigma_color),
                sigmaSpace=max(1.0, cfg.bilateral_sigma_space),
            )
            return (
                out,
                f"Lọc Bilateral Filter (d={d}, σColor={cfg.bilateral_sigma_color:.0f}, "
                f"σSpace={cfg.bilateral_sigma_space:.0f}) làm mịn giữ cạnh.",
            )

        return image.copy(), "Không khử nhiễu."

    def _apply_contrast(
        self, image: np.ndarray, cfg: PreprocessConfig
    ) -> tuple[np.ndarray, str]:
        method = cfg.contrast_method

        if method == "gamma":
            gamma = max(0.1, float(cfg.gamma))
            lut = np.array(
                [np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)],
                dtype=np.uint8,
            )
            out = cv2.LUT(image, lut)
            return out, f"Biến đổi hàm mũ Gamma Correction (γ = {gamma:.2f})."

        if method == "hist_eq":
            if image.ndim == 3:
                ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
                ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
                out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
            else:
                out = cv2.equalizeHist(image)
            return out, "Cân bằng Histogram toàn cục (Global Histogram Equalization)."

        if method == "clahe":
            clip = max(0.5, float(cfg.clahe_clip_limit))
            tile = max(2, int(cfg.clahe_tile_size))
            clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
            if image.ndim == 3:
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = clahe.apply(lab[:, :, 0])
                out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            else:
                out = clahe.apply(image)
            return out, f"Cân bằng Histogram cục bộ CLAHE (clipLimit={clip:.1f}, grid={tile}×{tile})."

        return image.copy(), "Không tăng cường tương phản."

    def _apply_sharpen(
        self, image: np.ndarray, cfg: PreprocessConfig
    ) -> tuple[np.ndarray, str]:
        strength = float(cfg.sharpen_strength)
        if cfg.sharpen_method == "unsharp":
            radius = max(0.3, float(cfg.sharpen_radius))
            blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=radius)
            out = cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)
            return out, f"Làm sắc nét Unsharp Masking (strength={strength:.2f}, σ={radius:.1f})."

        if cfg.sharpen_method == "laplacian":
            lap = cv2.Laplacian(image, cv2.CV_16S, ksize=3)
            sharpened = np.clip(image.astype(np.int16) - strength * lap, 0, 255).astype(np.uint8)
            return sharpened, f"Tăng cường biên Laplacian High-pass (k={strength:.2f})."

        return image.copy(), "Không làm sắc nét."

    def _apply_threshold(
        self, image: np.ndarray, cfg: PreprocessConfig
    ) -> tuple[np.ndarray, str, str | None]:
        gray = _to_gray(image)
        method = cfg.threshold_method

        if method == "global":
            thresh = int(np.clip(cfg.global_threshold, 0, 255))
            _, out = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
            return out, f"Phân ngưỡng toàn cục cố định (T = {thresh}).", f"T = {thresh}"

        if method == "otsu":
            t_val, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return (
                out,
                f"Phân ngưỡng tự động Otsu (tối ưu phương sai giữa 2 lớp, T = {t_val:.1f}).",
                f"Ngưỡng Otsu tối ưu T = {t_val:.1f}",
            )

        block = _ensure_odd(cfg.adaptive_block_size, 3)
        c_val = int(cfg.adaptive_c)
        if method == "adaptive_mean":
            out = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, c_val
            )
            return (
                out,
                f"Phân ngưỡng thích nghi Adaptive Mean (block={block}×{block}, C={c_val}).",
                None,
            )

        if method == "adaptive_gaussian":
            out = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c_val
            )
            return (
                out,
                f"Phân ngưỡng thích nghi Adaptive Gaussian (block={block}×{block}, C={c_val}).",
                None,
            )

        return image.copy(), "Không phân ngưỡng.", None

    def _apply_morphology(
        self, image: np.ndarray, cfg: PreprocessConfig
    ) -> tuple[np.ndarray, str]:
        k = max(2, int(cfg.morphology_kernel))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        method = cfg.morphology_method
        if method == "open":
            out = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
            return out, f"Morphological Opening ({k}×{k}) xóa nhiễu hạt nhỏ."
        if method == "close":
            out = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
            return out, f"Morphological Closing ({k}×{k}) nối liền nét chữ bị đứt."
        if method == "dilate":
            out = cv2.dilate(image, kernel, iterations=1)
            return out, f"Dilation ({k}×{k}) làm dày/nổi vùng sáng."
        if method == "erode":
            out = cv2.erode(image, kernel, iterations=1)
            return out, f"Erosion ({k}×{k}) làm mảnh nét chữ đen."
        return image.copy(), "Không dùng phép hình thái học."

    def _apply_resize(
        self, image: np.ndarray, cfg: PreprocessConfig
    ) -> tuple[np.ndarray, str]:
        scale = max(0.5, float(cfg.scale_factor))
        interp_flag = INTERPOLATION_MAP.get(cfg.interpolation, cv2.INTER_CUBIC)
        if abs(scale - 1.0) < 1e-6:
            return (
                image.copy(),
                f"Giữ nguyên kích thước 1.0× ({image.shape[1]}×{image.shape[0]} px).",
            )

        resized = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=interp_flag,
        )
        return (
            resized,
            f"Phóng đại ×{scale:.2f} bằng nội suy {cfg.interpolation.upper()} "
            f"({image.shape[1]}×{image.shape[0]} -> {resized.shape[1]}×{resized.shape[0]} px).",
        )
