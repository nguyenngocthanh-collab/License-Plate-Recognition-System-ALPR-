import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.models.schemas import Detection, ImageMetrics, OCRDetail


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert BGR or grayscale image to RGB for Streamlit display."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def draw_yolo_detections(
    image_bgr: np.ndarray,
    detections: list[Detection],
    selected_index: int = 0,
) -> np.ndarray:
    """Draw YOLO bounding boxes and confidence badges on the vehicle image."""
    annotated = image_bgr.copy()
    height, width = annotated.shape[:2]
    thickness = max(2, int(round(min(height, width) / 250)))
    font_scale = max(0.55, min(height, width) / 900.0)

    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = det.bbox
        is_selected = idx == selected_index
        color = (0, 210, 80) if is_selected else (255, 160, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        label = f"#{idx + 1} plate {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        label_y1 = max(0, y1 - th - baseline - 8)
        label_y2 = max(th + baseline + 8, y1)
        cv2.rectangle(
            annotated,
            (x1, label_y1),
            (min(width, x1 + tw + 10), label_y2),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 5, label_y2 - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return annotated


def draw_ocr_boxes(
    plate_image: np.ndarray,
    ocr_detail: OCRDetail | None,
) -> np.ndarray:
    """Draw EasyOCR CRAFT text region boxes and labels on the processed plate image."""
    if plate_image.ndim == 2:
        canvas = cv2.cvtColor(plate_image, cv2.COLOR_GRAY2BGR)
    else:
        canvas = plate_image.copy()

    if ocr_detail is None or not ocr_detail.boxes:
        return canvas

    h, w = canvas.shape[:2]
    thickness = max(1, int(round(min(h, w) / 140)))
    font_scale = max(0.45, min(h, w) / 280.0)

    for box in ocr_detail.boxes:
        pts = np.array(box.bbox_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], isClosed=True, color=(0, 200, 0), thickness=thickness)

        x_min = max(0, min(p[0] for p in box.bbox_points))
        y_min = max(0, min(p[1] for p in box.bbox_points))
        label = f"{box.raw_text} ({box.confidence:.2f})"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        top_y = max(0, y_min - th - baseline - 4)
        cv2.rectangle(
            canvas,
            (x_min, top_y),
            (min(w, x_min + tw + 6), top_y + th + baseline + 4),
            (0, 160, 0),
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x_min + 3, top_y + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas


def build_histogram_figure(
    before_metrics: ImageMetrics,
    after_metrics: ImageMetrics,
):
    """Build a compact Matplotlib figure comparing grayscale intensity histograms."""
    fig, ax = plt.subplots(figsize=(6.5, 2.5), dpi=120)
    bins = np.arange(256)
    ax.plot(
        bins,
        before_metrics.histogram,
        color="#64748b",
        linewidth=1.3,
        alpha=0.85,
        label=f"Trước xử lý (σ={before_metrics.contrast_std:.1f})",
    )
    ax.fill_between(bins, before_metrics.histogram, color="#94a3b8", alpha=0.2)

    ax.plot(
        bins,
        after_metrics.histogram,
        color="#0284c7",
        linewidth=1.5,
        label=f"Sau xử lý (σ={after_metrics.contrast_std:.1f})",
    )
    ax.fill_between(bins, after_metrics.histogram, color="#38bdf8", alpha=0.22)

    ax.set_xlim(0, 255)
    ax.set_xlabel("Mức xám (0 - 255)", fontsize=9)
    ax.set_ylabel("Số pixel", fontsize=9)
    ax.set_title("Biểu đồ phân bố mức xám (Histogram)", fontsize=10, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def segment_plate_characters(
    plate_image: np.ndarray,
    min_height_ratio: float = 0.22,
    max_height_ratio: float = 0.92,
    min_aspect: float = 0.12,
    max_aspect: float = 1.25,
) -> tuple[np.ndarray, list[tuple[tuple[int, int, int, int], np.ndarray]]]:
    """
    Segment individual character candidates using classic DIP (Otsu + Contours).

    Returns an annotated BGR image and a reading-ordered list of (bbox, crop) pairs.
    """
    if plate_image.ndim == 3:
        gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        canvas = plate_image.copy()
    else:
        gray = plate_image.copy()
        canvas = cv2.cvtColor(plate_image, cv2.COLOR_GRAY2BGR)

    h_img, w_img = gray.shape[:2]
    if h_img == 0 or w_img == 0:
        return canvas, []

    # Ensure foreground characters are white (255) on black background (0).
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border_pixels = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    if float(np.mean(border_pixels)) > 127.0:
        binary = cv2.bitwise_not(binary)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        h_ratio = h / max(1, h_img)
        aspect = w / max(1, h)
        if min_height_ratio <= h_ratio <= max_height_ratio and min_aspect <= aspect <= max_aspect:
            if w * h >= max(16, int(0.002 * h_img * w_img)):
                candidates.append((x, y, w, h))

    if not candidates:
        return canvas, []

    # Sort into rows top-to-bottom, then left-to-right.
    candidates.sort(key=lambda b: b[1] + b[3] / 2.0)
    median_h = float(np.median([b[3] for b in candidates]))
    rows: list[dict] = []
    for box in candidates:
        cy = box[1] + box[3] / 2.0
        matched = None
        for row in rows:
            if abs(cy - row["cy"]) < median_h * 0.65:
                matched = row
                break
        if matched is None:
            rows.append({"cy": cy, "boxes": [box]})
        else:
            matched["boxes"].append(box)
            matched["cy"] = float(np.mean([b[1] + b[3] / 2.0 for b in matched["boxes"]]))

    rows.sort(key=lambda r: r["cy"])
    ordered: list[tuple[int, int, int, int]] = []
    for row in rows:
        row["boxes"].sort(key=lambda b: b[0])
        ordered.extend(row["boxes"])

    results: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
    for idx, (x, y, w, h) in enumerate(ordered, start=1):
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 140, 255), 2)
        cv2.putText(
            canvas,
            str(idx),
            (x, max(12, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 140, 255),
            1,
            cv2.LINE_AA,
        )
        results.append(((x, y, w, h), gray[y : y + h, x : x + w].copy()))

    return canvas, results
