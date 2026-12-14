import cv2
import numpy as np

from src.models.schemas import Detection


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
