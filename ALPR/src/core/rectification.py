"""Perspective rectification of a detected license plate crop."""

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class RectificationConfig:
    padding_x: float = 0.10
    padding_y: float = 0.12
    min_area_ratio: float = 0.10
    min_aspect_ratio: float = 0.75
    max_aspect_ratio: float = 6.0
    min_quality: float = 0.25
    max_output_side: int = 1600


@dataclass(slots=True)
class RectificationResult:
    success: bool
    original_crop: np.ndarray | None
    rectified_image: np.ndarray | None
    corners_crop: np.ndarray | None
    corners_image: np.ndarray | None
    transform: np.ndarray | None
    output_width: int
    output_height: int
    quality: float
    failure_reason: str | None = None
    analysis_image: np.ndarray | None = None
    debug_images: dict[str, np.ndarray] = field(default_factory=dict)


def _order_corners(points: np.ndarray) -> np.ndarray:
    """Order a convex quadrilateral strictly as TL, TR, BR, BL."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    hull = cv2.convexHull(pts).reshape(-1, 2)
    if len(hull) != 4:
        return pts

    # Split into top two (smallest y) and bottom two (largest y), then sort each pair by x.
    by_y = hull[np.argsort(hull[:, 1])]
    top = by_y[:2]
    bottom = by_y[2:]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bottom[np.argsort(bottom[:, 0])]
    ordered = np.array([tl, tr, br, bl], dtype=np.float32)

    # Verify positive signed area (clockwise in image coordinates y-down) without self-intersection.
    signed_area = float(
        np.sum(ordered[:, 0] * np.roll(ordered[:, 1], -1) - ordered[:, 1] * np.roll(ordered[:, 0], -1))
    )
    if signed_area > 0:
        return ordered

    # Fallback to cyclic hull order starting at top-left for steep in-plane rotations.
    if signed_area < 0:
        hull = hull[::-1]
    start = int(np.argmin(hull[:, 0] + hull[:, 1]))
    return np.roll(hull, -start, axis=0).astype(np.float32)


def _gray(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _bbox_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def _is_crop_frame(
    ordered: np.ndarray,
    width: int,
    height: int,
    area: float,
    padded: bool,
) -> bool:
    """Reject quadrilaterals that hug the artificial crop boundary instead of the plate."""
    crop_area = max(1, width * height)
    if padded:
        mx, my = max(2.0, width * 0.02), max(2.0, height * 0.02)
        on_edge = sum(
            1
            for x, y in ordered
            if x <= mx or x >= width - 1 - mx or y <= my or y >= height - 1 - my
        )
        return on_edge >= 3 or (area / crop_area) > 0.92

    mx, my = width * 0.015, height * 0.015
    on_15 = (
        ordered[:, 0].min() <= mx
        and ordered[:, 1].min() <= my
        and ordered[:, 0].max() >= width - mx
        and ordered[:, 1].max() >= height - my
    )
    if on_15:
        return True
    mx2, my2 = width * 0.02, height * 0.02
    on_20 = (
        ordered[:, 0].min() <= mx2
        and ordered[:, 1].min() <= my2
        and ordered[:, 0].max() >= width - mx2
        and ordered[:, 1].max() >= height - my2
    )
    return on_20 and (area / crop_area) > 0.94


def _candidate_quality(
    points: np.ndarray,
    width: int,
    height: int,
    edges_dilated: np.ndarray,
    yolo_rect: tuple[float, float, float, float],
    config: RectificationConfig,
) -> float | None:
    pts = _order_corners(points)
    contour = pts.reshape(-1, 1, 2)
    area = abs(float(cv2.contourArea(contour)))
    crop_area = width * height
    if crop_area == 0 or area / crop_area < config.min_area_ratio:
        return None
    if not cv2.isContourConvex(contour.astype(np.int32)):
        return None
    if np.any(pts[:, 0] < -0.03 * width) or np.any(pts[:, 0] > 1.03 * width):
        return None
    if np.any(pts[:, 1] < -0.03 * height) or np.any(pts[:, 1] > 1.03 * height):
        return None

    tl, tr, br, bl = pts
    top = float(np.linalg.norm(tr - tl))
    bottom = float(np.linalg.norm(br - bl))
    left = float(np.linalg.norm(bl - tl))
    right = float(np.linalg.norm(br - tr))
    out_w = (top + bottom) / 2.0
    out_h = (left + right) / 2.0
    if out_h < 2.0 or out_w < 2.0:
        return None
    ratio = out_w / out_h
    if not config.min_aspect_ratio <= ratio <= config.max_aspect_ratio:
        return None
    if out_w * out_h < 0.06 * area or max(out_w, out_h) / min(out_w, out_h) > config.max_aspect_ratio:
        return None

    # Ensure the quadrilateral overlaps well with the YOLO plate box rather than a tiny char or bumper blob.
    cand_rect = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))
    yolo_iou = _bbox_iou(cand_rect, yolo_rect)
    if yolo_iou < 0.35:
        return None

    rectangularity = min(1.0, area / max(1.0, out_w * out_h))
    # Bimodal plate ratio score: favors both 2-line (~1.35) and 1-line (~3.8) Vietnamese plates.
    ratio_score = max(
        float(np.exp(-abs(np.log(max(ratio, 1e-6) / 1.35)) * 0.60)),
        float(np.exp(-abs(np.log(max(ratio, 1e-6) / 3.80)) * 0.50)),
    )

    support = []
    border_clipped = 0
    for start, end in ((tl, tr), (tr, br), (br, bl), (bl, tl)):
        n = max(10, int(np.linalg.norm(end - start)))
        xs = np.clip(np.rint(np.linspace(start[0], end[0], n)).astype(int), 0, width - 1)
        ys = np.clip(np.rint(np.linspace(start[1], end[1], n)).astype(int), 0, height - 1)
        s = float(np.mean(edges_dilated[ys, xs] > 0))
        support.append(s)
        if np.any(xs <= 2) or np.any(xs >= width - 3) or np.any(ys <= 2) or np.any(ys >= height - 3):
            border_clipped += 1
    if float(np.mean(support)) < 0.18:
        return None
    if border_clipped == 0 and min(support) < 0.04:
        return None
    edge_score = float(np.mean(support))

    score = 0.30 * yolo_iou + 0.25 * rectangularity + 0.30 * edge_score + 0.15 * ratio_score
    return float(np.clip(score, 0.0, 1.0))


def _find_quadrilaterals(
    gray: np.ndarray,
    min_area_ratio: float,
) -> tuple[list[tuple[np.ndarray, bool]], dict[str, np.ndarray], np.ndarray]:
    height, width = gray.shape
    crop_area = max(1, height * width)

    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(smooth)

    # Map 1: Foreground plate region via Otsu threshold; keep dark plate borders intact
    # (avoid closing, which bridges thin dark borders and merges white plates into white bumpers).
    _, plate_mask = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Map 2: Canny edge map with gentle 3x3 close to bridge small border gaps.
    raw_edges = cv2.Canny(clahe, 45, 135)
    edges = cv2.morphologyEx(raw_edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    edges_dilated = cv2.dilate(raw_edges, np.ones((3, 3), np.uint8), iterations=1)

    debug = {
        "clahe": clahe,
        "edges": edges,
        "plate_mask": plate_mask,
    }

    candidates: list[tuple[np.ndarray, bool]] = []
    for binary_map in (plate_mask, edges):
        contours, _ = cv2.findContours(binary_map, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area_ratio * crop_area:
                continue
            hull = cv2.convexHull(contour)
            perimeter = cv2.arcLength(hull, True)
            if perimeter <= 0:
                continue

            found_poly = False
            for eps in (0.02, 0.03):
                approx = cv2.approxPolyDP(hull, eps * perimeter, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    candidates.append((approx.reshape(4, 2).astype(np.float32), True))
                    found_poly = True
                    break

            if not found_poly:
                rect = cv2.minAreaRect(hull)
                rect_area = float(rect[1][0] * rect[1][1])
                if rect_area > 0 and (area / rect_area) >= 0.78:
                    candidates.append((cv2.boxPoints(rect).astype(np.float32), False))

    return candidates, debug, edges_dilated


def rectify_plate(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    config: RectificationConfig | None = None,
) -> RectificationResult:
    """Detect plate corners in a padded YOLO box and warp the original crop."""
    cfg = config or RectificationConfig()
    if not isinstance(image, np.ndarray) or image.size == 0 or image.ndim not in (2, 3):
        raise ValueError("image must be a non-empty grayscale or BGR array")
    if image.ndim == 3 and image.shape[2] != 3:
        raise ValueError("image must be grayscale or 3-channel BGR")
    if len(bbox) != 4:
        raise ValueError("bbox must contain (x1, y1, x2, y2)")

    x1, y1, x2, y2 = map(int, bbox)
    ih, iw = image.shape[:2]
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox must have positive width and height")

    pad_x = int((x2 - x1) * max(0.0, cfg.padding_x))
    pad_y = int((y2 - y1) * max(0.0, cfg.padding_y))
    crop_x1, crop_y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    crop_x2, crop_y2 = min(iw, x2 + pad_x), min(ih, y2 + pad_y)
    crop = image[crop_y1:crop_y2, crop_x1:crop_x2].copy()

    empty = dict(
        success=False,
        original_crop=crop,
        rectified_image=None,
        corners_crop=None,
        corners_image=None,
        transform=None,
        output_width=0,
        output_height=0,
        quality=0.0,
    )
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return RectificationResult(**empty, failure_reason="YOLO crop is empty or too small")

    crop_h, crop_w = crop.shape[:2]
    padded = (crop_w > (x2 - x1) + 2) or (crop_h > (y2 - y1) + 2)
    yolo_rect = (
        float(max(0, x1 - crop_x1)),
        float(max(0, y1 - crop_y1)),
        float(min(crop_w, x2 - crop_x1)),
        float(min(crop_h, y2 - crop_y1)),
    )

    gray = _gray(crop)
    candidates, debug, edges_dilated = _find_quadrilaterals(gray, cfg.min_area_ratio)

    ranked: list[tuple[float, np.ndarray]] = []
    fallback_ranked: list[tuple[float, np.ndarray]] = []
    crop_frame_only: list[tuple[float, np.ndarray]] = []

    for points, follows_contour in candidates:
        quality = _candidate_quality(points, crop_w, crop_h, edges_dilated, yolo_rect, cfg)
        if quality is None:
            continue
        ordered = _order_corners(points)
        area = abs(float(cv2.contourArea(ordered.reshape(-1, 1, 2))))
        if _is_crop_frame(ordered, crop_w, crop_h, area, padded):
            crop_frame_only.append((quality, ordered))
            continue
        (ranked if follows_contour else fallback_ranked).append((quality, ordered))

    if not ranked:
        ranked = fallback_ranked
    if not ranked:
        reason = (
            "Only crop edges found; plate boundary was not detected"
            if crop_frame_only
            else "No plausible four-corner plate boundary found"
        )
        return RectificationResult(
            **empty,
            failure_reason=reason,
            analysis_image=debug["clahe"],
            debug_images=debug,
        )

    quality, corners = max(ranked, key=lambda item: item[0])
    if quality < cfg.min_quality:
        return RectificationResult(
            **empty,
            failure_reason=f"Best quadrilateral quality {quality:.2f} is below threshold {cfg.min_quality:.2f}",
            analysis_image=debug["clahe"],
            debug_images=debug,
        )

    tl, tr, br, bl = corners
    width = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    width, height = max(width, 2), max(height, 2)
    scale = min(1.0, cfg.max_output_side / max(width, height))
    width, height = max(2, int(round(width * scale))), max(2, int(round(height * scale)))

    destination = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(corners, destination)
    if not np.isfinite(transform).all() or abs(np.linalg.det(transform)) < 1e-12:
        return RectificationResult(
            **empty,
            failure_reason="Perspective transform is degenerate",
            analysis_image=debug["clahe"],
            debug_images=debug,
        )

    rectified = cv2.warpPerspective(
        crop,
        transform,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    corners_image = corners + np.array([crop_x1, crop_y1], dtype=np.float32)
    return RectificationResult(
        True,
        crop,
        rectified,
        corners,
        corners_image,
        transform,
        width,
        height,
        quality,
        analysis_image=debug["clahe"],
        debug_images=debug,
    )
