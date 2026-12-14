import cv2
import numpy as np

from src.core.rectification import RectificationConfig, rectify_plate


def make_plate(width=320, height=90):
    plate = np.full((height, width, 3), 238, dtype=np.uint8)
    cv2.rectangle(plate, (2, 2), (width - 3, height - 3), (20, 20, 20), 4)
    cv2.putText(plate, "30A 56789", (20, 63), cv2.FONT_HERSHEY_SIMPLEX,
                1.45, (15, 15, 15), 3, cv2.LINE_AA)
    return plate


def test_rectifies_frontal_plate_and_keeps_original_crop_pixels():
    plate = make_plate()
    canvas = np.full((150, 380, 3), 90, dtype=np.uint8)
    canvas[30:120, 30:350] = plate
    result = rectify_plate(canvas, (30, 30, 350, 120), RectificationConfig(padding_x=0, padding_y=0))

    assert result.success, result.failure_reason
    assert result.rectified_image.shape[1] / result.rectified_image.shape[0] > 2.5
    assert result.quality > 0.25
    assert result.original_crop.shape == plate.shape
    assert result.corners_image.shape == (4, 2)


def test_rectifies_synthetic_perspective_and_maps_corners_to_input_image():
    plate = make_plate()
    source = np.float32([[0, 0], [319, 0], [319, 89], [0, 89]])
    expected = np.float32([[90, 60], [420, 85], [390, 180], [110, 165]])
    transform = cv2.getPerspectiveTransform(source, expected)
    canvas = cv2.warpPerspective(plate, transform, (500, 240), borderValue=(75, 75, 75))
    result = rectify_plate(canvas, (85, 55, 425, 185), RectificationConfig(padding_x=0, padding_y=0))

    assert result.success, result.failure_reason
    ordered_expected = expected
    errors = np.linalg.norm(result.corners_image - ordered_expected, axis=1)
    assert float(errors.mean()) < 12
    assert result.rectified_image.shape[1] > result.rectified_image.shape[0]
    assert np.array_equal(result.rectified_image, cv2.warpPerspective(
        result.original_crop, result.transform,
        (result.output_width, result.output_height), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE))


def test_rectifies_in_plane_rotation():
    plate = make_plate()
    canvas = np.full((190, 400, 3), 85, dtype=np.uint8)
    matrix = cv2.getRotationMatrix2D((200, 95), 12, 1.0)
    rotated_canvas = cv2.warpAffine(canvas, matrix, (400, 190), borderValue=(85, 85, 85))
    rotated_plate = cv2.warpAffine(plate, cv2.getRotationMatrix2D((160, 45), 12, 1.0),
                                   (360, 150), borderValue=(85, 85, 85))
    rotated_canvas[20:170, 20:380] = rotated_plate
    result = rectify_plate(rotated_canvas, (20, 20, 380, 170), RectificationConfig(padding_x=0, padding_y=0))
    assert result.success, result.failure_reason
    assert result.output_width > result.output_height


def test_padding_preserves_absolute_corner_coordinate_relationship():
    plate = make_plate()
    canvas = np.full((180, 420, 3), 100, dtype=np.uint8)
    canvas[40:130, 50:370] = plate
    result = rectify_plate(canvas, (60, 45, 360, 125), RectificationConfig(padding_x=0.1, padding_y=0.1))

    assert result.success, result.failure_reason
    np.testing.assert_allclose(
        result.corners_image - result.corners_crop,
        np.tile([30, 37], (4, 1)),
        atol=1,
    )


def test_rejects_missing_or_implausible_quadrilateral():
    canvas = np.full((120, 320, 3), 127, dtype=np.uint8)
    result = rectify_plate(canvas, (0, 0, 320, 120))
    assert not result.success
    assert result.rectified_image is None
    assert result.failure_reason


def test_low_contrast_plate_still_returns_original_color_warp():
    plate = make_plate()
    # Reduce contrast without changing geometry.
    plate = (plate.astype(np.float32) * 0.2 + 120).astype(np.uint8)
    result = rectify_plate(plate, (0, 0, 320, 90), RectificationConfig(padding_x=0, padding_y=0))
    assert result.success, result.failure_reason
    assert result.rectified_image.ndim == 3
    assert result.rectified_image.shape[2] == 3


def test_broken_plate_border_can_be_reconnected_for_geometry():
    plate = make_plate()
    cv2.line(plate, (115, 2), (155, 2), (238, 238, 238), 7)
    cv2.line(plate, (230, 87), (270, 87), (238, 238, 238), 7)
    result = rectify_plate(plate, (0, 0, 320, 90), RectificationConfig(padding_x=0, padding_y=0))
    assert result.success, result.failure_reason


def test_prefers_inset_plate_boundary_over_contrasting_crop_frame():
    height, width = 330, 880
    image = np.full((height, width, 3), 25, dtype=np.uint8)
    expected = np.float32([[42, 45], [838, 18], [850, 281], [47, 304]])
    cv2.fillConvexPoly(image, expected.astype(np.int32), (225, 225, 225))
    cv2.polylines(image, [expected.astype(np.int32)], True, (8, 8, 8), 9, cv2.LINE_AA)
    cv2.putText(image, "51F-744.03", (78, 225), cv2.FONT_HERSHEY_SIMPLEX,
                2.2, (8, 8, 8), 6, cv2.LINE_AA)
    cv2.rectangle(image, (1, 1), (width - 2, height - 2), (90, 90, 90), 5)

    result = rectify_plate(image, (0, 0, width, height),
                           RectificationConfig(padding_x=0, padding_y=0, min_area_ratio=0.04))

    assert result.success, result.failure_reason
    assert float(np.linalg.norm(result.corners_crop - expected, axis=1).mean()) < 15


def test_rectifies_several_perspective_slants_without_fixed_corner_order():
    plate = make_plate()
    source = np.float32([[0, 0], [319, 0], [319, 89], [0, 89]])
    quads = (
        [[60, 50], [430, 70], [410, 180], [75, 165]],
        [[85, 70], [420, 35], [435, 155], [110, 195]],
        [[100, 35], [430, 100], [390, 205], [70, 150]],
        [[70, 80], [420, 50], [450, 150], [95, 200]],
    )
    for corners in quads:
        expected = np.float32(corners)
        transform = cv2.getPerspectiveTransform(source, expected)
        canvas = cv2.warpPerspective(plate, transform, (520, 260), borderValue=(80, 80, 80))
        bbox = (int(expected[:, 0].min() - 8), int(expected[:, 1].min() - 8),
                int(expected[:, 0].max() + 8), int(expected[:, 1].max() + 8))
        result = rectify_plate(canvas, bbox, RectificationConfig(padding_x=0, padding_y=0,
                                                                  min_area_ratio=0.04))
        assert result.success, result.failure_reason
        assert float(np.linalg.norm(result.corners_image - expected, axis=1).mean()) < 12
