import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.core.metrics import (
    character_accuracy,
    is_sequence_match,
    levenshtein_distance,
    normalize_plate_text,
)
from src.core.visualizer import (
    bgr_to_rgb,
    build_histogram_figure,
    draw_ocr_boxes,
    draw_yolo_detections,
    segment_plate_characters,
)
from src.models.schemas import Detection, DetectorConfig, OCRConfig, PreprocessConfig
from src.services.recognition_service import RecognitionService


st.set_page_config(
    page_title="ALPR Lab - Hệ thống Nhận diện Biển số xe & Xử lý ảnh",
    page_icon="🚗",
    layout="wide",
)


PRESETS: dict[str, dict] = {
    "default": {
        "label": "Mặc định báo cáo (Gray + Bilateral + CLAHE + ×2.5 Bicubic + Đệm viền)",
        "enabled": True,
        "padding_x": 0.06,
        "padding_y": 0.08,
        "color_mode": "gray",
        "denoise_method": "bilateral",
        "denoise_kernel": 5,
        "gaussian_sigma": 1.0,
        "bilateral_d": 7,
        "bilateral_sigma_color": 50.0,
        "bilateral_sigma_space": 50.0,
        "contrast_method": "clahe",
        "clahe_clip_limit": 2.0,
        "clahe_tile_size": 8,
        "gamma": 1.0,
        "sharpen_method": "none",
        "sharpen_strength": 1.0,
        "sharpen_radius": 1.5,
        "threshold_method": "none",
        "global_threshold": 127,
        "adaptive_block_size": 15,
        "adaptive_c": 5,
        "morphology_method": "none",
        "morphology_kernel": 3,
        "scale_factor": 2.5,
        "interpolation": "cubic",
        "border_margin": 12,
    },
    "raw_baseline": {
        "label": "Không tiền xử lý (Baseline - Ảnh cắt thô)",
        "enabled": False,
        "padding_x": 0.0,
        "padding_y": 0.0,
        "color_mode": "bgr",
        "denoise_method": "none",
        "denoise_kernel": 5,
        "gaussian_sigma": 1.0,
        "bilateral_d": 7,
        "bilateral_sigma_color": 50.0,
        "bilateral_sigma_space": 50.0,
        "contrast_method": "none",
        "clahe_clip_limit": 2.0,
        "clahe_tile_size": 8,
        "gamma": 1.0,
        "sharpen_method": "none",
        "sharpen_strength": 1.0,
        "sharpen_radius": 1.5,
        "threshold_method": "none",
        "global_threshold": 127,
        "adaptive_block_size": 15,
        "adaptive_c": 5,
        "morphology_method": "none",
        "morphology_kernel": 3,
        "scale_factor": 1.0,
        "interpolation": "cubic",
        "border_margin": 0,
    },
    "low_light": {
        "label": "Thiếu sáng / Tương phản thấp (Gamma 0.55 + CLAHE 3.5 + Unsharp)",
        "enabled": True,
        "padding_x": 0.06,
        "padding_y": 0.08,
        "color_mode": "gray",
        "denoise_method": "bilateral",
        "denoise_kernel": 5,
        "gaussian_sigma": 1.0,
        "bilateral_d": 7,
        "bilateral_sigma_color": 45.0,
        "bilateral_sigma_space": 45.0,
        "contrast_method": "clahe",
        "clahe_clip_limit": 3.5,
        "clahe_tile_size": 8,
        "gamma": 0.55,
        "sharpen_method": "unsharp",
        "sharpen_strength": 1.2,
        "sharpen_radius": 1.5,
        "threshold_method": "none",
        "global_threshold": 127,
        "adaptive_block_size": 15,
        "adaptive_c": 5,
        "morphology_method": "none",
        "morphology_kernel": 3,
        "scale_factor": 2.5,
        "interpolation": "cubic",
        "border_margin": 12,
    },
    "noisy_blur": {
        "label": "Nhiễu hạt / Mờ (Median 5×5 + CLAHE + Unsharp + ×2.5 Bicubic)",
        "enabled": True,
        "padding_x": 0.06,
        "padding_y": 0.08,
        "color_mode": "gray",
        "denoise_method": "median",
        "denoise_kernel": 5,
        "gaussian_sigma": 1.0,
        "bilateral_d": 7,
        "bilateral_sigma_color": 50.0,
        "bilateral_sigma_space": 50.0,
        "contrast_method": "clahe",
        "clahe_clip_limit": 2.5,
        "clahe_tile_size": 8,
        "gamma": 1.0,
        "sharpen_method": "unsharp",
        "sharpen_strength": 1.4,
        "sharpen_radius": 1.5,
        "threshold_method": "none",
        "global_threshold": 127,
        "adaptive_block_size": 15,
        "adaptive_c": 5,
        "morphology_method": "close",
        "morphology_kernel": 2,
        "scale_factor": 2.5,
        "interpolation": "cubic",
        "border_margin": 12,
    },
    "uneven_light": {
        "label": "Bóng đổ / Ánh sáng không đều (Gaussian + CLAHE + Adaptive Threshold)",
        "enabled": True,
        "padding_x": 0.06,
        "padding_y": 0.08,
        "color_mode": "gray",
        "denoise_method": "gaussian",
        "denoise_kernel": 3,
        "gaussian_sigma": 0.8,
        "bilateral_d": 7,
        "bilateral_sigma_color": 50.0,
        "bilateral_sigma_space": 50.0,
        "contrast_method": "clahe",
        "clahe_clip_limit": 3.0,
        "clahe_tile_size": 6,
        "gamma": 1.0,
        "sharpen_method": "none",
        "sharpen_strength": 1.0,
        "sharpen_radius": 1.5,
        "threshold_method": "adaptive_gaussian",
        "global_threshold": 127,
        "adaptive_block_size": 21,
        "adaptive_c": 7,
        "morphology_method": "close",
        "morphology_kernel": 2,
        "scale_factor": 2.5,
        "interpolation": "cubic",
        "border_margin": 12,
    },
}


def _apply_preset_to_state(preset_key: str) -> None:
    preset = PRESETS[preset_key]
    for field, value in preset.items():
        if field == "label":
            continue
        st.session_state[f"prep_{field}"] = value


def _init_session_defaults() -> None:
    for field, value in PRESETS["default"].items():
        if field == "label":
            continue
        state_key = f"prep_{field}"
        if state_key not in st.session_state:
            st.session_state[state_key] = value
    if "selected_preset_key" not in st.session_state:
        st.session_state["selected_preset_key"] = "default"


@st.cache_resource
def load_service() -> RecognitionService:
    return RecognitionService()


def _load_input_image() -> tuple[np.ndarray | None, str]:
    """Load vehicle image uploaded by the user."""
    col_src, col_preview = st.columns([1.05, 1.0], gap="large")
    image_bgr: np.ndarray | None = None
    source_caption = ""

    with col_src:
        uploaded_file = st.file_uploader(
            "Chọn ảnh phương tiện (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
        )
        if uploaded_file is not None:
            try:
                pil_img = Image.open(uploaded_file).convert("RGB")
                image_rgb = np.array(pil_img)
                image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
                source_caption = (
                    f"Ảnh tải lên: {uploaded_file.name} "
                    f"({image_bgr.shape[1]}×{image_bgr.shape[0]} px)"
                )
                st.success(
                    f"Đã tải ảnh `{uploaded_file.name}` — Kích thước `{image_bgr.shape[1]}×{image_bgr.shape[0]} px`."
                )
            except (UnidentifiedImageError, OSError) as exc:
                st.error(f"Không thể đọc tệp ảnh: {exc}")
        else:
            st.info("Vui lòng tải lên một ảnh phương tiện để bắt đầu quy trình nhận diện.")

    with col_preview:
        if image_bgr is not None:
            st.image(bgr_to_rgb(image_bgr), caption=source_caption, width="stretch")

    return image_bgr, source_caption


def _render_stage1_controls() -> DetectorConfig:
    st.markdown("**🎛️ Tham số mô hình YOLO**")
    conf = st.slider(
        "Ngưỡng tin cậy (Confidence)",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        help="Các khung dự đoán có độ tin cậy thấp hơn ngưỡng này sẽ bị loại bỏ.",
    )
    iou = st.slider(
        "Ngưỡng NMS IoU",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
        help="Ngưỡng loại bỏ các khung dự đoán trùng lặp (Non-Maximum Suppression).",
    )
    imgsz = st.select_slider(
        "Kích thước ảnh suy luận (imgsz)",
        options=[320, 480, 640, 960, 1280],
        value=640,
        help="Kích thước lớn giúp phát hiện biển nhỏ ở xa tốt hơn nhưng chậm hơn.",
    )
    max_det = st.slider(
        "Số biển số tối đa (max_det)",
        min_value=1,
        max_value=20,
        value=20,
        step=1,
    )
    return DetectorConfig(
        confidence=conf,
        iou=iou,
        image_size=imgsz,
        max_detections=max_det,
    )


def _render_stage2_controls() -> PreprocessConfig:
    st.markdown("**🎛️ Tham số Xử lý ảnh số (OpenCV)**")

    preset_keys = list(PRESETS.keys())
    preset_labels = [PRESETS[k]["label"] for k in preset_keys]
    current_idx = (
        preset_keys.index(st.session_state["selected_preset_key"])
        if st.session_state.get("selected_preset_key") in preset_keys
        else 0
    )

    chosen_preset = st.selectbox(
        "Bộ cấu hình mẫu (Preset)",
        options=preset_keys,
        index=current_idx,
        format_func=lambda k: PRESETS[k]["label"],
    )
    if chosen_preset != st.session_state.get("selected_preset_key"):
        st.session_state["selected_preset_key"] = chosen_preset
        _apply_preset_to_state(chosen_preset)
        st.rerun()

    enabled = st.checkbox(
        "Bật chuỗi tiền xử lý ảnh",
        key="prep_enabled",
        help="Tắt mục này để truyền thẳng ảnh cắt thô vào OCR.",
    )

    col_px, col_py = st.columns(2)
    with col_px:
        padding_x = st.slider(
            "Padding ngang (%)",
            min_value=0.0,
            max_value=0.25,
            step=0.01,
            key="prep_padding_x",
        )
    with col_py:
        padding_y = st.slider(
            "Padding dọc (%)",
            min_value=0.0,
            max_value=0.25,
            step=0.01,
            key="prep_padding_y",
        )

    color_mode = st.selectbox(
        "1. Không gian màu",
        options=["gray", "lab_l", "hsv_v", "bgr"],
        format_func=lambda m: {
            "gray": "Grayscale (Thang độ xám)",
            "lab_l": "CIE LAB (Kênh độ sáng L*)",
            "hsv_v": "HSV (Kênh cường độ V)",
            "bgr": "Giữ nguyên ảnh màu BGR",
        }[m],
        key="prep_color_mode",
        disabled=not enabled,
    )

    denoise_method = st.selectbox(
        "2. Lọc nhiễu & Làm mịn (Spatial Filtering)",
        options=["none", "gaussian", "median", "bilateral"],
        format_func=lambda m: {
            "none": "Không khử nhiễu",
            "gaussian": "Gaussian Blur (Lọc thông thấp tuyến tính)",
            "median": "Median Filter (Lọc trung vị - khử nhiễu muối tiêu)",
            "bilateral": "Bilateral Filter (Làm mịn giữ cạnh)",
        }[m],
        key="prep_denoise_method",
        disabled=not enabled,
    )

    if enabled and denoise_method == "gaussian":
        c1, c2 = st.columns(2)
        with c1:
            st.select_slider(
                "Kernel Gaussian",
                options=[3, 5, 7, 9],
                key="prep_denoise_kernel",
            )
        with c2:
            st.slider(
                "Sigma X",
                min_value=0.3,
                max_value=4.0,
                step=0.1,
                key="prep_gaussian_sigma",
            )
    elif enabled and denoise_method == "median":
        st.select_slider(
            "Kernel Median",
            options=[3, 5, 7],
            key="prep_denoise_kernel",
        )
    elif enabled and denoise_method == "bilateral":
        c1, c2, c3 = st.columns(3)
        with c1:
            st.slider("Đường kính d", 3, 15, step=2, key="prep_bilateral_d")
        with c2:
            st.slider("σ Color", 10.0, 150.0, step=5.0, key="prep_bilateral_sigma_color")
        with c3:
            st.slider("σ Space", 10.0, 150.0, step=5.0, key="prep_bilateral_sigma_space")

    contrast_method = st.selectbox(
        "3. Tăng cường độ tương phản (Intensity Transform)",
        options=["none", "hist_eq", "clahe", "gamma"],
        format_func=lambda m: {
            "none": "Không tăng cường",
            "hist_eq": "Histogram Equalization (Toàn cục)",
            "clahe": "CLAHE (Cân bằng histogram cục bộ)",
            "gamma": "Gamma Correction (Biến đổi hàm mũ s = r^γ)",
        }[m],
        key="prep_contrast_method",
        disabled=not enabled,
    )

    if enabled and contrast_method == "clahe":
        c1, c2 = st.columns(2)
        with c1:
            st.slider(
                "Clip Limit",
                min_value=0.5,
                max_value=8.0,
                step=0.5,
                key="prep_clahe_clip_limit",
            )
        with c2:
            st.select_slider(
                "Tile Grid Size",
                options=[2, 4, 6, 8, 12, 16],
                key="prep_clahe_tile_size",
            )
    elif enabled and contrast_method == "gamma":
        st.slider(
            "Hệ số Gamma (γ < 1 làm sáng, γ > 1 làm đậm)",
            min_value=0.25,
            max_value=2.50,
            step=0.05,
            key="prep_gamma",
        )

    sharpen_method = st.selectbox(
        "4. Làm sắc nét biên ký tự (Sharpening)",
        options=["none", "unsharp", "laplacian"],
        format_func=lambda m: {
            "none": "Không làm sắc nét",
            "unsharp": "Unsharp Masking",
            "laplacian": "Laplacian High-pass Filter",
        }[m],
        key="prep_sharpen_method",
        disabled=not enabled,
    )

    if enabled and sharpen_method != "none":
        c1, c2 = st.columns(2)
        with c1:
            st.slider(
                "Cường độ sắc nét",
                min_value=0.2,
                max_value=2.5,
                step=0.1,
                key="prep_sharpen_strength",
            )
        if sharpen_method == "unsharp":
            with c2:
                st.slider(
                    "Bán kính làm mờ (σ)",
                    min_value=0.5,
                    max_value=4.0,
                    step=0.1,
                    key="prep_sharpen_radius",
                )

    threshold_method = st.selectbox(
        "5. Phân ngưỡng nhị phân hóa (Thresholding)",
        options=["none", "global", "otsu", "adaptive_mean", "adaptive_gaussian"],
        format_func=lambda m: {
            "none": "Không nhị phân hóa (Giữ ảnh xám)",
            "global": "Global Threshold (Ngưỡng cố định)",
            "otsu": "Otsu Thresholding (Tự động tối ưu phương sai)",
            "adaptive_mean": "Adaptive Threshold (Mean cục bộ)",
            "adaptive_gaussian": "Adaptive Threshold (Gaussian cục bộ)",
        }[m],
        key="prep_threshold_method",
        disabled=not enabled,
    )

    if enabled and threshold_method == "global":
        st.slider(
            "Ngưỡng T (0 - 255)",
            min_value=0,
            max_value=255,
            step=1,
            key="prep_global_threshold",
        )
    elif enabled and threshold_method in ("adaptive_mean", "adaptive_gaussian"):
        c1, c2 = st.columns(2)
        with c1:
            st.select_slider(
                "Block size (lẻ)",
                options=[7, 11, 15, 21, 31, 41],
                key="prep_adaptive_block_size",
            )
        with c2:
            st.slider(
                "Hằng số C",
                min_value=-15,
                max_value=20,
                step=1,
                key="prep_adaptive_c",
            )

    morphology_method = st.selectbox(
        "6. Phép toán hình thái học (Morphology)",
        options=["none", "close", "open", "dilate", "erode"],
        format_func=lambda m: {
            "none": "Không dùng",
            "close": "Closing (Nối nét chữ bị đứt)",
            "open": "Opening (Xóa nhiễu hạt nhỏ)",
            "dilate": "Dilation (Làm dày vùng sáng)",
            "erode": "Erosion (Làm mảnh nét chữ đen)",
        }[m],
        key="prep_morphology_method",
        disabled=not enabled,
    )
    if enabled and morphology_method != "none":
        st.select_slider(
            "Kernel Morphology",
            options=[2, 3, 4, 5],
            key="prep_morphology_kernel",
        )

    c1, c2, c3 = st.columns(3)
    with c1:
        scale_factor = st.slider(
            "7. Phóng đại (Scale)",
            min_value=1.0,
            max_value=4.0,
            step=0.25,
            key="prep_scale_factor",
            disabled=not enabled,
        )
    with c2:
        interpolation = st.selectbox(
            "Nội suy",
            options=["cubic", "linear", "nearest", "area"],
            format_func=lambda m: f"INTER_{m.upper()}",
            key="prep_interpolation",
            disabled=not enabled,
        )
    with c3:
        border_margin = st.slider(
            "Đệm viền (px)",
            min_value=0,
            max_value=30,
            step=2,
            key="prep_border_margin",
            disabled=not enabled,
            help="Tăng lề xung quanh biển số để CRAFT không bỏ sót chữ số ở mép trái/phải.",
        )

    return PreprocessConfig(
        enabled=enabled,
        padding_x=padding_x,
        padding_y=padding_y,
        color_mode=color_mode,
        denoise_method=denoise_method,
        denoise_kernel=st.session_state["prep_denoise_kernel"],
        gaussian_sigma=st.session_state["prep_gaussian_sigma"],
        bilateral_d=st.session_state["prep_bilateral_d"],
        bilateral_sigma_color=st.session_state["prep_bilateral_sigma_color"],
        bilateral_sigma_space=st.session_state["prep_bilateral_sigma_space"],
        contrast_method=contrast_method,
        clahe_clip_limit=st.session_state["prep_clahe_clip_limit"],
        clahe_tile_size=st.session_state["prep_clahe_tile_size"],
        gamma=st.session_state["prep_gamma"],
        sharpen_method=sharpen_method,
        sharpen_strength=st.session_state["prep_sharpen_strength"],
        sharpen_radius=st.session_state["prep_sharpen_radius"],
        threshold_method=threshold_method,
        global_threshold=st.session_state["prep_global_threshold"],
        adaptive_block_size=st.session_state["prep_adaptive_block_size"],
        adaptive_c=st.session_state["prep_adaptive_c"],
        morphology_method=morphology_method,
        morphology_kernel=st.session_state["prep_morphology_kernel"],
        scale_factor=scale_factor,
        interpolation=interpolation,
        border_margin=border_margin,
    )


def _render_stage3_controls() -> tuple[OCRConfig, float, float]:
    st.markdown("**🎛️ Tham số EasyOCR, Tách ký tự & Hậu xử lý**")
    min_conf = st.slider(
        "Ngưỡng tin cậy ký tự (Min OCR Conf)",
        min_value=0.0,
        max_value=0.90,
        value=0.10,
        step=0.05,
        help="Giảm xuống 0.05-0.10 nếu bị đọc thiếu các chữ số mờ hoặc nhỏ.",
    )
    c_lt, c_tt = st.columns(2)
    with c_lt:
        low_text = st.slider(
            "CRAFT Low Text",
            min_value=0.10,
            max_value=0.60,
            value=0.30,
            step=0.05,
            help="Hạ xuống (0.20-0.30) giúp CRAFT không bỏ sót chữ số mảnh ở rìa.",
        )
    with c_tt:
        text_threshold = st.slider(
            "CRAFT Text Threshold",
            min_value=0.30,
            max_value=0.90,
            value=0.65,
            step=0.05,
            help="Ngưỡng xác định tâm vùng chữ của CRAFT.",
        )
    decoder = st.radio(
        "Bộ giải mã CTC (Decoder)",
        options=["greedy", "beamsearch"],
        horizontal=True,
        help="Beam Search cân nhắc nhiều ứng viên chuỗi hơn khi chữ số bị mờ/dễ nhầm.",
    )
    use_allowlist = st.checkbox(
        "Giới hạn tập ký tự (A-Z, 0-9)",
        value=True,
        help="Loại trừ các ký tự lạ ngoài chữ cái Latin hoa và chữ số.",
    )
    normalize_output = st.checkbox(
        "Chuẩn hóa chuỗi (Bỏ dấu '-', '.' & khoảng trắng)",
        value=True,
        help="Tắt để giữ định dạng gốc phục vụ quan sát trực tiếp (ví dụ: 17-AE 017.89).",
    )
    fix_vn_confusions = st.checkbox(
        "Hiệu chỉnh nhầm lẫn chữ/số theo cấu trúc biển số VN (Z↔2, O↔0, I↔1, B↔8)",
        value=True,
        help="Ép đúng kiểu số/chữ theo vị trí trên biển số VN (2 số đầu: mã tỉnh -> số; vị trí 3: seri -> chữ; đuôi -> số).",
    )
    plate_format = st.selectbox(
        "Khuôn dạng biển số VN áp dụng khi hiệu chỉnh",
        options=["auto", "car_1_letter", "moto_2_letter"],
        format_func=lambda f: {
            "auto": "Tự động nhận biết (≤8 ký tự: Ô tô, ≥9 ký tự: Xe máy)",
            "car_1_letter": "Ô tô 1 chữ cái (NN-X DDDDD — vị trí 4 luôn là SỐ)",
            "moto_2_letter": "Xe máy 2 chữ cái (NN-XX DDDDD — vị trí 3-4 là CHỮ)",
        }[f],
        disabled=not fix_vn_confusions,
    )
    st.markdown("**✂️ Tham số tách từng ký tự (Xử lý ảnh Contour)**")
    c_sh1, c_sh2 = st.columns(2)
    with c_sh1:
        min_h_ratio = st.slider("Cao tối thiểu (% ảnh)", 0.10, 0.50, 0.22, 0.02)
    with c_sh2:
        max_h_ratio = st.slider("Cao tối đa (% ảnh)", 0.55, 0.98, 0.92, 0.02)

    return (
        OCRConfig(
            min_confidence=min_conf,
            decoder=decoder,
            use_allowlist=use_allowlist,
            low_text=low_text,
            text_threshold=text_threshold,
            normalize_output=normalize_output,
            fix_vn_confusions=fix_vn_confusions,
            plate_format=plate_format,
        ),
        min_h_ratio,
        max_h_ratio,
    )


def main() -> None:
    _init_session_defaults()
    service = load_service()

    st.title("🚗 HỆ THỐNG NHẬN DIỆN BIỂN SỐ XE TỰ ĐỘNG (ALPR)")
    st.markdown(
        "Phòng thí nghiệm trực quan từng giai đoạn: **Phát hiện BBox (YOLO)** ➔ "
        "**Xử lý ảnh số (OpenCV)** ➔ **Nhận dạng ký tự (EasyOCR)** ➔ **Đánh giá & So sánh định lượng**."
    )

    with st.expander("📥 Bước 0: Tải ảnh phương tiện đầu vào", expanded=True):
        image_bgr, source_caption = _load_input_image()

    if image_bgr is None:
        return

    top_summary_placeholder = st.empty()

    st.divider()

    # =========================================================================
    # TẦNG 1: PHÁT HIỆN BBOX (YOLO)
    # =========================================================================
    st.header("1️⃣ Giai đoạn 1: Phát hiện vùng biển số (YOLO Detection)")
    s1_left, s1_right = st.columns([1.0, 2.0], gap="large")
    with s1_left:
        det_cfg = _render_stage1_controls()
        force_full_image = st.checkbox(
            "Dùng toàn bộ ảnh làm vùng biển số (ảnh chụp cận cảnh)",
            value=False,
            help="Bật nếu ảnh tải lên chỉ chụp sát biển số hoặc YOLO không bắt được khung.",
        )

    # Run Stage 1 detection immediately so Stage 1 shows live BBox right away!
    with st.spinner("Đang chạy phát hiện vùng biển số..."):
        t0 = time.perf_counter()
        detections = (
            []
            if force_full_image
            else service.detect_plates(image_bgr, det_cfg)
        )
        yolo_ms = (time.perf_counter() - t0) * 1000.0

    used_full_fallback = False
    if not detections:
        h_img, w_img = image_bgr.shape[:2]
        detections = [Detection(bbox=(0, 0, w_img, h_img), confidence=1.0)]
        used_full_fallback = True

    selected_idx = 0
    with s1_right:
        if used_full_fallback and not force_full_image:
            st.warning(
                "YOLO chưa phát hiện khung biển số ở ngưỡng Confidence hiện tại — "
                "đã tự động chuyển sang chế độ dùng toàn bộ ảnh để vẫn chạy được Giai đoạn 2, 3, 4. "
                "Bạn có thể giảm **Confidence** ở cột trái để YOLO dò lại."
            )
        elif force_full_image:
            st.info("Đang dùng toàn bộ ảnh làm vùng biển số đầu vào cho Giai đoạn 2 & 3.")

        if len(detections) > 1:
            selected_idx = st.selectbox(
                "Chọn biển số để phân tích chi tiết ở Giai đoạn 2 & 3",
                options=list(range(len(detections))),
                format_func=lambda i: (
                    f"Biển #{i + 1} — Độ tin cậy {detections[i].confidence:.2%} "
                    f"(bbox={detections[i].bbox})"
                ),
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("Số biển phát hiện", "0 (Dùng toàn ảnh)" if used_full_fallback else f"{len(detections)}")
        m2.metric("Thời gian YOLO", f"{yolo_ms:.1f} ms")
        m3.metric("Độ tin cậy vùng chọn", f"{detections[selected_idx].confidence:.2%}")

        annotated_yolo = draw_yolo_detections(
            image_bgr, detections, selected_index=selected_idx
        )
        sel_det = detections[selected_idx]
        x1, y1, x2, y2 = sel_det.bbox
        st.image(
            bgr_to_rgb(annotated_yolo),
            caption=(
                f"Ảnh phát hiện Bounding Box — Đang phân tích Vùng #{selected_idx + 1}: "
                f"tọa độ ({x1}, {y1}, {x2}, {y2}), kích thước {x2 - x1}×{y2 - y1} px"
            ),
            width="stretch",
        )

    st.divider()

    # =========================================================================
    # TẦNG 2: CẮT & TIỀN XỬ LÝ ẢNH SỐ (IMAGE PROCESSING)
    # =========================================================================
    st.header("2️⃣ Giai đoạn 2: Cắt vùng biển số & Tiền xử lý ảnh (Digital Image Processing)")
    s2_left, s2_right = st.columns([1.0, 2.0], gap="large")
    with s2_left:
        prep_cfg = _render_stage2_controls()

    # Crop & run multi-step DIP on selected plate
    t_prep_start = time.perf_counter()
    cropped_plate = service.image_processor.crop_plate(
        image_bgr,
        sel_det,
        padding_x=prep_cfg.padding_x,
        padding_y=prep_cfg.padding_y,
    )
    if cropped_plate is None or cropped_plate.size == 0:
        st.error("Không thể cắt vùng ảnh biển số hợp lệ.")
        return

    preprocessed_plate, prep_steps = service.image_processor.preprocess_with_steps(
        cropped_plate, config=prep_cfg
    )
    prep_ms = (time.perf_counter() - t_prep_start) * 1000.0

    with s2_right:
        st.markdown("**🔬 Trực quan hóa ảnh qua từng phép biến đổi xử lý ảnh**")
        # Display step cards in a responsive grid (3 columns per row)
        for row_start in range(0, len(prep_steps), 3):
            row_steps = prep_steps[row_start : row_start + 3]
            cols = st.columns(3, gap="medium")
            for col, step in zip(cols, row_steps):
                with col:
                    st.markdown(f"**{step.title}**")
                    st.image(bgr_to_rgb(step.image), width="stretch")
                    st.caption(step.description)
                    if step.extra_info:
                        st.info(step.extra_info)
                    st.caption(
                        f"Kích thước: `{step.metrics.width}×{step.metrics.height}` | "
                        f"Độ tương phản σ: `{step.metrics.contrast_std:.1f}` | "
                        f"Độ nét (Laplacian): `{step.metrics.sharpness_laplacian:.1f}`"
                    )

        st.markdown("**📊 Biểu đồ Histogram & Chỉ số chất lượng ảnh (Trước vs Sau xử lý)**")
        before_m = prep_steps[0].metrics
        after_m = prep_steps[-1].metrics

        qm1, qm2, qm3, qm4 = st.columns(4)
        qm1.metric(
            "Độ sáng TB (Mean)",
            f"{after_m.mean_brightness:.1f}",
            delta=f"{after_m.mean_brightness - before_m.mean_brightness:+.1f}",
        )
        qm2.metric(
            "Độ tương phản (σ)",
            f"{after_m.contrast_std:.1f}",
            delta=f"{after_m.contrast_std - before_m.contrast_std:+.1f}",
        )
        qm3.metric(
            "Độ sắc nét (Laplacian)",
            f"{after_m.sharpness_laplacian:.1f}",
            delta=f"{after_m.sharpness_laplacian - before_m.sharpness_laplacian:+.1f}",
        )
        qm4.metric(
            "Thời gian tiền xử lý",
            f"{prep_ms:.1f} ms",
            delta=f"Entropy {after_m.entropy:.2f} bit",
        )

        hist_fig = build_histogram_figure(before_m, after_m)
        st.pyplot(hist_fig, clear_figure=True)

    st.divider()

    # =========================================================================
    # TẦNG 3: NHẬN DẠNG KÝ TỰ (EasyOCR) & TÁCH KÝ TỰ + TRÍCH XUẤT TEXT
    # =========================================================================
    st.header("3️⃣ Giai đoạn 3: Tách & Nhận dạng ký tự (OCR) ➔ Trích xuất Biển số thành Text")
    s3_left, s3_right = st.columns([1.0, 2.0], gap="large")
    with s3_left:
        ocr_cfg, min_h_ratio, max_h_ratio = _render_stage3_controls()

    with st.spinner("Đang tách ký tự và nhận dạng bằng EasyOCR..."):
        t_ocr_start = time.perf_counter()
        ocr_detail = service.ocr_reader.read_detailed(preprocessed_plate, config=ocr_cfg)
        ocr_ms = (time.perf_counter() - t_ocr_start) * 1000.0

    seg_annotated, seg_chars = segment_plate_characters(
        preprocessed_plate,
        min_height_ratio=min_h_ratio,
        max_height_ratio=max_h_ratio,
    )

    with s3_right:
        annotated_ocr = draw_ocr_boxes(preprocessed_plate, ocr_detail)
        v_col1, v_col2 = st.columns(2, gap="medium")
        with v_col1:
            st.image(
                bgr_to_rgb(annotated_ocr),
                caption="1. Vùng chữ CRAFT & đọc chuỗi CRNN (EasyOCR)",
                width="stretch",
            )
        with v_col2:
            st.image(
                bgr_to_rgb(seg_annotated),
                caption=f"2. Tách từng ký tự bằng Xử lý ảnh Otsu + Contour ({len(seg_chars)} ký tự tách được)",
                width="stretch",
            )

        if seg_chars:
            st.markdown("**✂️ Dải các ký tự tách được từ trái sang phải, trên xuống dưới:**")
            char_cols = st.columns(min(10, len(seg_chars)))
            for idx, (bbox_c, char_img) in enumerate(seg_chars[:10]):
                with char_cols[idx]:
                    st.image(bgr_to_rgb(char_img), width="stretch")
                    st.caption(f"#{idx + 1}")

        om1, om2, om3 = st.columns(3)
        om1.metric("Độ tin cậy OCR TB", f"{ocr_detail.avg_confidence:.2%}")
        om2.metric("Số cụm / ký tự", f"{len(ocr_detail.boxes)} cụm | {len(seg_chars)} contour")
        om3.metric("Thời gian OCR", f"{ocr_ms:.1f} ms")

        st.markdown("**📄 Kết quả trích xuất biển số thành Text (sẵn sàng sao chép / tải về):**")
        if ocr_detail.final_text:
            res_c1, res_c2 = st.columns([2.2, 1.0])
            with res_c1:
                st.code(ocr_detail.final_text, language=None)
            with res_c2:
                st.download_button(
                    "⬇️ Tải kết quả (.txt)",
                    data=ocr_detail.final_text,
                    file_name="license_plate.txt",
                    mime="text/plain",
                    width="stretch",
                )
        else:
            st.warning("Không đọc được ký tự hợp lệ trên ảnh đã xử lý.")

        st.markdown(
            f"- **OCR thô (Raw):** `{ocr_detail.raw_text or 'None'}`  |  "
            f"**Sau chuẩn hóa:** `{ocr_detail.normalized_text or 'None'}`  |  "
            f"**Sau hậu xử lý VN:** `{ocr_detail.final_text or 'None'}`"
        )

        if ocr_detail.postprocess_notes:
            with st.expander("Chi tiết nhật ký hậu xử lý & hiệu chỉnh ký tự", expanded=True):
                for note in ocr_detail.postprocess_notes:
                    st.write(f"• {note}")

        with st.expander("💡 Cách chỉnh thông số khi OCR đọc thiếu chữ số hoặc nhầm Z ↔ 2, O ↔ 0"):
            st.markdown(
                "- **Bị đọc thiếu chữ số ở đầu/cuối biển:** tăng `Padding ngang/dọc (%)` và `Đệm viền (px)` ở Giai đoạn 2; tăng `Phóng đại (Scale)` lên `2.5×`–`3.0×`; giảm `CRAFT Low Text` xuống `0.20`–`0.25` và giảm `Min OCR Conf` xuống `0.05`.\n"
                "- **Bị nhầm chữ và số (`Z ↔ 2`, `O ↔ 0`, `I ↔ 1`, `B ↔ 8`, `S ↔ 5`):** bật **Hiệu chỉnh nhầm lẫn theo cấu trúc biển số VN** ở cột trái Giai đoạn 3 và chọn đúng khuôn dạng biển (`Ô tô 1 chữ cái` hoặc `Xe máy 2 chữ cái`); đồng thời thử tắt phân ngưỡng nhị phân gắt hoặc dùng **Unsharp Masking + Morphology Closing** để giữ nguyên nét chéo của chữ `Z` / đường cong của số `2`."
            )

        if ocr_detail.boxes:
            box_rows = [
                {
                    "Thứ tự đọc": idx + 1,
                    "Văn bản thô": b.raw_text,
                    "Độ tin cậy": f"{b.confidence:.2%}",
                    "Tâm (x, y)": f"({b.center_x:.1f}, {b.center_y:.1f})",
                }
                for idx, b in enumerate(ocr_detail.boxes)
            ]
            st.dataframe(pd.DataFrame(box_rows), width="stretch", hide_index=True)

    # Populate prominent extracted text summary banner right below Step 0!
    with top_summary_placeholder.container():
        st.subheader("🧾 Kết quả trích xuất biển số xe thành Text")
        t_c1, t_c2, t_c3, t_c4 = st.columns([1.8, 1.0, 1.0, 1.0])
        with t_c1:
            if ocr_detail.final_text:
                st.success(f"Biển số nhận diện: **{ocr_detail.final_text}**")
                st.code(ocr_detail.final_text, language=None)
            else:
                st.warning("Chưa trích xuất được chuỗi biển số — hãy tinh chỉnh thông số ở các giai đoạn bên dưới.")
        with t_c2:
            st.metric("Độ tin cậy YOLO", f"{sel_det.confidence:.2%}")
        with t_c3:
            st.metric("Độ tin cậy OCR TB", f"{ocr_detail.avg_confidence:.2%}")
        with t_c4:
            st.metric("Tổng thời gian", f"{yolo_ms + prep_ms + ocr_ms:.0f} ms")

    st.divider()

    # =========================================================================
    # TẦNG 4: TỔNG HỢP & SO SÁNH HIỆU QUẢ (CÓ vs KHÔNG TIỀN XỬ LÝ)
    # =========================================================================
    st.header("4️⃣ Giai đoạn 4: Tổng hợp & So sánh hiệu quả Có vs Không tiền xử lý")

    raw_crop_no_pad = service.image_processor.crop_plate(image_bgr, sel_det, 0.0, 0.0)
    baseline_detail, baseline_ms, baseline_err = (
        service.run_ocr_baseline(raw_crop_no_pad, ocr_config=ocr_cfg)
        if raw_crop_no_pad is not None
        else (None, 0.0, "Không cắt được ảnh")
    )

    gt_input = st.text_input(
        "Nhập biển số thực tế (Ground Truth - tùy chọn) để tính chỉ số định lượng (Chương 2.7)",
        value="",
        key=f"gt_input_{source_caption}",
        placeholder="Ví dụ: 30A56789 hoặc 17AE01789",
    )

    comp_col1, comp_col2 = st.columns(2, gap="large")
    with comp_col1:
        st.subheader("🅰️ Không tiền xử lý (Ảnh cắt thô)")
        if raw_crop_no_pad is not None:
            st.image(
                bgr_to_rgb(draw_ocr_boxes(raw_crop_no_pad, baseline_detail)),
                caption=f"Ảnh cắt thô ({raw_crop_no_pad.shape[1]}×{raw_crop_no_pad.shape[0]} px)",
                width="stretch",
            )
        base_text = baseline_detail.final_text if baseline_detail else None
        base_conf = baseline_detail.avg_confidence if baseline_detail else 0.0
        st.write(f"**Kết quả OCR:** `{base_text or 'Không đọc được'}`")
        st.write(f"**Độ tin cậy OCR TB:** `{base_conf:.2%}` | **Thời gian OCR:** `{baseline_ms:.1f} ms`")
        if baseline_err:
            st.error(baseline_err)

    with comp_col2:
        st.subheader("🅱️ Có tiền xử lý (Cấu hình hiện tại)")
        st.image(
            bgr_to_rgb(annotated_ocr),
            caption=f"Ảnh sau xử lý ({preprocessed_plate.shape[1]}×{preprocessed_plate.shape[0]} px)",
            width="stretch",
        )
        cur_text = ocr_detail.final_text
        cur_conf = ocr_detail.avg_confidence
        st.write(f"**Kết quả OCR:** `{cur_text or 'Không đọc được'}`")
        st.write(
            f"**Độ tin cậy OCR TB:** `{cur_conf:.2%}` "
            f"(chênh `{cur_conf - base_conf:+.2%}`) | **Thời gian xử lý + OCR:** `{prep_ms + ocr_ms:.1f} ms`"
        )

    if gt_input.strip():
        gt_clean = gt_input.strip()
        gt_norm = normalize_plate_text(gt_clean)
        base_char_acc = character_accuracy(base_text, gt_clean)
        cur_char_acc = character_accuracy(cur_text, gt_clean)
        base_lev = levenshtein_distance(normalize_plate_text(base_text), gt_norm)
        cur_lev = levenshtein_distance(normalize_plate_text(cur_text), gt_norm)
        base_seq = is_sequence_match(base_text, gt_clean)
        cur_seq = is_sequence_match(cur_text, gt_clean)

        st.markdown("**📈 Bảng đánh giá định lượng theo công thức Chương 2.7**")
        ev1, ev2, ev3, ev4 = st.columns(4)
        ev1.metric(
            "Character Accuracy (Có XL)",
            f"{cur_char_acc:.1f}%",
            delta=f"{cur_char_acc - base_char_acc:+.1f}% so với không XL",
        )
        ev2.metric(
            "Levenshtein Distance (Có XL)",
            f"{cur_lev}",
            delta=f"{cur_lev - base_lev:+d} lỗi so với không XL",
            delta_color="inverse",
        )
        ev3.metric(
            "Khớp toàn chuỗi (Có XL)",
            "Đạt ✅" if cur_seq else "Chưa đạt ❌",
            delta="Baseline: Đạt" if base_seq else "Baseline: Chưa đạt",
            delta_color="off",
        )
        ev4.metric(
            "Tổng thời gian toàn quy trình",
            f"{yolo_ms + prep_ms + ocr_ms:.1f} ms",
            delta=f"YOLO {yolo_ms:.0f} + XL {prep_ms:.0f} + OCR {ocr_ms:.0f} ms",
            delta_color="off",
        )

    # Full summary across all detected plates if > 1 plate exists
    if len(detections) > 1:
        st.markdown("**📋 Tổng hợp toàn bộ các biển số phát hiện được trong ảnh**")
        full_trace = service.recognize_detailed(
            image_bgr,
            detector_config=det_cfg,
            preprocess_config=prep_cfg,
            ocr_config=ocr_cfg,
        )
        summary_rows = [
            {
                "Biển số #": pt.plate_index,
                "BBox (x1, y1, x2, y2)": str(pt.detection.bbox),
                "YOLO Conf": f"{pt.detection.confidence:.2%}",
                "Kết quả OCR": pt.final_text or "None",
                "OCR Conf": f"{pt.ocr_detail.avg_confidence:.2%}" if pt.ocr_detail else "0.00%",
                "Lỗi": pt.error or "-",
            }
            for pt in full_trace.plate_traces
        ]
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
