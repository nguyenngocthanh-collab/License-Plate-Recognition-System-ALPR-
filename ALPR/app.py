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
from src.core.rectification import RectificationConfig
from src.core.visualizer import bgr_to_rgb, draw_yolo_detections
from src.models.schemas import (
    Detection,
    DetectorConfig,
    OCRConfig,
    PreprocessConfig,
)
from src.services.recognition_service import RecognitionService


st.set_page_config(
    page_title="ALPR - Nhận diện Biển số xe",
    page_icon="🚗",
    layout="wide",
)


@st.cache_resource
def load_service() -> RecognitionService:
    return RecognitionService()


def _load_uploaded_image() -> tuple[np.ndarray | None, str]:
    uploaded_file = st.file_uploader(
        "Tải ảnh phương tiện (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
    )
    if uploaded_file is None:
        return None, ""

    try:
        pil_img = Image.open(uploaded_file).convert("RGB")
        image_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        caption = f"{uploaded_file.name} ({image_bgr.shape[1]}×{image_bgr.shape[0]} px)"
        return image_bgr, caption
    except (UnidentifiedImageError, OSError) as exc:
        st.error(f"Không thể đọc tệp ảnh: {exc}")
        return None, ""


def _render_sidebar() -> tuple[DetectorConfig, bool, bool, PreprocessConfig, OCRConfig, str]:
    with st.sidebar:
        st.header("⚙️ Cấu hình Pipeline")

        yolo_conf = st.slider(
            "1. Ngưỡng tin cậy YOLO",
            min_value=0.05,
            max_value=0.90,
            value=0.25,
            step=0.05,
        )
        force_full_image = st.checkbox(
            "Dùng toàn bộ ảnh (ảnh chụp cận biển số)",
            value=False,
        )
        use_rectification = st.checkbox(
            "2. Bật làm phẳng biển số (Rectification)",
            value=True,
        )

        st.markdown("**3. Tiền xử lý ảnh tối giản**")
        use_clahe = st.checkbox("Tăng tương phản CLAHE", value=True)
        use_denoise = st.checkbox("Khử nhiễu nhẹ (Bilateral)", value=False)

        st.markdown("**4. Hậu xử lý biển số VN (OCR)**")
        fix_vn_confusions = st.checkbox("Hiệu chỉnh ký tự dễ nhầm VN", value=True)
        plate_format = st.selectbox(
            "Khuôn dạng biển",
            options=["auto", "car_1_letter", "moto_2_letter"],
            format_func=lambda f: {
                "auto": "Tự động (Auto)",
                "car_1_letter": "Ô tô 1 chữ cái (30A-12345)",
                "moto_2_letter": "Xe máy 2 chữ (17AE-01789)",
            }[f],
            disabled=not fix_vn_confusions,
        )

        gt_text = st.text_input(
            "5. Biển số thực tế (Ground Truth - tùy chọn)",
            value="",
            placeholder="Ví dụ: 51F79512",
        )

    det_cfg = DetectorConfig(confidence=yolo_conf)
    prep_cfg = PreprocessConfig(
        enabled=True,
        use_clahe=use_clahe,
        use_denoise=use_denoise,
        scale_factor=2.0,
    )
    ocr_cfg = OCRConfig(
        min_confidence=0.15,
        normalize_output=True,
        fix_vn_confusions=fix_vn_confusions,
        plate_format=plate_format,
    )
    return det_cfg, force_full_image, use_rectification, prep_cfg, ocr_cfg, gt_text.strip()


def _draw_rect_overlay(crop: np.ndarray, corners: np.ndarray) -> np.ndarray:
    canvas = crop.copy()
    pts = np.rint(corners).astype(int)
    cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], True, (0, 220, 0), 2)
    for idx, (cx, cy) in enumerate(pts, start=1):
        cv2.circle(canvas, (int(cx), int(cy)), 4, (0, 0, 255), -1)
        cv2.putText(
            canvas,
            str(idx),
            (int(cx) + 4, int(cy) - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def main() -> None:
    service = load_service()
    st.title("🚗 Hệ thống Nhận diện Biển số xe (ALPR)")
    st.caption("Pipeline gọn nhẹ: **YOLO Detection ➔ Làm phẳng bề mặt ➔ CLAHE + Bicubic ➔ Fast Plate OCR (CCT-S v2)**")

    det_cfg, force_full_image, use_rectification, prep_cfg, ocr_cfg, gt_text = _render_sidebar()

    image_bgr, source_caption = _load_uploaded_image()
    if image_bgr is None:
        st.info("Vui lòng tải lên một ảnh phương tiện ở trên để bắt đầu nhận diện.")
        return

    # Bước 1: Phát hiện vùng biển số bằng YOLO (hoặc dùng toàn bộ ảnh nếu cận cảnh).
    t0 = time.perf_counter()
    yolo_detections = [] if force_full_image else service.detect_plates(image_bgr, det_cfg)
    yolo_ms = (time.perf_counter() - t0) * 1000.0

    used_full_fallback = False
    if not yolo_detections:
        h_img, w_img = image_bgr.shape[:2]
        detections = [Detection(bbox=(0, 0, w_img, h_img), confidence=1.0)]
        used_full_fallback = True
    else:
        detections = yolo_detections

    # Chạy toàn bộ pipeline trên danh sách detection đã chốt.
    trace = service.recognize_detailed(
        image_bgr,
        detector_config=det_cfg,
        preprocess_config=prep_cfg,
        ocr_config=ocr_cfg,
        rectification_config=RectificationConfig(),
        use_rectification=use_rectification,
        detections=detections,
    )

    selected_idx = 0
    if len(trace.plate_traces) > 1:
        selected_idx = st.selectbox(
            "Chọn biển số để xem chi tiết từng bước",
            options=list(range(len(trace.plate_traces))),
            format_func=lambda i: (
                f"Biển #{i + 1} · {trace.plate_traces[i].final_text or 'Chưa đọc được'} "
                f"(YOLO {trace.plate_traces[i].detection.confidence:.1%})"
            ),
        )

    active = trace.plate_traces[selected_idx]
    ocr_detail = active.ocr_detail
    ocr_conf = ocr_detail.avg_confidence if ocr_detail else 0.0
    total_ms = yolo_ms + active.preprocess_time_ms + active.ocr_time_ms

    # Top Result Banner
    st.subheader("🧾 Kết quả nhận diện")
    b1, b2, b3, b4 = st.columns([2.0, 1.0, 1.0, 1.0])
    with b1:
        if active.final_text:
            st.success(f"Biển số: **{active.final_text}**")
            c_code, c_dl = st.columns([2.0, 1.0])
            with c_code:
                st.code(active.final_text, language=None)
            with c_dl:
                st.download_button(
                    "⬇️ Tải .txt",
                    data=active.final_text,
                    file_name="license_plate.txt",
                    mime="text/plain",
                    width="stretch",
                )
        else:
            st.warning("Chưa nhận dạng được ký tự hợp lệ trên vùng biển số.")
    b2.metric("Độ tin cậy YOLO", f"{active.detection.confidence:.1%}")
    b3.metric("Độ tin cậy OCR TB", f"{ocr_conf:.1%}")
    b4.metric("Tổng thời gian", f"{total_ms:.0f} ms")

    st.divider()

    # Bước 1: Phát hiện biển số (YOLO)
    st.subheader("1️⃣ Bước 1: Phát hiện vùng biển số (YOLO)")
    if force_full_image:
        st.info("Đang dùng toàn bộ ảnh theo tùy chọn cận cảnh.")
    elif used_full_fallback:
        st.warning("YOLO không phát hiện biển số ở ngưỡng hiện tại — đang dùng toàn bộ ảnh để tiếp tục xử lý.")

    col_orig, col_det = st.columns(2, gap="large")
    with col_orig:
        st.image(bgr_to_rgb(image_bgr), caption=f"Ảnh gốc: {source_caption}", width="stretch")
    with col_det:
        annotated = draw_yolo_detections(image_bgr, detections, selected_index=selected_idx)
        x1, y1, x2, y2 = active.detection.bbox
        st.image(
            bgr_to_rgb(annotated),
            caption=f"Vùng chọn #{selected_idx + 1}: ({x1}, {y1})–({x2}, {y2}) · {x2 - x1}×{y2 - y1} px · {yolo_ms:.1f} ms",
            width="stretch",
        )

    st.divider()

    # Bước 2: Làm phẳng bề mặt biển số
    st.subheader("2️⃣ Bước 2: Làm phẳng bề mặt biển số (Rectification)")
    rect = active.rectification
    if use_rectification and rect is not None and rect.success and rect.rectified_image is not None:
        st.success(
            f"Đã làm phẳng chuẩn 4 góc · chất lượng hình học `{rect.quality:.2f}` · "
            f"`{rect.output_width}×{rect.output_height} px`"
        )
        r_c1, r_c2 = st.columns(2, gap="large")
        with r_c1:
            overlay = _draw_rect_overlay(rect.original_crop, rect.corners_crop)
            st.image(bgr_to_rgb(overlay), caption="4 góc biển số phát hiện trên crop YOLO", width="stretch")
        with r_c2:
            st.image(bgr_to_rgb(rect.rectified_image), caption="Biển số sau làm phẳng (Perspective Warp)", width="stretch")
    else:
        reason = rect.failure_reason if rect is not None and rect.failure_reason else "Đang tắt chỉnh phối cảnh"
        st.info(f"Dùng vùng cắt YOLO trực tiếp ({reason}).")
        if active.cropped_plate is not None:
            st.image(bgr_to_rgb(active.cropped_plate), caption="Ảnh cắt vùng biển số", width=360)

    st.divider()

    # Bước 3: Tiền xử lý tối giản
    st.subheader("3️⃣ Bước 3: Tiền xử lý tối giản (CLAHE + Bicubic)")
    if active.preprocess_steps:
        first_step = active.preprocess_steps[0]
        last_step = active.preprocess_steps[-1]
        p_c1, p_c2 = st.columns(2, gap="large")
        with p_c1:
            st.image(
                bgr_to_rgb(first_step.image),
                caption=f"Trước xử lý ({first_step.metrics.width}×{first_step.metrics.height} px · σ={first_step.metrics.contrast_std:.1f})",
                width="stretch",
            )
        with p_c2:
            st.image(
                bgr_to_rgb(last_step.image),
                caption=(
                    f"Sau xử lý ({last_step.metrics.width}×{last_step.metrics.height} px · "
                    f"σ={last_step.metrics.contrast_std:.1f} · nét={last_step.metrics.sharpness_laplacian:.1f})"
                ),
                width="stretch",
            )

    st.divider()

    # Bước 4: Nhận dạng ký tự (Fast Plate OCR)
    st.subheader("4️⃣ Bước 4: Nhận dạng ký tự (Fast Plate OCR - CCT-S v2)")
    if active.error:
        st.error(f"Lỗi pipeline: {active.error}")
    elif ocr_detail is not None:
        o_c1, o_c2 = st.columns([1.2, 1.0], gap="large")
        with o_c1:
            st.markdown(
                f"- **OCR thô (CCT-S v2):** `{ocr_detail.raw_text or 'None'}`\n"
                f"- **Sau chuẩn hóa:** `{ocr_detail.normalized_text or 'None'}`\n"
                f"- **Kết quả cuối:** `{ocr_detail.final_text or 'None'}`\n"
                f"- **Thời gian OCR:** `{active.ocr_time_ms:.1f} ms`"
            )
            if ocr_detail.postprocess_notes:
                st.markdown("**Nhật ký hậu xử lý:**")
                for note in ocr_detail.postprocess_notes:
                    st.write(f"• {note}")
        with o_c2:
            if ocr_detail.char_confidences:
                df_chars = pd.DataFrame(
                    [
                        {"Vị trí": idx + 1, "Ký tự": ch, "Độ tin cậy": f"{prob:.2%}"}
                        for idx, (ch, prob) in enumerate(ocr_detail.char_confidences)
                    ]
                )
                st.dataframe(df_chars, width="stretch", hide_index=True)

    if gt_text:
        st.markdown("**📈 Đánh giá định lượng so với Ground Truth**")
        gt_norm = normalize_plate_text(gt_text)
        pred_norm = normalize_plate_text(active.final_text)
        acc = character_accuracy(active.final_text, gt_text)
        lev = levenshtein_distance(pred_norm, gt_norm)
        matched = is_sequence_match(active.final_text, gt_text)
        g1, g2, g3 = st.columns(3)
        g1.metric("Character Accuracy", f"{acc:.1f}%")
        g2.metric("Levenshtein Distance", f"{lev}")
        g3.metric("Khớp toàn chuỗi", "Đạt ✅" if matched else "Chưa đạt ❌")

    if len(trace.plate_traces) > 1:
        st.divider()
        st.subheader("📋 Tổng hợp tất cả biển số trong ảnh")
        rows = [
            {
                "Biển #": pt.plate_index,
                "BBox": str(pt.detection.bbox),
                "YOLO Conf": f"{pt.detection.confidence:.1%}",
                "Làm phẳng": "Có" if (pt.rectification and pt.rectification.success) else "Fallback",
                "Kết quả": pt.final_text or "None",
                "OCR Conf": f"{pt.ocr_detail.avg_confidence:.1%}" if pt.ocr_detail else "0.0%",
            }
            for pt in trace.plate_traces
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
