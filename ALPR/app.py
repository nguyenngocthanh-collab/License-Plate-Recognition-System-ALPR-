import cv2
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.services.recognition_service import RecognitionService


st.set_page_config(page_title="Nhận diện biển số xe", page_icon="🚗", layout="centered")
st.title("🚗 Hệ thống nhận diện biển số xe")
st.write("Tải ảnh phương tiện lên để phát hiện và nhận dạng biển số.")

uploaded_file = st.file_uploader("Chọn ảnh phương tiện", type=["jpg", "jpeg", "png"])
if uploaded_file is None:
    st.info("Vui lòng tải lên ảnh JPG, JPEG hoặc PNG để bắt đầu.")
    st.stop()

try:
    image = Image.open(uploaded_file).convert("RGB")
except (UnidentifiedImageError, OSError) as error:
    st.error(f"Không thể đọc ảnh đã tải lên: {error}")
    st.stop()

st.subheader("Ảnh đầu vào")
st.image(image, caption="Ảnh đã tải lên", use_container_width=True)

if st.button("🔍 Nhận diện biển số", use_container_width=True):
    image_bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    try:
        with st.spinner("Đang phát hiện và nhận dạng biển số..."):
            service = RecognitionService()
            results = service.recognize(image_bgr)
        if not results:
            st.warning("Không phát hiện biển số trong ảnh.")
        else:
            annotated = np.asarray(image).copy()
            for result in results:
                x1, y1, x2, y2 = result.detection.bbox
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 3)
                label = f"{result.detection.confidence:.2f}"
                if result.text:
                    label = f"{result.text} ({label})"
                cv2.putText(annotated, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 0), 2)
            st.subheader("Phát hiện")
            st.image(annotated, caption="Bounding boxes và confidence", use_container_width=True)
            st.subheader("Kết quả nhận dạng")
            for index, result in enumerate(results, start=1):
                st.write(f"**Biển số {index}** — confidence {result.detection.confidence:.3f}")
                if result.text:
                    st.success(result.text)
                elif result.error:
                    st.warning(f"Không đọc được biển số: {result.error}")
                else:
                    st.warning("Không phát hiện được ký tự OCR.")
    except Exception as error:
        st.error(f"Không thể xử lý ảnh: {error}")
