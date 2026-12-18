# Hệ thống nhận diện biển số xe (ALPR)

Ứng dụng web nhận diện biển số từ ảnh tĩnh. Người dùng tải ảnh JPG/JPEG/PNG lên giao diện Streamlit; hệ thống phát hiện vùng biển số bằng YOLO, thử làm phẳng góc chụp, tiền xử lý ảnh, rồi đọc ký tự bằng Fast Plate OCR (CCT-S v2). Ứng dụng hiển thị kết quả, độ tin cậy, ảnh trung gian và thời gian xử lý.

## Kiến trúc và luồng xử lý

```text
Ảnh tải lên
  → app.py: chuyển ảnh sang BGR, nhận cấu hình giao diện
  → YOLO: phát hiện biển số, trả về Detection(bbox, confidence)
  → Rectification: tìm bốn góc và làm phẳng phối cảnh
       └─ nếu không thành công: dùng vùng cắt YOLO
  → ImageProcessor: CLAHE tùy chọn, khử nhiễu tùy chọn, phóng đại Bicubic
  → Fast Plate OCR: nhận dạng ký tự và độ tin cậy
  → chuẩn hóa / hiệu chỉnh ký tự dễ nhầm theo định dạng biển số VN
  → Streamlit: hiển thị kết quả, các bước trung gian và chỉ số so sánh tùy chọn
```

`RecognitionService` điều phối các bước xử lý. Nếu YOLO không tìm thấy biển số, giao diện có thể tiếp tục với toàn bộ ảnh; cũng có tùy chọn bỏ qua YOLO cho ảnh chụp cận cảnh biển số.

## Cấu trúc source cần biết

```text
ALPR/
├── app.py                         # Giao diện Streamlit và điểm vào ứng dụng
├── models/
│   └── license_plate_detector.pt  # Trọng số YOLO có sẵn
├── src/
│   ├── services/
│   │   └── recognition_service.py # Điều phối pipeline và lưu trace từng bước
│   ├── core/
│   │   ├── detector.py            # YOLO: phát hiện và trả về bounding box
│   │   ├── rectification.py       # Tìm bốn góc, biến đổi phối cảnh
│   │   ├── image_processor.py     # Cắt ảnh, CLAHE, lọc nhiễu, phóng đại, metrics
│   │   ├── ocr.py                 # Fast Plate OCR và hậu xử lý biển số VN
│   │   ├── metrics.py             # Chuẩn hóa và so sánh với Ground Truth
│   │   └── visualizer.py          # Vẽ khung phát hiện và đổi màu ảnh để hiển thị
│   ├── models/
│   │   └── schemas.py             # Detection, cấu hình và kết quả dùng chung
│   ├── data/
│   │   └── filter_dataset.py      # Script phụ trợ xử lý nhãn dataset, không chạy cùng app
│   └── plate_detection/           # Interface cũ, không thuộc pipeline hiện tại
└── tests/                         # Unit tests cho các thành phần chính
```

### Đọc source theo thứ tự

1. `ALPR/app.py` — xem giao diện, đầu vào ảnh, cấu hình pipeline và cách kết quả được trình bày.
2. `ALPR/src/models/schemas.py` — nắm cấu trúc dữ liệu đi giữa các bước.
3. `ALPR/src/services/recognition_service.py` — theo dõi luồng điều phối từ detection đến OCR.
4. `ALPR/src/core/detector.py` và `ALPR/models/license_plate_detector.pt` — tìm hiểu phát hiện biển số.
5. `ALPR/src/core/rectification.py` rồi `ALPR/src/core/image_processor.py` — xem cách làm phẳng và chuẩn bị ảnh.
6. `ALPR/src/core/ocr.py` — xem nhận dạng, lọc độ tin cậy và hiệu chỉnh ký tự.
7. `ALPR/src/core/metrics.py` và `ALPR/src/core/visualizer.py` — xem phần đánh giá và hiển thị phụ trợ.
8. `ALPR/tests/` — đọc các ví dụ kiểm tra hành vi; test giả lập model/OCR nên không đánh giá độ chính xác thực tế.

### Có thể bỏ qua khi chỉ muốn chạy hoặc đọc pipeline chính

- `ALPR/image_processor.py` và `ALPR/ocr_reader.py`: prototype cũ dùng EasyOCR, không được `app.py` sử dụng.
- `ALPR/src/plate_detection/`: interface cũ, không được pipeline hiện tại gọi.
- `ALPR/src/data/filter_dataset.py`: công cụ ngoại tuyến để lọc nhãn dataset, không cần khi chạy ứng dụng.
- `graphify-out/`, `ALPR/graphify-out/`: dữ liệu đồ thị/cache phân tích source, không phải thành phần ứng dụng.
- `Bao_cao_ALPR_Nhom8_updated.docx` và `HUONG_DAN_DOC_CODE_VA_CHAY_APP.txt`: tài liệu tham khảo; các hướng dẫn cần thiết để cài và chạy đã được đưa vào README này.

Không cần dataset huấn luyện để chạy ứng dụng: trọng số YOLO được cung cấp trong `ALPR/models/`. Không cần cài EasyOCR cho pipeline hiện tại.

## Yêu cầu

- Python 3.10 trở lên.
- Git.
- Kết nối Internet ở lần khởi chạy ứng dụng đầu tiên để tải model OCR ONNX nếu model chưa có trong cache.
- Có thể chạy trên CPU. YOLO tự chọn CUDA khi PyTorch nhận diện được GPU tương thích; thiết lập GPU là tùy chọn.

## Cài đặt và chạy

Các lệnh sau chạy từ thư mục mà bạn muốn lưu dự án. Dùng `requirements.txt` ở thư mục gốc vì tệp này bao gồm cả dependencies chạy ứng dụng và `pytest`.

### Linux / macOS

```bash
git clone https://github.com/nguyenngocthanh-collab/License-Plate-Recognition-System-ALPR-.git
cd License-Plate-Recognition-System-ALPR-
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cd ALPR
python -m streamlit run app.py
```

### Windows PowerShell

```powershell
git clone https://github.com/nguyenngocthanh-collab/License-Plate-Recognition-System-ALPR-.git
cd License-Plate-Recognition-System-ALPR-
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cd ALPR
python -m streamlit run app.py
```

Nếu PowerShell chặn kích hoạt môi trường ảo, chạy lệnh sau trong cửa sổ PowerShell hiện tại rồi kích hoạt lại:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Khi Streamlit khởi động, mở địa chỉ được in trên terminal (mặc định là <http://localhost:8501>), tải ảnh lên và chờ kết quả. Có thể nhấn `Ctrl+C` trong terminal để dừng ứng dụng.

## Chạy kiểm thử

Từ thư mục gốc của repository:

```bash
cd ALPR
python -m pytest -q
```

Unit tests kiểm tra logic bằng dữ liệu/model giả lập; để chạy nhận diện thực tế cần có trọng số trong `ALPR/models/` và cho phép tải model OCR ONNX khi khởi chạy lần đầu.
