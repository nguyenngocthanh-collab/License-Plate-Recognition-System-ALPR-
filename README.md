# License Plate Recognition System (ALPR)

An image-based automatic license plate recognition application built with Python, OpenCV, Ultralytics YOLO, EasyOCR, and Streamlit. The application detects plate regions, crops and preprocesses each detection, reads text, and displays boxes, confidence scores, and OCR results.

## Pipeline and architecture

`Uploaded JPG/JPEG/PNG → BGR image → YOLO detector → Detection(bbox, confidence) → crop and grayscale/upscale → EasyOCR → RecognitionResult → Streamlit`

The Streamlit app is presentation-only; `RecognitionService` coordinates detection, image processing, and OCR. The detector and OCR reader are independent modules. `Detection` is defined once in `src/models/schemas.py`.

```text
ALPR/
├── app.py
├── models/
│   └── license_plate_detector.pt
├── src/
│   ├── core/
│   │   ├── detector.py
│   │   ├── image_processor.py
│   │   └── ocr.py
│   ├── models/schemas.py
│   └── services/recognition_service.py
└── tests/
```

## Setup

Python 3.10 or later is required. From the repository root:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The dependencies are listed in the root `requirements.txt`; `ALPR/requirements.txt` forwards to it for installs initiated from the application directory. For CUDA inference, install the PyTorch build compatible with your CUDA setup before/after the requirements install as directed by the official PyTorch selector. CPU inference is selected automatically when CUDA is unavailable.

## Run the application

```bash
cd ALPR
streamlit run app.py
```

The detector uses the existing weights at `ALPR/models/license_plate_detector.pt`, resolved relative to its source file rather than the current working directory. The model is not retrained or replaced. YOLO weights are initialized once per process; Streamlit creates the service when recognition is requested. The first EasyOCR initialization may download its language model, so network access may be required on first use.

## Tests

From the repository root:

```bash
cd ALPR
python -m pytest -q
```

Unit tests mock model outputs and OCR results; they do not measure real-world detection/OCR accuracy. A real inference smoke test requires the model weights and EasyOCR language data.

## Model and licensing

The pretrained file is retained at `models/license_plate_detector.pt` and is the project's supplied model. Its upstream provenance/source URL is not included in the repository materials available here; the upstream repository does not provide an explicit license. Confirm permission and applicable terms before redistributing or using the weights commercially. This note does not alter the repository's Apache-2.0 license for project code or grant a license to model weights or datasets.

## Limitations

- Recognition is limited to still images; video and live camera input are not implemented.
- OCR output is normalized to uppercase alphanumeric characters and may not preserve spacing or plate formatting.
- Detection and OCR accuracy depend on the supplied weights, image quality, lighting, and plate orientation.
- CUDA behavior depends on a locally installed compatible PyTorch/CUDA stack; CPU is the fallback.
- No database/history persistence is implemented.
