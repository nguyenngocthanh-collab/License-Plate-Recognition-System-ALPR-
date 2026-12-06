from src.core.detector import detect_plates
from image_processor import ImageProcessor
from ocr_reader import OCRReader


class RecognitionService:
    """
    Điều phối quy trình nhận diện biển số xe.
    """

    def __init__(self):
        self.image_processor = ImageProcessor()
        self.ocr_reader = OCRReader()

    def recognize(self, image):
        print("\n========== DEBUG ALPR ==========")

        if image is None:
            print("[DEBUG] Image is None")
            return None

        # Bước 1: YOLO phát hiện biển số
        detections = detect_plates(image)

        print(f"[DEBUG] YOLO detections: {len(detections)}")

        if not detections:
            print("[DEBUG] YOLO không phát hiện biển số")
            return None

        # Bước 2: Crop, tiền xử lý và OCR
        for i, detection in enumerate(detections):
            bbox = detection.bbox

            print(
                f"[DEBUG] Detection {i + 1}: "
                f"bbox={bbox}, confidence={detection.confidence:.4f}"
            )

            # Crop biển số
            plate = self.image_processor.crop_plate(image, bbox)

            if plate is None or plate.size == 0:
                print("[DEBUG] Crop rỗng")
                continue

            print(f"[DEBUG] Crop shape: {plate.shape}")

            # Tiền xử lý
            processed_plate = self.image_processor.preprocess(plate)

            print(f"[DEBUG] Preprocessed shape: {processed_plate.shape}")

            # OCR
            result = self.ocr_reader.read(processed_plate)

            print(f"[DEBUG] OCR result: {result}")

            if result:
                print(f"[DEBUG] FINAL RESULT: {result}")
                print("===============================\n")
                return result

        print("[DEBUG] Không OCR được biển số nào")
        print("===============================\n")
        return None