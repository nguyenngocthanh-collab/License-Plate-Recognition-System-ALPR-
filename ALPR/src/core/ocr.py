import re
from typing import Any

import cv2
import numpy as np
from fast_plate_ocr import LicensePlateRecognizer

from src.models.schemas import OCRConfig, OCRDetail


DEFAULT_OCR_MODEL = "cct-s-v2-global-model"

LETTER_TO_DIGIT = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "T": "7",
    "B": "8",
}

DIGIT_TO_LETTER = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "8": "B",
}


def apply_vn_plate_confusion_fix(
    text: str,
    plate_format: str = "auto",
) -> tuple[str, list[str]]:
    """
    Apply position-aware character confusion correction for Vietnamese license plates.

    Supported formats:
      - 'auto': infers 1-letter car plate (len <= 8) vs 9-char plate (pos 3 can be digit or letter)
      - 'car_1_letter': NN + Letter + Digits (e.g. 30A12345)
      - 'moto_2_letter': NN + Letter + Letter + Digits (e.g. 17AE01789)
    """
    clean = re.sub(r"[^A-Z0-9]", "", text.upper())
    if len(clean) < 7:
        return clean, []

    chars = list(clean)
    notes: list[str] = []

    for idx in (0, 1):
        if chars[idx] in LETTER_TO_DIGIT:
            old = chars[idx]
            chars[idx] = LETTER_TO_DIGIT[old]
            notes.append(f"Vị trí {idx + 1} (mã tỉnh): '{old}' -> '{chars[idx]}'")

    if chars[2] in DIGIT_TO_LETTER:
        old = chars[2]
        chars[2] = DIGIT_TO_LETTER[old]
        notes.append(f"Vị trí 3 (seri chữ): '{old}' -> '{chars[2]}'")

    # Position 3 (4th char): digit on 7-8 char car plates (30A5204, 30A12345),
    # letter on explicit 2-letter series (17AE01789), untouched in auto when len >= 9
    # because both moto letter+digit (37M107918) and 2-letter (17AE01789) are valid.
    if plate_format == "car_1_letter" or (plate_format == "auto" and len(chars) <= 8):
        if chars[3] in LETTER_TO_DIGIT:
            old = chars[3]
            chars[3] = LETTER_TO_DIGIT[old]
            notes.append(f"Vị trí 4 (số seri đầu): '{old}' -> '{chars[3]}'")
    elif plate_format == "moto_2_letter":
        if chars[3] in DIGIT_TO_LETTER:
            old = chars[3]
            chars[3] = DIGIT_TO_LETTER[old]
            notes.append(f"Vị trí 4 (seri chữ 2): '{old}' -> '{chars[3]}'")

    for idx in range(4, len(chars)):
        if chars[idx] in LETTER_TO_DIGIT:
            old = chars[idx]
            chars[idx] = LETTER_TO_DIGIT[old]
            notes.append(f"Vị trí {idx + 1} (số thứ tự): '{old}' -> '{chars[idx]}'")

    return "".join(chars), notes


class PlateOCRReader:
    """Read license plate text using fast-plate-ocr (CCT-S v2 ONNX)."""

    def __init__(
        self,
        recognizer: Any | None = None,
        model_name: str = DEFAULT_OCR_MODEL,
        device: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.recognizer = (
            recognizer
            if recognizer is not None
            else LicensePlateRecognizer(model_name, device=device)
        )

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        """Ensure image matches the ONNX model's expected RGB 3-channel uint8 format."""
        if image.ndim == 2:
            return np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB))
        if image.ndim == 3 and image.shape[2] == 3:
            return np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        raise ValueError("Image must be grayscale or 3-channel BGR")

    def read(
        self,
        image: np.ndarray,
        config: OCRConfig | None = None,
    ) -> str | None:
        """Return final normalized license plate text or None."""
        return self.read_detailed(image, config=config).final_text

    def read_detailed(
        self,
        image: np.ndarray,
        config: OCRConfig | None = None,
    ) -> OCRDetail:
        """Run single-pass plate OCR and return text, per-char confidences, and post-processing notes."""
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a NumPy array")
        if image.size == 0:
            raise ValueError("Image must not be empty")
        if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
            raise ValueError("Image must be grayscale or 3-channel BGR")

        cfg = config or OCRConfig()
        rgb_image = self._prepare_image(image)
        predictions = list(self.recognizer.run(rgb_image, return_confidence=True))

        if not predictions:
            return OCRDetail(
                raw_text=None,
                normalized_text=None,
                final_text=None,
                avg_confidence=0.0,
                char_confidences=[],
                postprocess_notes=["Không phát hiện ký tự trên biển số."],
            )

        pred = predictions[0]
        raw_plate = str(getattr(pred, "plate", "")).strip()
        raw_probs = getattr(pred, "char_probs", None)
        region = getattr(pred, "region", None)
        region_prob = getattr(pred, "region_prob", None)

        pad_char = getattr(getattr(self.recognizer, "config", None), "pad_char", "_")
        raw_clean = raw_plate.replace(pad_char, "").strip()

        if not raw_clean:
            return OCRDetail(
                raw_text=None,
                normalized_text=None,
                final_text=None,
                avg_confidence=0.0,
                char_confidences=[],
                postprocess_notes=["Kết quả OCR rỗng."],
            )

        char_confidences: list[tuple[str, float]] = []
        if raw_probs is not None:
            probs_list = [float(p) for p in np.asarray(raw_probs).ravel()]
            for ch, prob in zip(raw_clean, probs_list):
                char_confidences.append((ch, prob))
        else:
            char_confidences = [(ch, 1.0) for ch in raw_clean]

        avg_conf = (
            float(np.mean([p for _, p in char_confidences]))
            if char_confidences
            else 0.0
        )

        notes: list[str] = []
        if region is not None and region_prob is not None:
            notes.append(f"Vùng dự đoán (CCT-S v2): {region} ({float(region_prob):.1%}).")

        if avg_conf < cfg.min_confidence:
            notes.append(
                f"Độ tin cậy TB {avg_conf:.2%} < ngưỡng {cfg.min_confidence:.2%}."
            )
            return OCRDetail(
                raw_text=raw_clean,
                normalized_text=None,
                final_text=None,
                avg_confidence=avg_conf,
                char_confidences=char_confidences,
                postprocess_notes=notes,
            )

        kept_chars = [ch for ch, prob in char_confidences if prob >= cfg.min_confidence]
        filtered_text = "".join(kept_chars) if kept_chars else raw_clean
        if len(filtered_text) < len(raw_clean):
            notes.append(
                f"Loại ký tự có độ tin cậy < {cfg.min_confidence:.0%}: '{raw_clean}' -> '{filtered_text}'."
            )

        normalized = re.sub(r"[^A-Z0-9]", "", filtered_text.upper())
        if not normalized:
            return OCRDetail(
                raw_text=raw_clean,
                normalized_text=None,
                final_text=None,
                avg_confidence=avg_conf,
                char_confidences=char_confidences,
                postprocess_notes=notes + ["Chuỗi rỗng sau chuẩn hóa."],
            )

        final_text = normalized
        if cfg.fix_vn_confusions:
            corrected, fix_notes = apply_vn_plate_confusion_fix(
                normalized, plate_format=cfg.plate_format
            )
            if corrected:
                final_text = corrected
                if fix_notes:
                    notes.extend(fix_notes)
                else:
                    notes.append("Kiểm tra quy tắc ký tự dễ nhầm VN: không có thay đổi.")

        return OCRDetail(
            raw_text=raw_clean,
            normalized_text=normalized,
            final_text=final_text,
            avg_confidence=avg_conf,
            char_confidences=char_confidences,
            postprocess_notes=notes,
        )
