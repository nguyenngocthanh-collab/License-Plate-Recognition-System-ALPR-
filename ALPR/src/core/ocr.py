import inspect
import re
from pathlib import Path
from typing import Any

import easyocr
import numpy as np
import torch

from src.models.schemas import OCRBoxResult, OCRConfig, OCRDetail


DEFAULT_EASYOCR_DIR = Path(__file__).resolve().parents[2] / "models" / "easyocr"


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
      - 'auto': infers 1-letter car plate (len == 8) vs 2-char moto/special (len >= 9)
      - 'car_1_letter': NN + Letter + Digits (e.g. 30A12345)
      - 'moto_2_letter': NN + Letter + Letter + Digits (e.g. 17AE01789)
    """
    clean = re.sub(r"[^A-Z0-9]", "", text.upper())
    if len(clean) < 5:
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

    # Position 3 (4th char): digit on 8-char car plates (30A-12345),
    # letter on 2-letter series (17-AE), or digit on moto letter+digit (29-B1).
    if len(chars) > 3:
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


class EasyOCRReader:
    """Read and normalize license plate characters using EasyOCR."""

    ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    def __init__(self, reader: Any | None = None) -> None:
        if reader is not None:
            self.reader = reader
        else:
            DEFAULT_EASYOCR_DIR.mkdir(parents=True, exist_ok=True)
            self.reader = easyocr.Reader(
                ["en"],
                gpu=torch.cuda.is_available(),
                model_storage_directory=str(DEFAULT_EASYOCR_DIR),
                user_network_directory=str(DEFAULT_EASYOCR_DIR),
            )

    def _call_readtext(self, image: np.ndarray, cfg: OCRConfig) -> list[Any]:
        kwargs: dict[str, Any] = {
            "detail": 1,
            "paragraph": False,
            "decoder": cfg.decoder,
            "low_text": cfg.low_text,
            "text_threshold": cfg.text_threshold,
            "min_size": 10,
            "width_ths": 0.7,
        }
        if cfg.use_allowlist:
            kwargs["allowlist"] = self.ALLOWLIST

        try:
            sig = inspect.signature(self.reader.readtext)
            params = sig.parameters
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in params.values()
            )
            if accepts_var_kw:
                return list(self.reader.readtext(image, **kwargs))

            supported_kwargs = {
                k: v for k, v in kwargs.items() if k in params
            }
            return list(self.reader.readtext(image, **supported_kwargs))
        except (TypeError, ValueError):
            return list(self.reader.readtext(image))

    def read(
        self,
        image: np.ndarray,
        config: OCRConfig | None = None,
    ) -> str | None:
        """Return final normalized license plate text or None."""
        detail = self.read_detailed(image, config=config)
        return detail.final_text

    def read_detailed(
        self,
        image: np.ndarray,
        config: OCRConfig | None = None,
    ) -> OCRDetail:
        """Run OCR and return per-region boxes, confidences, and post-processing trace."""
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a NumPy array")

        if image.size == 0:
            raise ValueError("Image must not be empty")

        if image.ndim not in (2, 3):
            raise ValueError("Image must be grayscale or color")

        cfg = config or OCRConfig()
        results = self._call_readtext(image, cfg)

        if not results:
            return OCRDetail(
                raw_text=None,
                normalized_text=None,
                final_text=None,
                avg_confidence=0.0,
                boxes=[],
                postprocess_notes=["EasyOCR không phát hiện vùng văn bản nào."],
            )

        items = []
        notes: list[str] = []

        for box, text, confidence in results:
            conf_val = float(confidence)
            if conf_val < cfg.min_confidence:
                notes.append(
                    f"Loại '{text}' do độ tin cậy {conf_val:.2f} < ngưỡng {cfg.min_confidence:.2f}."
                )
                continue

            points = np.asarray(box, dtype=float)
            center_x = float(points[:, 0].mean())
            center_y = float(points[:, 1].mean())
            height = float(points[:, 1].max() - points[:, 1].min())
            pts_tuple = tuple((int(round(p[0])), int(round(p[1]))) for p in points)

            items.append({
                "text": str(text),
                "confidence": conf_val,
                "x": center_x,
                "y": center_y,
                "height": height,
                "points": pts_tuple,
            })

        if not items:
            return OCRDetail(
                raw_text=None,
                normalized_text=None,
                final_text=None,
                avg_confidence=0.0,
                boxes=[],
                postprocess_notes=notes or ["Không có ký tự nào đạt ngưỡng tin cậy."],
            )

        # Cluster text regions into rows from top to bottom.
        items.sort(key=lambda item: item["y"])
        average_height = max(1.0, float(np.median([item["height"] for item in items])))

        rows: list[dict[str, Any]] = []
        for item in items:
            matched_row = None
            for row in rows:
                if abs(item["y"] - row["center_y"]) < average_height * 0.6:
                    matched_row = row
                    break

            if matched_row is None:
                rows.append({"center_y": item["y"], "items": [item]})
            else:
                matched_row["items"].append(item)
                matched_row["center_y"] = float(
                    np.mean([x["y"] for x in matched_row["items"]])
                )

        rows.sort(key=lambda row: row["center_y"])

        ordered_items = []
        row_texts: list[str] = []
        for row in rows:
            row["items"].sort(key=lambda item: item["x"])
            ordered_items.extend(row["items"])
            row_texts.append("".join(item["text"] for item in row["items"]))

        raw_joined = " ".join(row_texts).strip()
        avg_conf = float(np.mean([item["confidence"] for item in ordered_items]))

        ocr_boxes = [
            OCRBoxResult(
                bbox_points=item["points"],
                raw_text=item["text"],
                confidence=item["confidence"],
                center_x=item["x"],
                center_y=item["y"],
            )
            for item in ordered_items
        ]

        if cfg.normalize_output:
            normalized = re.sub(r"[^A-Z0-9]", "", "".join(row_texts).upper())
            notes.append("Chuẩn hóa: viết hoa toàn bộ và loại bỏ ký tự không phải chữ/số.")
        else:
            normalized = re.sub(r"[^A-Z0-9.\- ]", "", raw_joined.upper()).strip()
            notes.append("Giữ định dạng: viết hoa và giữ lại dấu '-', '.', khoảng trắng.")

        if not normalized:
            return OCRDetail(
                raw_text=raw_joined or None,
                normalized_text=None,
                final_text=None,
                avg_confidence=avg_conf,
                boxes=ocr_boxes,
                postprocess_notes=notes + ["Chuỗi rỗng sau chuẩn hóa."],
            )

        final_text = normalized
        if cfg.fix_vn_confusions:
            corrected, fix_notes = apply_vn_plate_confusion_fix(
                normalized, plate_format=cfg.plate_format
            )
            if corrected:
                if cfg.normalize_output:
                    final_text = corrected
                elif corrected != re.sub(r"[^A-Z0-9]", "", normalized):
                    final_text = corrected
                if fix_notes:
                    notes.extend(fix_notes)
                else:
                    notes.append("Kiểm tra quy tắc ký tự dễ nhầm VN: không có thay đổi.")

        return OCRDetail(
            raw_text=raw_joined or None,
            normalized_text=normalized,
            final_text=final_text or None,
            avg_confidence=avg_conf,
            boxes=ocr_boxes,
            postprocess_notes=notes,
        )
