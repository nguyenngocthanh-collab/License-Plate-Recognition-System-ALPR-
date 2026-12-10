
import re
from typing import Any

import numpy as np
import torch
import easyocr


class EasyOCRReader:
    """Read and normalize license plate characters."""

    ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    def __init__(self, reader: Any | None = None) -> None:
        self.reader = reader or easyocr.Reader(
            ["en"],
            gpu=torch.cuda.is_available()
        )

    def read(self, image: np.ndarray) -> str | None:
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a NumPy array")

        if image.size == 0:
            raise ValueError("Image must not be empty")

        if image.ndim not in (2, 3):
            raise ValueError("Image must be grayscale or color")

        results = self.reader.readtext(
            image,
            allowlist=self.ALLOWLIST,
            detail=1,
            paragraph=False,
            decoder="greedy"
        )

        if not results:
            return None

        # Sắp xếp ký tự theo từng hàng, từ trái sang phải.
        items = []
        for box, text, confidence in results:
            if confidence < 0.20:
                continue

            points = np.asarray(box)
            center_x = float(points[:, 0].mean())
            center_y = float(points[:, 1].mean())
            height = float(
                points[:, 1].max() - points[:, 1].min()
            )

            items.append({
                "text": text,
                "x": center_x,
                "y": center_y,
                "height": height
            })

        if not items:
            return None

        # Gom các ký tự cùng hàng.
        items.sort(key=lambda item: item["y"])

        average_height = max(
            1.0,
            np.median([item["height"] for item in items])
        )

        rows = []

        for item in items:
            matched_row = None

            for row in rows:
                if abs(item["y"] - row["center_y"]) < average_height * 0.6:
                    matched_row = row
                    break

            if matched_row is None:
                rows.append({
                    "center_y": item["y"],
                    "items": [item]
                })
            else:
                matched_row["items"].append(item)
                matched_row["center_y"] = np.mean(
                    [x["y"] for x in matched_row["items"]]
                )

        # Đọc từng hàng từ trên xuống dưới.
        rows.sort(key=lambda row: row["center_y"])

        text_parts = []

        for row in rows:
            row["items"].sort(key=lambda item: item["x"])
            text_parts.append(
                "".join(item["text"] for item in row["items"])
            )

        normalized = re.sub(
            r"[^A-Z0-9]",
            "",
            "".join(text_parts).upper()
        )

        return normalized or None
