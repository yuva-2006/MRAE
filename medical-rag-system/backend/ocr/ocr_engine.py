import easyocr
import fitz
from PIL import Image
import io
import numpy as np
import re

# Load once
reader = easyocr.Reader(["en"])


def fix_ocr_numbers(text: str) -> str:
    """Clean common OCR mistakes safely."""
    if not text:
        return ""

    replacements = {
        "000o": "9000",
        "OOOo": "9000",
        "O00o": "9000",
        "ooo": "000",
        "OOO": "000",
        "Taut^": "Count",
        "Taut": "Count",
    }

    for k, v in replacements.items():
        text = text.replace(k, v)

    # O between digits → 0
    text = re.sub(r"(?<=\d)[oO](?=\d)", "0", text)

    # fix: 9 000 → 9000 (safe only)
    text = re.sub(r"\b(\d)\s+(\d{3})\b", r"\1\2", text)

    text = re.sub(r"\s+", " ", text)
    return text.strip()


def ocr_image(path: str) -> str:
    try:
        result = reader.readtext(path, detail=0)
        text = " ".join(result)
        return fix_ocr_numbers(text)
    except Exception as e:
        print("OCR image error:", e)
        return ""


def ocr_pdf(path: str) -> str:
    print("OCR PDF called")
    text = ""

    try:
        doc = fitz.open(path)

        for page in doc:
            pix = page.get_pixmap(dpi=220)
            img = Image.open(io.BytesIO(pix.tobytes()))
            img_np = np.array(img)

            result = reader.readtext(img_np, detail=0)
            text += " ".join(result) + "\n"

        return fix_ocr_numbers(text)

    except Exception as e:
        print("OCR PDF error:", e)
        return ""