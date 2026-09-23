from io import BytesIO

from PIL import Image
import pytesseract

from backend.config import settings


def extract_text(image_bytes: bytes) -> str:
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd

    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    return pytesseract.image_to_string(image).strip()
