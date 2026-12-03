from io import BytesIO

from PIL import Image
import pytesseract

from backend.config import settings


def extract_text(image_bytes: bytes) -> str:
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd

    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    return pytesseract.image_to_string(image).strip()


def extract_text_from_pil(image: Image.Image) -> str:
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd

    return pytesseract.image_to_string(image.convert("RGB")).strip()
