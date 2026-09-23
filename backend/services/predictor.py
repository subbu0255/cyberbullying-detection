from typing import Any, Dict

from backend.services.fusion import fuse_text_and_vision
from backend.services.image_model import vision_model
from backend.services.ocr import extract_text
from backend.services.text_model import text_model


def predict_text(text: str) -> Dict[str, Any]:
    """
    Predict cyberbullying from text only.
    """
    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    return text_model.predict(text.strip())


def predict_image(image_bytes: bytes) -> Dict[str, Any]:
    """
    Predict cyberbullying from an image.

    Steps:
    1. Extract text using OCR.
    2. Clean OCR text.
    3. Classify the extracted text.
    4. Add vision evidence if available.
    """

    ocr_text = extract_text(image_bytes)

    # Clean OCR text
    cleaned_text = "\n".join(
        line.strip()
        for line in ocr_text.splitlines()
        if line.strip()
    )

    if cleaned_text:
        text_result = text_model.predict(cleaned_text)
    else:
        text_result = {
            "is_cyberbullying": False,
            "label": "no_text_detected",
            "confidence": 0.0,
            "harmful_score": 0.0,
            "model": text_model.model_name,
            "scores": {},
        }

    result = fuse_text_and_vision(
        text_result,
        vision_model.predict(image_bytes),
    )

    result["ocr_text"] = ocr_text
    result["evidence"]["cleaned_ocr_text"] = cleaned_text

    return result


def predict_multimodal(
    text: str,
    image_bytes: bytes,
) -> Dict[str, Any]:
    """
    Predict cyberbullying using both:
    1. User-provided text
    2. Text extracted from the image using OCR
    3. Vision model evidence
    """

    # Extract text from image
    ocr_text = extract_text(image_bytes)

    # Combine typed text and OCR text
    combined_text = "\n".join(
        p.strip()
        for p in [text, ocr_text]
        if p and p.strip()
    )

    if not combined_text:
        raise ValueError(
            "Provide text or an image containing text."
        )

    # Run combined text through the text model
    text_result = text_model.predict(combined_text)

    # Combine text evidence with vision evidence
    result = fuse_text_and_vision(
        text_result,
        vision_model.predict(image_bytes),
    )

    # Add evidence for transparency/debugging
    result["ocr_text"] = ocr_text
    result["evidence"]["typed_text"] = text or ""
    result["evidence"]["combined_text"] = combined_text

    return result