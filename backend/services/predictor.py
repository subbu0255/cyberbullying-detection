from typing import Any, Dict, Optional

from backend.services.audio_model import speech_transcriber
from backend.services.fusion import fuse_text_and_vision
from backend.services.image_model import vision_model
from backend.services.llm_analyzer import groq_analyzer
from backend.services.ocr import extract_text
from backend.services.text_model import text_model


def _clean(text: str) -> str:
    return "\n".join(line.strip() for line in (text or "").splitlines() if line.strip())


def _empty_result(label: str) -> Dict[str, Any]:
    return {
        "is_cyberbullying": False,
        "label": label,
        "confidence": 0.0,
        "harmful_score": 0.0,
        "model": text_model.model_name,
        "scores": {},
    }


def _classify(text: str, empty_label: str) -> Dict[str, Any]:
    return text_model.predict(text) if text.strip() else _empty_result(empty_label)


def _finish(
    result: Dict[str, Any],
    modality: str,
    analyzed_text: str,
    use_llm: bool,
) -> Dict[str, Any]:
    result["modality"] = modality
    result["analyzed_text"] = analyzed_text
    result.setdefault("evidence", {})
    if use_llm:
        result["llm_analysis"] = groq_analyzer.analyze(analyzed_text, modality, result)
    return result


def predict_text(text: str, use_llm: bool = True) -> Dict[str, Any]:
    """Predict cyberbullying from text only."""
    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    text = text.strip()
    result = text_model.predict(text)
    result["evidence"] = {"text_signal": result["harmful_score"], "fusion": "text-only"}
    return _finish(result, "text", text, use_llm)


def predict_image(image_bytes: bytes, use_llm: bool = True) -> Dict[str, Any]:
    """Image -> OCR -> text classifier (+ optional ViT evidence)."""
    ocr_text = extract_text(image_bytes)
    cleaned_text = _clean(ocr_text)

    result = fuse_text_and_vision(
        _classify(cleaned_text, "no_text_detected"),
        vision_model.predict(image_bytes),
    )
    result["ocr_text"] = ocr_text
    result["evidence"]["cleaned_ocr_text"] = cleaned_text
    return _finish(result, "image", cleaned_text, use_llm)


def predict_multimodal(
    text: str,
    image_bytes: bytes,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Typed text + image OCR text -> text classifier (+ ViT evidence)."""
    ocr_text = extract_text(image_bytes)
    combined_text = "\n".join(p.strip() for p in [text, ocr_text] if p and p.strip())

    if not combined_text:
        raise ValueError("Provide text or an image containing text.")

    result = fuse_text_and_vision(
        text_model.predict(combined_text),
        vision_model.predict(image_bytes),
    )
    result["ocr_text"] = ocr_text
    result["evidence"]["typed_text"] = text or ""
    result["evidence"]["combined_text"] = combined_text
    return _finish(result, "multimodal", combined_text, use_llm)


def predict_audio(
    audio_bytes: bytes,
    filename: Optional[str] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Audio -> Whisper transcript -> text classifier."""
    asr = speech_transcriber.transcribe_file(audio_bytes, filename)
    transcript = asr["text"]

    label = "no_speech_detected" if asr["has_audio"] else "no_audio_stream"
    result = _classify(transcript, label)
    result["transcript"] = transcript
    result["transcription_backend"] = asr["backend"]
    result["language"] = asr["language"]
    result["duration_sec"] = asr["duration_sec"]
    result["evidence"] = {
        "speech_signal": result["harmful_score"],
        "asr_model": asr["backend"],
        "fusion": "speech transcript -> text model",
    }
    return _finish(result, "audio", transcript, use_llm)


def predict_video(
    video_bytes: bytes,
    filename: Optional[str] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Video -> frame OCR + speech transcript -> text classifier.

    Both streams are scored separately, then on the combined text.
    The final decision uses the combined text; the per-stream scores are
    returned as evidence so the UI can show where the harm came from.
    """
    from backend.services.video_model import analyze_video

    video = analyze_video(video_bytes, filename)
    transcript = video["transcript"]["text"]
    ocr_text = video["ocr_text"]

    combined_parts = []
    if transcript:
        combined_parts.append(f"[speech] {transcript}")
    if ocr_text:
        combined_parts.append(f"[on-screen text] {ocr_text}")
    combined_text = "\n".join(combined_parts)

    speech_result = _classify(transcript, "no_speech_detected")
    ocr_result = _classify(ocr_text, "no_text_detected")
    combined_plain = "\n".join(p for p in [transcript, ocr_text] if p)
    result = _classify(combined_plain, "no_text_or_speech_detected")

    # Do not let a long benign transcript dilute one harmful stream.
    strongest = max(
        [speech_result, ocr_result, result],
        key=lambda r: r.get("harmful_score", 0.0),
    )
    if strongest.get("harmful_score", 0.0) > result.get("harmful_score", 0.0):
        result = dict(strongest)

    vision_scores = [f["vision_top_score"] for f in video["frames"] if "vision_top_score" in f]

    result["transcript"] = transcript
    result["transcription_backend"] = video["transcript"]["backend"]
    result["language"] = video["transcript"]["language"]
    result["duration_sec"] = video["duration_sec"]
    result["ocr_text"] = ocr_text
    result["frames"] = video["frames"]
    result["vision_available"] = bool(vision_scores)
    result["vision_signal"] = max(vision_scores) if vision_scores else None
    result["evidence"] = {
        "speech_signal": speech_result.get("harmful_score", 0.0),
        "ocr_signal": ocr_result.get("harmful_score", 0.0),
        "frames_sampled": len(video["frames"]),
        "has_audio": video["transcript"]["has_audio"],
        "fps": video["fps"],
        "fusion": "max(speech, on-screen text, combined) -> text model",
    }
    return _finish(result, "video", combined_text, use_llm)
