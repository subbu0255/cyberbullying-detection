"""Video pipeline.

Video -> (a) key frames every N seconds -> OCR (+ optional ViT)
      -> (b) audio track -> Whisper transcript
      -> combined text -> text classifier.
"""

from typing import Any, Dict, List

import cv2
from PIL import Image

from backend.config import settings
from backend.services.audio_model import speech_transcriber
from backend.services.image_model import vision_model
from backend.services.media import extract_wav, suffix_for, temp_file
from backend.services.ocr import extract_text_from_pil


def _clean(text: str) -> str:
    return " ".join(line.strip() for line in text.splitlines() if line.strip())


def sample_frames(path: str) -> Dict[str, Any]:
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise ValueError("Could not open the video file.")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / fps if fps else 0.0

    interval = max(settings.video_frame_interval_sec, 0.1)
    timestamps: List[float] = []
    t = 0.0
    while t < max(duration, 0.01) and len(timestamps) < settings.video_max_frames:
        timestamps.append(t)
        t += interval
    # Spread frames across long videos instead of only covering the start.
    if duration > interval * settings.video_max_frames:
        step = duration / settings.video_max_frames
        timestamps = [i * step for i in range(settings.video_max_frames)]

    frames = []
    for ts in timestamps:
        capture.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
        ok, frame = capture.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append((ts, Image.fromarray(rgb)))

    capture.release()
    return {"fps": fps, "duration": duration, "frames": frames}


def analyze_video(data: bytes, filename: str = None) -> Dict[str, Any]:
    with temp_file(data, suffix_for(filename, ".mp4")) as path:
        sampled = sample_frames(str(path))
        wav = extract_wav(path)

    frame_results = []
    seen = set()
    ocr_chunks = []
    for ts, image in sampled["frames"]:
        text = _clean(extract_text_from_pil(image))
        entry: Dict[str, Any] = {"timestamp": round(ts, 2), "ocr_text": text}

        vision = vision_model.predict_pil(image)
        if vision:
            entry["vision_top_label"] = vision["top_label"]
            entry["vision_top_score"] = vision["top_score"]

        frame_results.append(entry)
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            ocr_chunks.append(text)

    transcript = speech_transcriber.transcribe_wav(wav)

    return {
        "duration_sec": round(sampled["duration"], 2),
        "fps": round(sampled["fps"], 2),
        "frames": frame_results,
        "ocr_text": "\n".join(ocr_chunks),
        "transcript": transcript,
    }
