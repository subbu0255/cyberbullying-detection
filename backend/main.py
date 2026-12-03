from typing import Callable

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from backend.config import settings
from backend.schemas import PredictionResponse, TextRequest
from backend.services.audio_model import speech_transcriber
from backend.services.predictor import (
    predict_audio,
    predict_image,
    predict_multimodal,
    predict_text,
    predict_video,
)

app = FastAPI(
    title=settings.app_name,
    version="2.0.0",
)

AUDIO_EXTENSIONS = {"mp3", "wav", "m4a", "ogg", "flac", "webm", "aac", "opus", "mp4", "mpeg", "mpga"}
VIDEO_EXTENSIONS = {"mp4", "mov", "avi", "mkv", "webm", "mpeg", "mpg", "m4v", "3gp"}

LLM_QUERY = Query(True, description="Run the Groq LLM analysis when GROQ_API_KEY is set.")


def _extension(file: UploadFile) -> str:
    name = file.filename or ""
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


def _check_type(file: UploadFile, prefix: str, extensions: set, kind: str) -> None:
    content_type = file.content_type or ""
    if content_type.startswith(prefix) or _extension(file) in extensions:
        return
    raise HTTPException(status_code=400, detail=f"Upload {kind} file.")


async def _read_limited(file: UploadFile, max_mb: int, kind: str) -> bytes:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail=f"The {kind} file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"{kind.capitalize()} exceeds {max_mb} MB limit.")
    return data


def _run(fn: Callable, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/health")
def health():
    return {
        "status": "ok",
        "text_model": settings.text_model_name,
        "vision_model_enabled": settings.enable_vision_model,
        "asr_model": speech_transcriber.model_name,
        "llm_analysis_enabled": settings.enable_llm_analysis and settings.groq_enabled,
        "llm_model": settings.groq_llm_model if settings.groq_enabled else None,
        "modalities": ["text", "image", "multimodal", "audio", "video"],
    }


@app.post("/predict/text", response_model=PredictionResponse)
def text_prediction(request: TextRequest, llm: bool = LLM_QUERY):
    return _run(predict_text, request.text, use_llm=llm)


@app.post("/predict/image", response_model=PredictionResponse)
async def image_prediction(file: UploadFile = File(...), llm: bool = LLM_QUERY):
    _check_type(file, "image/", {"png", "jpg", "jpeg", "webp", "bmp", "gif"}, "an image")
    data = await _read_limited(file, settings.max_image_mb, "image")
    return _run(predict_image, data, use_llm=llm)


@app.post("/predict/multimodal", response_model=PredictionResponse)
async def multimodal_prediction(
    text: str = "",
    file: UploadFile = File(...),
    llm: bool = LLM_QUERY,
):
    _check_type(file, "image/", {"png", "jpg", "jpeg", "webp", "bmp", "gif"}, "an image")
    data = await _read_limited(file, settings.max_image_mb, "image")
    return _run(predict_multimodal, text, data, use_llm=llm)


@app.post("/predict/audio", response_model=PredictionResponse)
async def audio_prediction(file: UploadFile = File(...), llm: bool = LLM_QUERY):
    _check_type(file, "audio/", AUDIO_EXTENSIONS, "an audio")
    data = await _read_limited(file, settings.max_audio_mb, "audio")
    return _run(predict_audio, data, file.filename, use_llm=llm)


@app.post("/predict/video", response_model=PredictionResponse)
async def video_prediction(file: UploadFile = File(...), llm: bool = LLM_QUERY):
    _check_type(file, "video/", VIDEO_EXTENSIONS, "a video")
    data = await _read_limited(file, settings.max_video_mb, "video")
    return _run(predict_video, data, file.filename, use_llm=llm)
