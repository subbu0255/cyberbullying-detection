from fastapi import FastAPI, File, HTTPException, UploadFile

from backend.config import settings
from backend.schemas import PredictionResponse, TextRequest
from backend.services.predictor import (
    predict_image,
    predict_multimodal,
    predict_text,
)

app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "text_model": settings.text_model_name,
        "vision_model_enabled": settings.enable_vision_model,
    }


@app.post("/predict/text", response_model=PredictionResponse)
def text_prediction(request: TextRequest):
    try:
        return predict_text(request.text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/predict/image", response_model=PredictionResponse)
async def image_prediction(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file.")

    data = await file.read()

    if len(data) > settings.max_image_mb * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds {settings.max_image_mb} MB limit.",
        )

    try:
        return predict_image(data)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/predict/multimodal", response_model=PredictionResponse)
async def multimodal_prediction(
    text: str,
    file: UploadFile = File(...),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file.")

    data = await file.read()

    if len(data) > settings.max_image_mb * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds {settings.max_image_mb} MB limit.",
        )

    try:
        return predict_multimodal(text, data)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
