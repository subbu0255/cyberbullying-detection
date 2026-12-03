from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1)


class PredictionResponse(BaseModel):
    modality: str = "text"
    is_cyberbullying: bool
    label: str
    confidence: float
    harmful_score: float
    model: str
    scores: Dict[str, float] = {}

    # Image / video OCR
    ocr_text: Optional[str] = None
    vision_available: bool = False
    vision_signal: Optional[float] = None

    # Audio / video speech
    transcript: Optional[str] = None
    transcription_backend: Optional[str] = None
    language: Optional[str] = None
    duration_sec: Optional[float] = None

    # Video frames
    frames: List[Dict[str, Any]] = []

    # The text the classifier actually scored
    analyzed_text: Optional[str] = None

    # Groq LLM analysis
    llm_analysis: Optional[Dict[str, Any]] = None

    evidence: Dict[str, Any] = {}
