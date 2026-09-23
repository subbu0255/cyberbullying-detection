from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1)


class PredictionResponse(BaseModel):
    is_cyberbullying: bool
    label: str
    confidence: float
    harmful_score: float
    model: str
    ocr_text: Optional[str] = None
    vision_available: bool = False
    vision_signal: Optional[float] = None
    evidence: Dict[str, Any] = {}
