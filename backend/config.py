from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    app_name: str = "Cyberbullying Detection API"

    # Text model
    text_model_name: str = "cardiffnlp/twitter-roberta-base-offensive"
    text_threshold: float = 0.50

    # Image model (optional, generic ViT)
    image_model_name: str = "google/vit-base-patch16-224"
    enable_vision_model: bool = False
    max_image_mb: int = 10
    tesseract_cmd: str = ""

    # Audio model (speech-to-text)
    # auto  -> Groq Whisper if GROQ_API_KEY is set, otherwise local Whisper
    # groq  -> always use Groq Whisper
    # local -> always use a local Hugging Face Whisper model
    asr_backend: str = "auto"
    local_asr_model_name: str = "openai/whisper-base"
    max_audio_mb: int = 25

    # Video model (frame OCR + audio transcript)
    max_video_mb: int = 100
    video_frame_interval_sec: float = 2.0
    video_max_frames: int = 15

    # Groq LLM analysis
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_llm_model: str = "llama-3.3-70b-versatile"
    groq_whisper_model: str = "whisper-large-v3-turbo"
    enable_llm_analysis: bool = True
    groq_timeout_sec: int = 60

    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        extra="ignore",
    )

    @property
    def groq_enabled(self) -> bool:
        return bool(self.groq_api_key.strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
