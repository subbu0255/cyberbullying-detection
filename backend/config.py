from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    app_name: str = "Cyberbullying Detection API"
    text_model_name: str = "cardiffnlp/twitter-roberta-base-offensive"
    text_threshold: float = 0.50
    image_model_name: str = "google/vit-base-patch16-224"
    enable_vision_model: bool = False
    max_image_mb: int = 10
    tesseract_cmd: str = ""

    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
