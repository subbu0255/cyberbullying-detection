"""Speech-to-text for the audio and video pipelines.

Audio -> 16 kHz WAV (ffmpeg) -> Whisper transcript -> text classifier.

Whisper runs either on Groq (fast, needs GROQ_API_KEY) or locally through
Hugging Face transformers (``openai/whisper-base`` by default).
"""

from typing import Any, Dict, Optional

import requests

from backend.config import settings
from backend.services.media import (
    SAMPLE_RATE,
    extract_wav,
    suffix_for,
    temp_file,
    wav_duration,
    wav_to_array,
)


class SpeechTranscriber:
    def __init__(self) -> None:
        self._pipeline = None

    @property
    def backend(self) -> str:
        choice = settings.asr_backend.lower().strip()
        if choice == "auto":
            return "groq" if settings.groq_enabled else "local"
        return choice

    @property
    def model_name(self) -> str:
        if self.backend == "groq":
            return f"groq/{settings.groq_whisper_model}"
        return settings.local_asr_model_name

    # ---------------------------------------------------------------- public
    def transcribe_file(
        self,
        data: bytes,
        filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Transcribe raw audio or video bytes."""
        with temp_file(data, suffix_for(filename, ".bin")) as path:
            wav = extract_wav(path)
        return self.transcribe_wav(wav)

    def transcribe_wav(self, wav: Optional[bytes]) -> Dict[str, Any]:
        if not wav:
            return {
                "text": "",
                "language": None,
                "duration_sec": 0.0,
                "backend": self.model_name,
                "has_audio": False,
            }

        duration = wav_duration(wav)
        if self.backend == "groq":
            text, language = self._transcribe_groq(wav)
        else:
            text, language = self._transcribe_local(wav)

        return {
            "text": text.strip(),
            "language": language,
            "duration_sec": round(duration, 2),
            "backend": self.model_name,
            "has_audio": True,
        }

    # -------------------------------------------------------------- backends
    def _transcribe_groq(self, wav: bytes):
        if not settings.groq_enabled:
            raise RuntimeError("ASR_BACKEND=groq but GROQ_API_KEY is not set.")

        response = requests.post(
            f"{settings.groq_base_url}/audio/transcriptions",
            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
            files={"file": ("audio.wav", wav, "audio/wav")},
            data={
                "model": settings.groq_whisper_model,
                "response_format": "verbose_json",
                "temperature": "0",
            },
            timeout=settings.groq_timeout_sec,
        )
        if response.status_code >= 400:
            raise RuntimeError(
                f"Groq transcription failed ({response.status_code}): "
                f"{response.text[:300]}"
            )
        payload = response.json()
        return payload.get("text", ""), payload.get("language")

    def _transcribe_local(self, wav: bytes):
        if self._pipeline is None:
            from transformers import pipeline

            self._pipeline = pipeline(
                "automatic-speech-recognition",
                model=settings.local_asr_model_name,
                chunk_length_s=30,
            )

        audio = wav_to_array(wav)
        output = self._pipeline(
            {"raw": audio, "sampling_rate": SAMPLE_RATE},
            return_timestamps=False,
        )
        return output.get("text", ""), None


speech_transcriber = SpeechTranscriber()
