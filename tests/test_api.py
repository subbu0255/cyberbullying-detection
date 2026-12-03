"""API tests.

Hugging Face models and the Groq API are replaced by small fakes so the
suite runs offline. ffmpeg / Tesseract are used for real when installed.
"""

import io
import json
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from backend.config import settings
from backend.main import app
from backend.services import audio_model, llm_analyzer, text_model

client = TestClient(app)

BAD_WORDS = ("stupid", "idiot", "loser", "hate")


def fake_predict(text):
    harmful = 0.92 if any(w in text.lower() for w in BAD_WORDS) else 0.05
    return {
        "is_cyberbullying": harmful >= 0.5,
        "label": "bully" if harmful >= 0.5 else "nonbully",
        "confidence": max(harmful, 1 - harmful),
        "harmful_score": harmful,
        "model": "fake-roberta",
        "scores": {"bully": harmful, "nonbully": 1 - harmful},
    }


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


LLM_JSON = {
    "harmful_score": 88,
    "is_cyberbullying": True,
    "severity": "high",
    "primary_category": "insult",
    "categories": [{"name": "insult", "score": 90}, {"name": "exclusion", "score": 40}],
    "target": "individual",
    "tone": "hostile",
    "sentiment": "negative",
    "emotional_impact": "Likely to hurt.",
    "flagged_phrases": [{"text": "stupid", "reason": "insult"}],
    "explanation": "Direct insult.",
    "recommended_actions": ["Remove the post", "Support the target"],
    "confidence": 91,
}


def fake_post(url, **kwargs):
    if url.endswith("/chat/completions"):
        return FakeResponse({"choices": [{"message": {"content": json.dumps(LLM_JSON)}}]})
    if url.endswith("/audio/transcriptions"):
        return FakeResponse({"text": "you are a stupid loser", "language": "english"})
    raise AssertionError(url)


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    monkeypatch.setattr(text_model.text_model, "predict", fake_predict)
    monkeypatch.setattr(llm_analyzer.requests, "post", fake_post)
    monkeypatch.setattr(audio_model.requests, "post", fake_post)
    monkeypatch.setattr(settings, "groq_api_key", "test-key")
    monkeypatch.setattr(settings, "asr_backend", "groq")


needs_ffmpeg = pytest.mark.skipif(
    not shutil.which("ffmpeg"), reason="ffmpeg not installed"
)
needs_tesseract = pytest.mark.skipif(
    not shutil.which("tesseract"), reason="tesseract not installed"
)


def text_image(text):
    image = Image.new("RGB", (900, 200), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=48)
    except TypeError:
        font = ImageFont.load_default()
    draw.text((30, 70), text, fill="black", font=font)
    return image


def png_bytes(text):
    buffer = io.BytesIO()
    text_image(text).save(buffer, format="PNG")
    return buffer.getvalue()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "audio" in body["modalities"] and "video" in body["modalities"]


def test_text_validation():
    r = client.post("/predict/text", json={"text": ""})
    assert r.status_code == 422


def test_text_with_llm_analysis():
    r = client.post("/predict/text", json={"text": "you are stupid"})
    assert r.status_code == 200
    body = r.json()
    assert body["modality"] == "text"
    assert body["is_cyberbullying"] is True
    llm = body["llm_analysis"]
    assert llm["available"] is True
    assert llm["severity"] == "high"
    assert llm["primary_category"] == "insult"
    assert llm["flagged_phrases"][0]["text"] == "stupid"


def test_llm_can_be_disabled():
    r = client.post("/predict/text?llm=false", json={"text": "hello"})
    assert r.status_code == 200
    assert r.json()["llm_analysis"] is None


def test_llm_error_is_reported_not_raised(monkeypatch):
    monkeypatch.setattr(
        llm_analyzer.requests, "post", lambda url, **kw: FakeResponse({"error": "bad"}, 401)
    )
    r = client.post("/predict/text", json={"text": "hello"})
    assert r.status_code == 200
    assert r.json()["llm_analysis"]["available"] is False


def test_audio_rejects_wrong_type():
    r = client.post("/predict/audio", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_video_rejects_wrong_type():
    r = client.post("/predict/video", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 400


@needs_tesseract
def test_image():
    r = client.post(
        "/predict/image",
        files={"file": ("x.png", png_bytes("You are stupid"), "image/png")},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert "stupid" in body["ocr_text"].lower()
    assert body["is_cyberbullying"] is True


@needs_ffmpeg
def test_audio(tmp_path):
    path = tmp_path / "tone.mp3"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", str(path)],
        check=True,
    )
    r = client.post("/predict/audio", files={"file": ("tone.mp3", path.read_bytes(), "audio/mpeg")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["modality"] == "audio"
    assert body["transcript"] == "you are a stupid loser"
    assert body["duration_sec"] == pytest.approx(2.0, abs=0.2)
    assert body["is_cyberbullying"] is True


@needs_ffmpeg
@needs_tesseract
def test_video(tmp_path):
    frame = tmp_path / "frame.png"
    text_image("You are such an idiot").save(frame)
    video = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-loop", "1", "-i", str(frame),
         "-f", "lavfi", "-i", "sine=frequency=300:duration=3",
         "-t", "3", "-pix_fmt", "yuv420p", "-vf", "scale=900:200", "-shortest", str(video)],
        check=True,
    )
    r = client.post("/predict/video", files={"file": ("clip.mp4", video.read_bytes(), "video/mp4")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["modality"] == "video"
    assert len(body["frames"]) >= 1
    assert "idiot" in body["ocr_text"].lower()
    assert body["transcript"] == "you are a stupid loser"
    assert body["evidence"]["has_audio"] is True
    assert body["llm_analysis"]["available"] is True


def test_qwen_request_hides_reasoning_and_parses_think_blocks(monkeypatch):
    sent = {}

    def qwen_post(url, **kwargs):
        sent.update(kwargs["json"])
        reply = "<think>reasoning...</think>\n```json\n" + json.dumps(LLM_JSON) + "\n```"
        return FakeResponse({"choices": [{"message": {"content": reply}}]})

    monkeypatch.setattr(settings, "groq_llm_model", "qwen/qwen3-32b")
    monkeypatch.setattr(llm_analyzer.requests, "post", qwen_post)
    r = client.post("/predict/text", json={"text": "you are stupid"})
    assert r.status_code == 200
    assert sent["model"] == "qwen/qwen3-32b"
    assert sent["reasoning_format"] == "hidden"
    llm = r.json()["llm_analysis"]
    assert llm["available"] is True and llm["model"] == "qwen/qwen3-32b"
    assert llm["harmful_score"] == 88
