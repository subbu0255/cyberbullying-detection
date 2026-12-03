# Cyberbullying Detection — Updated Prototype

## What's new (v2)

Five input types, each turned into text and scored by the same RoBERTa model:

| Mode | Pipeline | Endpoint |
|---|---|---|
| Text | text → RoBERTa | `POST /predict/text` |
| Image | image → Tesseract OCR → RoBERTa | `POST /predict/image` |
| Text + Image | typed text + OCR → RoBERTa | `POST /predict/multimodal` |
| **Audio** | audio → ffmpeg → Whisper transcript → RoBERTa | `POST /predict/audio` |
| **Video** | frames every 2 s → OCR, soundtrack → Whisper → RoBERTa (max of speech / on-screen / combined) | `POST /predict/video` |

**Groq AI analysis.** When `GROQ_API_KEY` is set, every result also gets an
`llm_analysis` block from a Groq-hosted LLM (`llama-3.3-70b-versatile`):
harm score (0-100), severity, bullying type (insult, threat, harassment,
hate speech, exclusion, ...), category breakdown, target, tone, flagged
phrases, explanation and recommended actions. Add `?llm=false` to skip it.

Whisper runs on Groq (`whisper-large-v3-turbo`) when a key is set, otherwise
locally with `openai/whisper-base` (`ASR_BACKEND=auto|groq|local`).

The Streamlit UI has been redesigned: harm-score gauge, severity/type
badges, category bars, highlighted flagged phrases, transcripts, a video
frame timeline, microphone recording and a history of recent analyses.

### Set your Groq key

```bash
cp .env.example .env
# edit .env and set GROQ_API_KEY=gsk_...
```

`.env` is git-ignored. Never commit the key.

### Extra system dependencies

- **ffmpeg** for audio/video (`brew install ffmpeg`, `sudo apt install ffmpeg`).
  If it is missing, the bundled `imageio-ffmpeg` binary is used.
- **Tesseract** for OCR (as before).

### Tests

```bash
pytest
```

Models and the Groq API are faked in tests, so they run offline.

This ZIP contains the updated working prototype.

## Main fix

The previous `models/text_model` was a `roberta-base` classifier fine-tuned
on only a tiny synthetic dataset. Its predictions clustered around 50%.

The updated runtime uses:

`cardiffnlp/twitter-roberta-base-offensive`

This provides a much stronger starting point for an offensive-language
prototype.

Important: offensive language is not identical to cyberbullying. A real
research model must be trained and evaluated on a labeled cyberbullying
dataset.

## Run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Install Tesseract, then:

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

In another terminal:

```bash
streamlit run frontend/app.py
```

## Files changed

- `.env.example`
- `backend/config.py`
- `backend/services/text_model.py`
- `backend/services/ocr.py`
- `backend/services/image_model.py`
- `backend/services/fusion.py`
- `backend/services/predictor.py`
- `backend/main.py`
- `backend/schemas.py`
- `frontend/app.py`
- `training/train_text.py`
- `requirements.txt`
- `USER_MANUAL.md`

## Do not retrain on the synthetic demo dataset

The included synthetic dataset is only for testing the upload/OCR pipeline.

For the research model, use a real cyberbullying dataset and a proper
train/validation/test methodology.
