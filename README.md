# Cyberbullying Detection — Updated Prototype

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
