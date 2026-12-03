# Updated User Manual

## 1. What this version fixes

The old project trained `roberta-base` on a tiny synthetic dataset. That model
gave approximately 45-50% harmful scores for almost every input.

This version instead loads:

`cardiffnlp/twitter-roberta-base-offensive`

at runtime.

This is an offensive-language classifier used as a prototype signal. It is
NOT the final cyberbullying model.

The generic ViT is disabled by default and is not treated as a bullying
probability.

## 2. Install

### macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install tesseract
cp .env.example .env
```

### Ubuntu

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
sudo apt update
sudo apt install -y tesseract-ocr
cp .env.example .env
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Install Tesseract separately. If required, set:

```env
TESSERACT_CMD=C:\Program Files\Tesseract-OCR	esseract.exe
```

## 3. Verify the dataset

```bash
python scripts/validate_dataset.py
```

The synthetic dataset is only for OCR/application testing. Do not use it as
the research benchmark.

## 4. Start FastAPI

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

The first start downloads the Hugging Face model.

Check:

`http://localhost:8000/health`

and:

`http://localhost:8000/docs`

## 5. Start Streamlit

Open a second terminal, activate the environment, then:

```bash
streamlit run frontend/app.py
```

Open:

`http://localhost:8501`

FastAPI URL should be:

`http://localhost:8000`

## 6. Direct model smoke test

```bash
python test_roberta.py
```

## 7. Test text

Try:

```text
hi
```

```text
Hello, how are you?
```

```text
I hope you have a great day.
```

```text
You are such an idiot.
```

```text
You are stupid and nobody likes you.
```

Do not expect perfect cyberbullying classification because the current model
detects offensive language, not the full cyberbullying construct.

## 8. Image

Upload an image containing text. The current image workflow is:

Image -> Tesseract OCR -> RoBERTa offensive-language signal.

A generic ViT is optional and disabled by default.

## 9. Multimodal

Enter typed text and upload an image. OCR text and typed text are combined
for the current prototype.

## 9a. Audio

Upload an audio file (mp3, wav, m4a, ogg, flac, webm) or record with the
microphone. Workflow:

Audio -> ffmpeg (16 kHz mono) -> Whisper transcript -> RoBERTa signal.

## 9b. Video

Upload a video (mp4, mov, avi, mkv, webm). Workflow:

Video -> one frame every `VIDEO_FRAME_INTERVAL_SEC` (max `VIDEO_MAX_FRAMES`)
-> OCR per frame; audio track -> Whisper transcript. Speech, on-screen text
and the combined text are each scored, and the highest score is reported so a
long harmless transcript cannot hide one harmful caption.

## 9c. Groq AI analysis

Set `GROQ_API_KEY` in `.env`. The result then shows an AI harm score,
severity, bullying type, category breakdown, target, tone, flagged phrases
(highlighted in the analysed text), an explanation and recommended actions.
The overall harm score in the UI is the average of the RoBERTa score and the
AI score. Turn it off with the sidebar toggle or `?llm=false`.

## 10. Important: do not run old training

Do NOT run:

```bash
python training/train_text.py
```

The old training approach is deliberately disabled because the demo dataset
is too small for meaningful supervised fine-tuning.

## 11. Research phase

For the PhD version, replace the prototype text model with a model fine-tuned
on a real labeled cyberbullying dataset.

Required evaluation:

- Accuracy
- Precision
- Recall
- F1
- ROC-AUC where appropriate
- Confusion matrix
- Held-out test set

For multimodal research, use paired image/text data and train a learned
fusion layer rather than averaging unrelated model probabilities.
