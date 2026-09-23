# Cyberbullying Demo Dataset

This is a SMALL SYNTHETIC dataset created for testing the supplied FastAPI + Streamlit + OCR application.

Contents:
- 60 paired text/image samples
- 30 bully
- 30 non-bully
- `train.csv`
- `images/`

CSV columns:
- `id`
- `image`
- `text`
- `label` (1=bully, 0=nonbully)
- `label_name`
- `split`

Important:
This is NOT a research benchmark and should NOT be used to claim model accuracy or scientific validity. The images are programmatically generated social-media-style cards. Use a real paired multimodal dataset such as MultiBully for research training/evaluation.
