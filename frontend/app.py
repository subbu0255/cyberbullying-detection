import requests
import streamlit as st

st.set_page_config(
    page_title="Cyberbullying Detection",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Cyberbullying Detection")
st.caption("FastAPI + Streamlit + RoBERTa + OCR")

api_url = st.sidebar.text_input(
    "FastAPI URL",
    "http://localhost:8000",
)

mode = st.sidebar.radio(
    "Mode",
    ["Text", "Image", "Multimodal"],
)


def show_result(result: dict):
    if result.get("is_cyberbullying", False):
        st.error("Potential cyberbullying / harmful text detected")
    else:
        st.success("No cyberbullying content flagged")

    c1, c2, c3 = st.columns(3)
    c1.metric("Label", result.get("label", "unknown"))
    c2.metric("Confidence", f"{result.get('confidence', 0) * 100:.1f}%")
    c3.metric("Harmful score", f"{result.get('harmful_score', 0) * 100:.1f}%")

    if result.get("ocr_text"):
        st.subheader("OCR extracted text")
        st.text_area("Detected text", result["ocr_text"], height=120)

    with st.expander("Technical evidence"):
        st.json(result)


if mode == "Text":
    text = st.text_area(
        "Enter text",
        placeholder="Enter a social-media message...",
        height=180,
    )

    if st.button("Analyze Text", type="primary"):
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            try:
                r = requests.post(
                    f"{api_url}/predict/text",
                    json={"text": text},
                    timeout=120,
                )
                r.raise_for_status()
                show_result(r.json())
            except Exception as exc:
                st.error(f"API error: {exc}")

elif mode == "Image":
    uploaded = st.file_uploader(
        "Upload an image",
        type=["png", "jpg", "jpeg", "webp"],
    )

    if uploaded:
        st.image(uploaded, caption="Uploaded image")

    if st.button("Analyze Image", type="primary"):
        if not uploaded:
            st.warning("Please upload an image.")
        else:
            try:
                r = requests.post(
                    f"{api_url}/predict/image",
                    files={"file": (
                        uploaded.name,
                        uploaded.getvalue(),
                        uploaded.type,
                    )},
                    timeout=120,
                )
                r.raise_for_status()
                show_result(r.json())
            except Exception as exc:
                st.error(f"API error: {exc}")

else:
    text = st.text_area(
        "Enter accompanying text",
        placeholder="Optional text from the post/message...",
        height=150,
    )

    uploaded = st.file_uploader(
        "Upload image",
        type=["png", "jpg", "jpeg", "webp"],
    )

    if uploaded:
        st.image(uploaded, caption="Uploaded image")

    if st.button("Analyze Multimodal Input", type="primary"):
        if not uploaded:
            st.warning("Please upload an image.")
        else:
            try:
                r = requests.post(
                    f"{api_url}/predict/multimodal",
                    params={"text": text},
                    files={"file": (
                        uploaded.name,
                        uploaded.getvalue(),
                        uploaded.type,
                    )},
                    timeout=120,
                )
                r.raise_for_status()
                show_result(r.json())
            except Exception as exc:
                st.error(f"API error: {exc}")
