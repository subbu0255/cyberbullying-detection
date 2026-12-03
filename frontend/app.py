import html
import re
from datetime import datetime

import requests
import streamlit as st

st.set_page_config(
    page_title="SafeSpace · Cyberbullying Detection",
    page_icon="🛡️",
    layout="wide",
)

# --------------------------------------------------------------------- styles
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.6rem; max-width: 1250px; }
.hero { background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
  border-radius: 22px; padding: 28px 34px; color: #fff; margin-bottom: 22px;
  box-shadow: 0 18px 40px -18px rgba(79,70,229,.65); }
.hero h1 { margin: 0; font-size: 2.1rem; font-weight: 800; color: #fff; }
.hero p { margin: 6px 0 0; opacity: .92; font-size: 1.02rem; }
.hero .chips { margin-top: 14px; }
.hero .chip { display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.3);
  border-radius: 999px; padding: 4px 12px; margin: 0 6px 6px 0; font-size: .82rem; font-weight: 600; }
.card { background: var(--secondary-background-color, #f8fafc); border: 1px solid rgba(148,163,184,.25);
  border-radius: 18px; padding: 18px 20px; height: 100%; }
.card h4 { margin: 0 0 10px; font-size: .78rem; letter-spacing: .08em; text-transform: uppercase; opacity: .65; font-weight: 700; }
.verdict { border-radius: 18px; padding: 18px 22px; display: flex; align-items: center; gap: 16px; margin: 6px 0 18px; color: #fff; }
.verdict .icon { font-size: 2.2rem; }
.verdict .title { font-size: 1.3rem; font-weight: 800; }
.verdict .sub { opacity: .92; font-size: .95rem; }
.gauge-wrap { display: flex; flex-direction: column; align-items: center; justify-content: center; }
.gauge-label { margin-top: 6px; font-weight: 700; font-size: .85rem; opacity: .75; text-transform: uppercase; letter-spacing: .06em; }
.stat { font-size: 1.9rem; font-weight: 800; line-height: 1.1; }
.stat-sub { font-size: .85rem; opacity: .7; margin-top: 2px; }
.badge { display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 700; font-size: .8rem; color: #fff; text-transform: uppercase; letter-spacing: .04em; }
.pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .8rem; font-weight: 600;
  background: rgba(99,102,241,.12); color: #4f46e5; margin: 0 6px 6px 0; border: 1px solid rgba(99,102,241,.25); }
.bar-row { margin-bottom: 10px; }
.bar-head { display: flex; justify-content: space-between; font-size: .88rem; font-weight: 600; margin-bottom: 4px; }
.bar-track { background: rgba(148,163,184,.25); border-radius: 999px; height: 10px; overflow: hidden; }
.bar-fill { height: 10px; border-radius: 999px; }
.content-box { background: rgba(148,163,184,.10); border-radius: 12px; padding: 14px 16px; line-height: 1.65; white-space: pre-wrap; font-size: .95rem; }
mark.flag { background: rgba(239,68,68,.22); color: inherit; border-bottom: 2px solid #ef4444; padding: 0 3px; border-radius: 4px; }
.phrase { border-left: 4px solid #ef4444; background: rgba(239,68,68,.07); border-radius: 8px; padding: 8px 12px; margin-bottom: 8px; }
.phrase b { display: block; }
.phrase span { font-size: .85rem; opacity: .8; }
.action { padding: 8px 12px; border-radius: 10px; background: rgba(16,185,129,.09); border: 1px solid rgba(16,185,129,.25); margin-bottom: 8px; font-size: .92rem; }
.frame { border-left: 3px solid #7c3aed; padding: 4px 10px; margin-bottom: 6px; font-size: .88rem; }
.frame code { background: rgba(124,58,237,.12); color: #7c3aed; border-radius: 6px; padding: 1px 6px; margin-right: 6px; }
.muted { opacity: .65; font-size: .88rem; }
div[data-testid="stTabs"] button p { font-size: 1rem; font-weight: 600; }
.stButton > button[kind="primary"] { background: linear-gradient(135deg, #4f46e5, #7c3aed); border: 0; border-radius: 12px; font-weight: 700; padding: .55rem 1.4rem; }
</style>
""",
    unsafe_allow_html=True,
)

SEVERITY_COLORS = {
    "none": "#10b981",
    "low": "#84cc16",
    "medium": "#f59e0b",
    "high": "#f97316",
    "critical": "#dc2626",
}


def html_block(markup: str) -> None:
    # Strip indentation so Markdown does not treat HTML as a code block.
    st.markdown(re.sub(r"\n\s*", " ", markup).strip(), unsafe_allow_html=True)


def score_color(score: float) -> str:
    if score < 20:
        return "#10b981"
    if score < 40:
        return "#84cc16"
    if score < 60:
        return "#f59e0b"
    if score < 80:
        return "#f97316"
    return "#dc2626"


def severity_from_score(score: float) -> str:
    if score < 20:
        return "none"
    if score < 40:
        return "low"
    if score < 60:
        return "medium"
    if score < 80:
        return "high"
    return "critical"


def pretty(name: str) -> str:
    return (name or "").replace("_", " ").title()


def gauge(score: float, label: str, size: int = 170) -> str:
    score = max(0.0, min(100.0, score))
    radius = 70
    circumference = 2 * 3.14159 * radius
    offset = circumference * (1 - score / 100)
    color = score_color(score)
    return f"""
    <div class="gauge-wrap">
      <svg width="{size}" height="{size}" viewBox="0 0 180 180">
        <circle cx="90" cy="90" r="{radius}" fill="none" stroke="rgba(148,163,184,.25)" stroke-width="16"/>
        <circle cx="90" cy="90" r="{radius}" fill="none" stroke="{color}" stroke-width="16"
          stroke-linecap="round" stroke-dasharray="{circumference:.1f}" stroke-dashoffset="{offset:.1f}"
          transform="rotate(-90 90 90)"/>
        <text x="90" y="92" text-anchor="middle" font-size="36" font-weight="800" fill="{color}">{score:.0f}</text>
        <text x="90" y="118" text-anchor="middle" font-size="13" fill="#94a3b8">/ 100</text>
      </svg>
      <div class="gauge-label">{html.escape(label)}</div>
    </div>
    """


def bar(name: str, score: float, color: str = None) -> str:
    color = color or score_color(score)
    return f"""
    <div class="bar-row">
      <div class="bar-head"><span>{html.escape(name)}</span><span>{score:.0f}%</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:{max(2, min(100, score)):.0f}%;background:{color}"></div></div>
    </div>
    """


def highlight(text: str, phrases: list) -> str:
    escaped = html.escape(text)
    for phrase in sorted({p["text"] for p in phrases if p.get("text")}, key=len, reverse=True):
        safe = html.escape(phrase)
        escaped = re.sub(
            re.escape(safe),
            lambda m: f'<mark class="flag">{m.group(0)}</mark>',
            escaped,
            flags=re.IGNORECASE,
        )
    return escaped


# -------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    api_url = st.text_input("FastAPI URL", "http://localhost:8000").rstrip("/")
    use_llm = st.toggle("🤖 AI deep analysis (Groq)", value=True)

    health = None
    try:
        health = requests.get(f"{api_url}/health", timeout=5).json()
    except Exception:
        pass

    st.markdown("### 🔌 Backend status")
    if health:
        st.success("API online")
        st.markdown(
            f"""
- **Text:** `{health.get('text_model')}`
- **Speech:** `{health.get('asr_model', 'n/a')}`
- **Vision (ViT):** {'on' if health.get('vision_model_enabled') else 'off'}
- **AI analysis:** {'`' + str(health.get('llm_model')) + '`' if health.get('llm_analysis_enabled') else 'off — set `GROQ_API_KEY` in `.env`'}
"""
        )
    else:
        st.error("API offline — start it with `uvicorn backend.main:app`")

    history = st.session_state.get("history", [])
    if history:
        st.markdown("### 🕘 Recent analyses")
        for item in reversed(history[-8:]):
            color = score_color(item["score"])
            html_block(
                f"""<div style="display:flex;justify-content:space-between;font-size:.86rem;margin-bottom:4px">
                <span>{item['icon']} {html.escape(item['preview'])}</span>
                <b style="color:{color}">{item['score']:.0f}</b></div>"""
            )

# ----------------------------------------------------------------------- hero
html_block(
    """
<div class="hero">
  <h1>🛡️ SafeSpace — Cyberbullying Detection</h1>
  <p>Analyse text, images, audio and video for harassment, threats and hate speech —
  with an explainable AI breakdown of what was found and why.</p>
  <div class="chips">
    <span class="chip">💬 RoBERTa text</span><span class="chip">🖼️ OCR images</span>
    <span class="chip">🎙️ Whisper speech</span><span class="chip">🎬 Video frames + audio</span>
    <span class="chip">🤖 Groq LLM insights</span>
  </div>
</div>
"""
)


# -------------------------------------------------------------------- results
def show_result(result: dict) -> None:
    llm = result.get("llm_analysis") or {}
    llm_ok = bool(llm.get("available")) and "harmful_score" in llm

    model_score = float(result.get("harmful_score", 0.0)) * 100
    llm_score = float(llm["harmful_score"]) if llm_ok else None
    overall = (model_score + llm_score) / 2 if llm_ok else model_score

    severity = llm.get("severity") if llm_ok else severity_from_score(overall)
    is_bully = (llm.get("is_cyberbullying") if llm_ok else False) or result.get("is_cyberbullying", False)
    category = pretty(llm.get("primary_category", "")) if llm_ok else pretty(result.get("label", ""))
    sev_color = SEVERITY_COLORS.get(severity, "#64748b")

    # Verdict banner
    if is_bully:
        icon, title = "🚨", "Potential cyberbullying detected"
    elif overall >= 40:
        icon, title = "⚠️", "Possibly harmful content"
    else:
        icon, title = "✅", "No cyberbullying flagged"
    sub = f"Severity: <b>{pretty(severity)}</b> · Type: <b>{html.escape(category or 'n/a')}</b> · Modality: <b>{pretty(result.get('modality', ''))}</b>"
    html_block(
        f"""<div class="verdict" style="background:linear-gradient(135deg,{sev_color},{sev_color}cc)">
        <div class="icon">{icon}</div><div><div class="title">{title}</div><div class="sub">{sub}</div></div></div>"""
    )

    # Score row
    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1])
    with c1:
        html_block(f'<div class="card">{gauge(overall, "Overall harm score")}</div>')
    with c2:
        html_block(
            f"""<div class="card"><h4>Classifier score</h4>
            <div class="stat" style="color:{score_color(model_score)}">{model_score:.1f}%</div>
            <div class="stat-sub">RoBERTa · label <b>{html.escape(result.get('label', ''))}</b></div>
            <div style="height:12px"></div><h4>Model confidence</h4>
            <div class="stat">{float(result.get('confidence', 0)) * 100:.1f}%</div></div>"""
        )
    with c3:
        if llm_ok:
            html_block(
                f"""<div class="card"><h4>AI harm score</h4>
                <div class="stat" style="color:{score_color(llm_score)}">{llm_score:.0f}/100</div>
                <div class="stat-sub">{html.escape(llm.get('model', 'Groq'))}</div>
                <div style="height:12px"></div><h4>AI confidence</h4>
                <div class="stat">{llm.get('confidence', 0)}%</div></div>"""
            )
        else:
            reason = llm.get("error") or llm.get("skipped") or (
                "Disabled" if not use_llm else "Set GROQ_API_KEY in .env to enable."
            )
            html_block(f'<div class="card"><h4>AI harm score</h4><div class="stat">—</div><div class="stat-sub">{html.escape(reason)}</div></div>')
    with c4:
        pills = ""
        if llm_ok:
            for key, label in [("target", "🎯"), ("tone", "🎭"), ("sentiment", "💭")]:
                if llm.get(key):
                    pills += f'<span class="pill">{label} {html.escape(str(llm[key]))}</span>'
        html_block(
            f"""<div class="card"><h4>Severity</h4><span class="badge" style="background:{sev_color}">{pretty(severity)}</span>
            <div style="height:14px"></div><h4>Type</h4><div style="font-weight:700;font-size:1.05rem">{html.escape(category or 'n/a')}</div>
            <div style="height:10px"></div>{pills}</div>"""
        )

    st.write("")

    # Insights
    left, right = st.columns([1.3, 1])
    with left:
        analyzed = result.get("analyzed_text") or ""
        phrases = llm.get("flagged_phrases", []) if llm_ok else []
        st.markdown("#### 🔍 Analysed content")
        if analyzed:
            html_block(f'<div class="content-box">{highlight(analyzed, phrases)}</div>'.replace("\n", "<br>"))
        else:
            st.info("No text, on-screen text or speech was found in this input.")

        if llm_ok and llm.get("explanation"):
            st.markdown("#### 🧠 Why this verdict")
            st.write(llm["explanation"])
            if llm.get("emotional_impact"):
                st.caption(f"💔 Likely impact: {llm['emotional_impact']}")

        if phrases:
            st.markdown("#### 🚩 Flagged phrases")
            html_block("".join(
                f'<div class="phrase"><b>“{html.escape(p["text"])}”</b><span>{html.escape(p.get("reason", ""))}</span></div>'
                for p in phrases
            ))

    with right:
        st.markdown("#### 📊 Harm breakdown")
        bars = ""
        if llm_ok and llm.get("categories"):
            bars += "".join(bar(pretty(c["name"]), c["score"]) for c in llm["categories"])
        scores = result.get("scores") or {}
        if scores:
            bars += bar("Classifier: offensive", scores.get("bully", 0) * 100)
            bars += bar("Classifier: not offensive", scores.get("nonbully", 0) * 100, "#10b981")
        evidence = result.get("evidence") or {}
        if "speech_signal" in evidence and result.get("modality") == "video":
            bars += bar("Speech stream", evidence["speech_signal"] * 100)
            bars += bar("On-screen text stream", evidence.get("ocr_signal", 0) * 100)
        html_block(f'<div class="card">{bars or "<span class=muted>No scores available.</span>"}</div>')

        if llm_ok and llm.get("recommended_actions"):
            st.markdown("#### 🛠️ Recommended actions")
            html_block("".join(f'<div class="action">✔️ {html.escape(a)}</div>' for a in llm["recommended_actions"]))

    # Modality details
    if result.get("transcript") is not None and result.get("modality") in ("audio", "video"):
        meta = []
        if result.get("duration_sec"):
            meta.append(f"⏱️ {result['duration_sec']:.1f}s")
        if result.get("language"):
            meta.append(f"🌐 {result['language']}")
        if result.get("transcription_backend"):
            meta.append(f"🎙️ {result['transcription_backend']}")
        with st.expander("🎙️ Speech transcript  " + "  ·  ".join(meta), expanded=False):
            st.write(result["transcript"] or "_No speech detected._")

    if result.get("ocr_text"):
        with st.expander("🔤 Text extracted from image / frames (OCR)"):
            st.text(result["ocr_text"])

    if result.get("frames"):
        with st.expander(f"🎞️ Frame timeline ({len(result['frames'])} frames sampled)"):
            html_block("".join(
                f'<div class="frame"><code>{f["timestamp"]:.1f}s</code>'
                f'{html.escape(f.get("ocr_text") or "") or "<span class=muted>no on-screen text</span>"}'
                + (f' <span class="pill">{html.escape(f["vision_top_label"])}</span>' if f.get("vision_top_label") else "")
                + "</div>"
                for f in result["frames"]
            ))

    with st.expander("🧪 Technical evidence (raw JSON)"):
        st.json(result)

    st.caption(
        "Overall harm score = average of the RoBERTa classifier and the Groq AI score (classifier only when AI is off). "
        "This is a research prototype — always have a human review moderation decisions."
    )


def record(result: dict, icon: str, preview: str) -> None:
    llm = result.get("llm_analysis") or {}
    model_score = float(result.get("harmful_score", 0)) * 100
    score = (model_score + llm["harmful_score"]) / 2 if llm.get("available") and "harmful_score" in llm else model_score
    st.session_state.setdefault("history", []).append(
        {"icon": icon, "preview": (preview[:26] + "…") if len(preview) > 26 else preview, "score": score, "at": datetime.now()}
    )


def call_api(endpoint: str, *, key: str, icon: str, preview: str, timeout: int = 600, **kwargs) -> None:
    params = kwargs.pop("params", {})
    params["llm"] = str(use_llm).lower()
    with st.spinner("Analysing… this can take a while for audio and video on first run."):
        try:
            response = requests.post(f"{api_url}{endpoint}", params=params, timeout=timeout, **kwargs)
            if response.status_code >= 400:
                try:
                    detail = response.json().get("detail")
                except Exception:
                    detail = response.text
                st.error(f"API error {response.status_code}: {detail}")
                return
            result = response.json()
        except Exception as exc:
            st.error(f"Could not reach the API: {exc}")
            return
    st.session_state[key] = result
    record(result, icon, preview)
    st.rerun()


def upload_payload(uploaded) -> dict:
    return {"files": {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")}}


# ----------------------------------------------------------------------- tabs
tab_text, tab_image, tab_multi, tab_audio, tab_video = st.tabs(
    ["💬 Text", "🖼️ Image", "🧩 Text + Image", "🎙️ Audio", "🎬 Video"]
)

with tab_text:
    examples = {
        "— pick an example —": "",
        "Friendly": "I hope you have a great day, congrats on the win!",
        "Insult": "You are stupid and nobody likes you.",
        "Exclusion": "Nobody wants you here. Just leave the group.",
        "Threat": "Say that again and I'll find you after school.",
    }
    choice = st.selectbox("Try an example", list(examples), key="text_example")
    text = st.text_area(
        "Message to analyse",
        value=examples[choice],
        placeholder="Paste a comment, DM or post…",
        height=160,
    )
    if st.button("Analyse text", type="primary", key="btn_text"):
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            call_api("/predict/text", key="res_text", icon="💬", preview=text.strip(), json={"text": text}, timeout=180)
    if "res_text" in st.session_state:
        show_result(st.session_state["res_text"])

with tab_image:
    col_in, col_prev = st.columns([1, 1])
    with col_in:
        uploaded = st.file_uploader("Upload a screenshot or meme", type=["png", "jpg", "jpeg", "webp", "bmp"], key="up_image")
        go = st.button("Analyse image", type="primary", key="btn_image")
    with col_prev:
        if uploaded:
            st.image(uploaded, width="stretch")
    if go:
        if not uploaded:
            st.warning("Please upload an image.")
        else:
            call_api("/predict/image", key="res_image", icon="🖼️", preview=uploaded.name, **upload_payload(uploaded))
    if "res_image" in st.session_state:
        show_result(st.session_state["res_image"])

with tab_multi:
    col_in, col_prev = st.columns([1, 1])
    with col_in:
        caption = st.text_area("Post caption / accompanying text", placeholder="Optional text from the post…", height=120)
        uploaded_mm = st.file_uploader("Upload the image", type=["png", "jpg", "jpeg", "webp", "bmp"], key="up_multi")
        go = st.button("Analyse post", type="primary", key="btn_multi")
    with col_prev:
        if uploaded_mm:
            st.image(uploaded_mm, width="stretch")
    if go:
        if not uploaded_mm:
            st.warning("Please upload an image.")
        else:
            call_api(
                "/predict/multimodal", key="res_multi", icon="🧩", preview=caption.strip() or uploaded_mm.name,
                params={"text": caption}, **upload_payload(uploaded_mm),
            )
    if "res_multi" in st.session_state:
        show_result(st.session_state["res_multi"])

with tab_audio:
    st.markdown('<span class="muted">Voice notes, call recordings, podcasts · speech is transcribed with Whisper then analysed.</span>', unsafe_allow_html=True)
    source = st.radio("Source", ["Upload a file", "Record with microphone"], horizontal=True, key="audio_source")
    audio_file = None
    if source == "Upload a file":
        audio_file = st.file_uploader(
            "Upload audio", type=["mp3", "wav", "m4a", "ogg", "flac", "webm", "aac", "opus"], key="up_audio"
        )
    else:
        audio_file = st.audio_input("Record a voice message", key="rec_audio")
    if audio_file:
        st.audio(audio_file)
    if st.button("Analyse audio", type="primary", key="btn_audio"):
        if not audio_file:
            st.warning("Please upload or record audio.")
        else:
            name = getattr(audio_file, "name", None) or "recording.wav"
            payload = {"files": {"file": (name, audio_file.getvalue(), getattr(audio_file, "type", None) or "audio/wav")}}
            call_api("/predict/audio", key="res_audio", icon="🎙️", preview=name, **payload)
    if "res_audio" in st.session_state:
        show_result(st.session_state["res_audio"])

with tab_video:
    st.markdown('<span class="muted">Clips, reels, stories · we sample frames for on-screen text (OCR) and transcribe the soundtrack.</span>', unsafe_allow_html=True)
    col_in, col_prev = st.columns([1, 1])
    with col_in:
        video_file = st.file_uploader("Upload video", type=["mp4", "mov", "avi", "mkv", "webm", "m4v", "mpeg"], key="up_video")
        go = st.button("Analyse video", type="primary", key="btn_video")
    with col_prev:
        if video_file:
            st.video(video_file)
    if go:
        if not video_file:
            st.warning("Please upload a video.")
        else:
            call_api("/predict/video", key="res_video", icon="🎬", preview=video_file.name, **upload_payload(video_file))
    if "res_video" in st.session_state:
        show_result(st.session_state["res_video"])
