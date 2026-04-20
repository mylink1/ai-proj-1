"""
Streamlit frontend – The Empathy Engine

Calls the FastAPI backend at API_URL and renders:
  • Emotion badge (emoji + label + intensity bar)
  • Vocal parameter breakdown
  • Embedded audio player
  • Latency diagnostics
"""

import base64
import time

import httpx
import streamlit as st

# ── Config ────────────────────────────────────────────────────────────────────
API_URL = "http://127.0.0.1:8000"

EXAMPLE_TEXTS = {
    "Extremely Happy 🤩":
        "I just got the job offer from my dream company!! I can't believe it — "
        "this is the best day of my entire life!!!",
    "Happy 😊":
        "Had a great workout this morning and the coffee was perfect. "
        "Looking forward to the rest of the day.",
    "Neutral 😐":
        "The quarterly report will be available for review by end of day Friday. "
        "Please ensure all submissions are completed before the deadline.",
    "Sad 😢":
        "I missed the deadline again. I really thought I had it this time, "
        "but things just didn't come together the way I hoped.",
    "Very Sad 😭":
        "I got the call this morning. She's gone. I don't even know how to "
        "process this. Everything feels empty.",
}

# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Empathy Engine",
    page_icon="🎙️",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main-title   { font-size: 2.4rem; font-weight: 800; text-align: center; margin-bottom: 0; }
  .sub-title    { font-size: 1.05rem; text-align: center; color: #666; margin-bottom: 2rem; }
  .emotion-card {
      border-radius: 12px;
      padding: 1rem 1.5rem;
      margin: 1rem 0;
      color: #111;
      font-weight: 600;
  }
  .param-box {
      background: #f9f9f9;
      border-radius: 8px;
      padding: 0.75rem 1rem;
      margin: 0.4rem 0;
      font-size: 0.88rem;
  }
  .latency-chip {
      display: inline-block;
      background: #eef2ff;
      border-radius: 20px;
      padding: 2px 12px;
      font-size: 0.8rem;
      color: #4f46e5;
      margin: 2px;
  }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🎙️ The Empathy Engine</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Type any text. The AI detects its emotion and speaks '
    'with a matching voice — faster, slower, brighter, or heavier.</p>',
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    voice_id_input = st.text_input(
        "Murf Voice ID (optional)",
        placeholder="e.g. en-US-natalie  (blank = default)",
    )

    st.markdown("---")
    st.subheader("Try an example")
    selected_example = st.selectbox(
        "Load example text",
        options=["— select —"] + list(EXAMPLE_TEXTS.keys()),
    )

    st.markdown("---")
    st.markdown("**Emotion → Voice Mapping**")
    emotion_info = {
        "🤩 Extremely Happy": "Rate +28 · Pitch +18 · Promo style",
        "😊 Happy":           "Rate +12 · Pitch +8 · Conversational",
        "😐 Neutral":         "Rate 0 · Pitch 0 · Conversational",
        "😢 Sad":             "Rate −18 · Pitch −12 · Sad style",
        "😭 Very Sad":        "Rate −30 · Pitch −20 · Sobbing style",
    }
    for label, hint in emotion_info.items():
        st.markdown(f"**{label}**  \n{hint}")

# ── Text area ─────────────────────────────────────────────────────────────────
prefill = ""
if selected_example != "— select —":
    prefill = EXAMPLE_TEXTS[selected_example]

text_input = st.text_area(
    "Enter your text",
    value=prefill,
    height=140,
    placeholder="Type anything here — a news headline, a personal message, a product pitch…",
)

generate_btn = st.button("Generate Speech  ▶", type="primary", use_container_width=True)

# ── Generation ────────────────────────────────────────────────────────────────
if generate_btn:
    if not text_input.strip():
        st.warning("Please enter some text first.")
        st.stop()

    with st.spinner("Analysing emotion and synthesising speech…"):
        payload: dict = {"text": text_input.strip()}
        if voice_id_input.strip():
            payload["voice_id"] = voice_id_input.strip()

        try:
            t0 = time.perf_counter()
            response = httpx.post(
                f"{API_URL}/synthesize",
                json=payload,
                timeout=60.0,
            )
            round_trip_ms = int((time.perf_counter() - t0) * 1000)
            response.raise_for_status()
            data = response.json()
        except httpx.ConnectError:
            st.error(
                "Cannot reach the backend API at `http://127.0.0.1:8000`. "
                "Make sure you started it with:\n\n"
                "```bash\npython api.py\n```"
            )
            st.stop()
        except httpx.HTTPStatusError as exc:
            st.error(f"API error {exc.response.status_code}: {exc.response.text}")
            st.stop()

    emotion_res = data["emotion_result"]
    emotion_key = emotion_res["emotion"]
    color       = emotion_res["color"]
    emoji       = emotion_res["emoji"]
    description = emotion_res["description"]
    intensity   = emotion_res["intensity"]

    # ── Emotion badge ─────────────────────────────────────────────────────────
    st.markdown(
        f'<div class="emotion-card" style="background:{color}40; '
        f'border-left: 5px solid {color};">'
        f'<span style="font-size:1.8rem">{emoji}</span>&nbsp;&nbsp;'
        f'<span style="font-size:1.3rem">{description}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Intensity bar
    st.markdown(f"**Intensity:** {intensity:.0%}")
    st.progress(intensity)

    # Rationale
    st.caption(f"_{emotion_res['rationale']}_")

    st.divider()

    # ── Voice parameters ──────────────────────────────────────────────────────
    st.subheader("Voice Parameters Applied")

    # Pull live values from the /emotions endpoint (or just show what we know)
    try:
        em_resp = httpx.get(f"{API_URL}/emotions", timeout=5.0)
        all_emotions = em_resp.json()
        vc = all_emotions.get(emotion_key, {})
    except Exception:
        vc = {}

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Rate (speed)",  f"{vc['rate']:+d}" if vc else "—")
        st.metric("Pitch",         f"{vc['pitch']:+d}" if vc else "—")
    with col2:
        st.metric("Style",         vc.get("style", "—") if vc else "—")
        st.metric("Variation",     str(vc["variation"]) if vc else "—")

    st.divider()

    # ── Audio player ──────────────────────────────────────────────────────────
    st.subheader("Generated Audio")
    audio_bytes = base64.b64decode(data["audio_base64"])
    st.audio(audio_bytes, format="audio/mp3")

    # Download button
    st.download_button(
        label="Download MP3",
        data=audio_bytes,
        file_name=f"empathy_{emotion_key}.mp3",
        mime="audio/mpeg",
    )

    st.divider()

    # ── Latency breakdown ─────────────────────────────────────────────────────
    st.subheader("Latency Breakdown")
    c1, c2, c3 = st.columns(3)
    c1.metric("Groq (emotion)", f"{emotion_res['groq_latency_ms']} ms")
    c2.metric("Murf (TTS)", f"{data['tts_latency_ms']} ms")
    c3.metric("Total (end-to-end)", f"{data['total_latency_ms']} ms")
