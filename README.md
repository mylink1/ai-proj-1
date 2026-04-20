# The Empathy Engine

> AI-powered Text-to-Speech that listens to how text *feels* — then speaks accordingly.

The Empathy Engine detects the emotion of any input text using a large language model, then dynamically modulates the voice parameters of a Murf speech synthesis call to match that emotion. The result is synthesised audio that sounds genuinely happy, calm, or sorrowful — not just accurate.

---

## Demo Flow

```
"I just got the job!!" ──► Groq LLM ──► extremely_happy (intensity 0.93)
                                              │
                                              ▼
                                         Murf TTS
                              rate=+28  pitch=+18  style="Promo"  variation=3
                                              │
                                              ▼
                                  Pink-noise mixer (ambient warmth)
                                              │
                                              ▼
                                     🔊 Expressive MP3
```

---

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                  Streamlit UI  :8501                 │
│  Text area → Generate button → Emotion badge         │
│  Voice-param metrics → Audio player → Download       │
└───────────────────────┬──────────────────────────────┘
                        │  POST /synthesize
                        ▼
┌──────────────────────────────────────────────────────┐
│                 FastAPI Backend  :8000               │
│                                                      │
│  ┌─────────────────┐   ┌──────────────────────────┐  │
│  │  Groq LLM       │   │  Murf TTS                │  │
│  │  (emotion clf)  │──►│  (voice synthesis)       │  │
│  │  ~200–400 ms    │   │  GEN2 model              │  │
│  └─────────────────┘   └──────────────┬───────────┘  │
│                                       │              │
│                         ┌─────────────▼────────────┐ │
│                         │  Pink-noise processor    │ │
│                         │  (ambient warmth)        │ │
│                         └─────────────┬────────────┘ │
│                                       │              │
│                            base64 MP3 in JSON        │
└──────────────────────────────────────────────────────┘
```

### File Overview

| File | Responsibility |
|---|---|
| `config.py` | Emotion-to-voice parameter table, API settings |
| `emotion_engine.py` | Groq LLM call, JSON-mode classification, intensity scoring |
| `tts_engine.py` | Murf SDK call, intensity-scaled parameter interpolation |
| `audio_processor.py` | Pink-noise generation (Voss-McCartney IIR), audio mixing |
| `api.py` | FastAPI app — `POST /synthesize`, `GET /emotions`, `GET /health` |
| `streamlit_app.py` | Streamlit frontend — input, badge, metrics, player |
| `run.sh` | One-command launcher for both processes |

---

## Emotion Model

Five emotional states are supported. Each maps to a distinct Murf voice configuration:

| Emotion | Rate | Pitch | Style | Variation | Noise Level |
|---|---|---|---|---|---|
| 🤩 Extremely Happy | +28 | +18 | Promo | 3 | 0.0025 |
| 😊 Happy | +12 | +8 | Conversational | 2 | 0.0018 |
| 😐 Neutral | 0 | 0 | Conversational | 1 | 0.0010 |
| 😢 Sad | −18 | −12 | Sad | 1 | 0.0008 |
| 😭 Very Sad | −30 | −20 | Sobbing | 0 | 0.0005 |

**Murf parameter meanings**

- **Rate** — speaking speed; range −50 (very slow) to +50 (very fast)
- **Pitch** — voice tonal height; range −50 (very low) to +50 (very high)
- **Style** — named delivery mode baked into the voice model (Promo, Conversational, Sad, Sobbing, etc.)
- **Variation** — amount of natural pause/pitch/speed variation; 0 = robotic, higher = more lifelike
- **Noise level** — RMS amplitude of ambient pink noise blended in post-processing

### Intensity Scaling

The Groq classifier returns both an emotion label *and* an intensity score (0–1). Every numeric Murf parameter is linearly interpolated between the neutral baseline (intensity = 0) and the full emotion config (intensity = 1):

```
value = round(neutral_value + (emotion_value − neutral_value) × intensity)
```

The voice style switches to the emotion's named style once intensity ≥ 0.15; below that threshold it stays at Conversational to avoid jarring delivery for barely-detectable emotions.

---

## Ambient Noise

Real voices are never recorded in an anechoic chamber. To close the gap between synthesised audio and natural speech, a small amount of **pink noise** (1/f noise) is mixed into every output.

Pink noise uses a Voss-McCartney IIR filter that produces a −3 dB/octave spectral slope — matching the energy profile of real room ambience far better than white noise. The amplitude is kept between 0.0005 and 0.0025 RMS (inaudible at normal listening volume, but detectable by the ear as warmth and presence). A soft `tanh` clip prevents any chance of digital clipping after mixing.

---

## Tech Stack

| Layer | Technology | Version |
|---|---|---|
| LLM / Emotion | Groq API — `llama-3.3-70b-versatile` | groq 1.1.2 |
| TTS | Murf API — GEN2 model | murf (latest) |
| Backend | FastAPI + Uvicorn | 0.135.3 / 0.44.0 |
| Frontend | Streamlit | 1.56.0 |
| Audio DSP | NumPy + SciPy + pydub | 2.4.4 / 1.17.1 / 0.25.1 |
| HTTP client | httpx | 0.28.1 |
| Language | Python 3.11+ | — |

---

## Setup

### 1. Prerequisites

- Python 3.11 or higher
- A [Groq](https://console.groq.com) API key (free tier works)
- A [Murf](https://murf.ai) API key

### 2. Clone & Create Virtual Environment

```bash
git clone <repo-url>
cd Darwyx-AI_Assignment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Keys

Copy the example env file and fill in your keys:

```bash
cp .env.example .env
```

Open `.env` and set:

```dotenv
MURF_API_KEY=your_murf_api_key_here
GROQ_API_KEY=your_groq_api_key_here

# Optional: pick a specific Murf voice
# MURF_VOICE_ID=en-US-ken
```

### 5. Choosing a Murf Voice

The default voice is **`en-US-ken`**, which supports all five styles used by the engine (Conversational, Promo, Sad, Sobbing). To use a different voice it must support at minimum these four styles.

Get a full list of voices and their supported styles from the Murf API:

```bash
curl -H "api-key: $MURF_API_KEY" https://api.murf.ai/v1/speech/voices
```

**Example voices with broad style support**

| Voice ID | Name | Gender | Accent |
|---|---|---|---|
| `en-US-ken` | Ken | Male | US (default) |
| `en-US-natalie` | Natalie | Female | US |
| `en-US-miles` | Miles | Male | US |
| `en-UK-hazel` | Hazel | Female | British |
| `en-UK-ryan` | Ryan | Male | British |

> Not all voices support every style. If Murf returns an error about an unsupported style, switch to `en-US-ken` which is the most comprehensively styled voice.

---

## Running the App

```bash
# Terminal 1 — backend
python api.py

# Terminal 2 — frontend
streamlit run streamlit_app.py
```

---

## API Reference

The FastAPI backend is fully usable independently (e.g. from a mobile app or CLI).

Interactive docs available at `http://127.0.0.1:8000/docs` once the server is running.

### `POST /synthesize`

Runs the full pipeline: emotion detection → Murf TTS → noise → base64 audio.

**Request body**
```json
{
  "text": "I just found out I passed my exam!",
  "voice_id": "en-US-natalie"
}
```

**Response**
```json
{
  "emotion_result": {
    "emotion": "extremely_happy",
    "intensity": 0.88,
    "rationale": "Exam success expressed with exclamation signals strong positive affect.",
    "description": "Extremely Happy",
    "emoji": "🤩",
    "color": "#FFD700",
    "groq_latency_ms": 312
  },
  "audio_base64": "<base64-encoded MP3>",
  "audio_format": "mp3",
  "tts_latency_ms": 890,
  "total_latency_ms": 1230
}
```

### `GET /emotions`

Returns the full emotion catalogue with all Murf voice parameters.

```json
{
  "extremely_happy": { "rate": 28, "pitch": 18, "style": "Promo", "variation": 3, ... },
  "happy":           { "rate": 12, "pitch":  8, "style": "Conversational", ... },
  ...
}
```

---

## Latency Profile

| Step | Typical Latency |
|---|---|
| Groq emotion classification | 200 – 450 ms |
| Murf GEN2 TTS | 800 – 1800 ms |
| Pink-noise mixing (post-processing) | 30 – 80 ms |
| **Total end-to-end** | **~1 – 2.5 seconds** |

Latency is displayed in the Streamlit UI after every generation and in the API response.

---

## Project Structure

```
Darwyx-AI_Assignment/
├── api.py                # FastAPI backend
├── streamlit_app.py      # Streamlit frontend
├── emotion_engine.py     # Groq LLM emotion classifier
├── tts_engine.py         # Murf TTS engine
├── audio_processor.py    # Pink-noise audio processor
├── config.py             # Emotion configs & settings
├── requirements.txt      # Python dependencies
├── run.sh                # One-command launcher
├── .env                  # Your API keys (not committed)
└── .env.example          # Key template
```
