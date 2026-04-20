"""
Central configuration: emotion-to-voice mappings and app settings.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────────────────────────
MURF_API_KEY = os.getenv("MURF_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# ── Murf ──────────────────────────────────────────────────────────────────────
# Default voice: en-US-ken supports all five styles used below.
# Override with any Murf voice ID that supports the required styles.
MURF_VOICE_ID     = os.getenv("MURF_VOICE_ID", "en-US-ken")
MURF_OUTPUT_FORMAT = "MP3"          # MP3 | WAV | FLAC | OGG
MURF_SAMPLE_RATE  = 44100           # 8000 | 24000 | 44100 | 48000

# ── Groq ──────────────────────────────────────────────────────────────────────
# llama-3.1-8b-instant → fastest; llama-3.3-70b-versatile → smartest
GROQ_MODEL = "llama-3.3-70b-versatile"

# ── FastAPI ───────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000

# ── Emotion Definitions ───────────────────────────────────────────────────────
# Five emotional states mapped to Murf voice parameters:
#
#   rate            – Murf: speaking speed  (-50 = very slow … 0 = normal … +50 = very fast)
#   pitch           – Murf: voice pitch     (-50 = very low  … 0 = normal … +50 = very high)
#   murf_style      – Murf: named voice style ("Conversational", "Promo", "Sad", "Sobbing", …)
#   variation       – Murf: expressiveness   (0 = robotic/flat … higher = more natural variation)
#   noise_amplitude – Our post-processing: RMS amplitude of pink ambient noise added to audio
#
# Intensity scaling: every numeric parameter is linearly interpolated between
# the neutral baseline (intensity=0) and the target emotion (intensity=1).
#
# Style mapping rationale:
#   Extremely Happy → "Promo"          – upbeat, energetic ad/announcement delivery
#   Happy           → "Conversational" – warm, natural everyday tone
#   Neutral         → "Conversational" – balanced default
#   Sad             → "Sad"            – subdued, measured delivery
#   Very Sad        → "Sobbing"        – broken, heavy affect

EMOTION_CONFIGS: dict[str, dict] = {
    "extremely_happy": {
        "rate":            28,
        "pitch":           18,
        "murf_style":      "Promo",
        "variation":       3,
        "noise_amplitude": 0.013,
        "description":     "Extremely Happy",
        "emoji":           "🤩",
        "color":           "#FFD700",
    },
    "happy": {
        "rate":            12,
        "pitch":           8,
        "murf_style":      "Conversational",
        "variation":       2,
        "noise_amplitude": 0.011,
        "description":     "Happy",
        "emoji":           "😊",
        "color":           "#90EE90",
    },
    "neutral": {
        "rate":            0,
        "pitch":           0,
        "murf_style":      "Conversational",
        "variation":       1,
        "noise_amplitude": 0.009,
        "description":     "Neutral",
        "emoji":           "😐",
        "color":           "#D3D3D3",
    },
    "sad": {
        "rate":            -18,
        "pitch":           -12,
        "murf_style":      "Sad",
        "variation":       1,
        "noise_amplitude": 0.008,
        "description":     "Sad",
        "emoji":           "😢",
        "color":           "#87CEEB",
    },
    "very_sad": {
        "rate":            -30,
        "pitch":           -20,
        "murf_style":      "Sobbing",
        "variation":       0,
        "noise_amplitude": 0.007,
        "description":     "Very Sad",
        "emoji":           "😭",
        "color":           "#6495ED",
    },
}

VALID_EMOTIONS = list(EMOTION_CONFIGS.keys())
