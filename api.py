"""
FastAPI backend – The Empathy Engine

Endpoints
---------
POST /synthesize
    Body : { "text": "...", "voice_id": "optional-override" }
    Returns : JSON with emotion metadata + base64-encoded MP3 audio

GET /emotions
    Returns the full emotion configuration catalogue

GET /health
    Liveness probe
"""

import base64
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import EMOTION_CONFIGS
from emotion_engine import classify_emotion
from tts_engine import synthesize
from audio_processor import add_ambient_noise

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("empathy_engine.api")


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Empathy Engine API starting up…")
    yield
    logger.info("Empathy Engine API shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="The Empathy Engine",
    description="Emotion-driven Text-to-Speech via Groq + Murf",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class SynthesizeRequest(BaseModel):
    text:     str = Field(..., min_length=1, max_length=2000,
                          description="Text to synthesise")
    voice_id: str | None = Field(None,
                                 description="Murf voice ID override (e.g. en-US-natalie)")


class EmotionResult(BaseModel):
    emotion:        str
    intensity:      float
    rationale:      str
    description:    str
    emoji:          str
    color:          str
    groq_latency_ms: int


class SynthesizeResponse(BaseModel):
    emotion_result:  EmotionResult
    audio_base64:    str
    audio_format:    str = "mp3"
    tts_latency_ms:  int
    total_latency_ms: int


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/emotions")
async def list_emotions():
    """Return the complete emotion-to-voice-config catalogue."""
    return {
        k: {
            "description": v["description"],
            "emoji":       v["emoji"],
            "color":       v["color"],
            "rate":        v["rate"],
            "pitch":       v["pitch"],
            "style":       v["murf_style"],
            "variation":   v["variation"],
        }
        for k, v in EMOTION_CONFIGS.items()
    }


@app.post("/synthesize", response_model=SynthesizeResponse)
async def synthesize_endpoint(req: SynthesizeRequest):
    """
    Full pipeline: text → emotion classification → TTS → noise → base64 audio.
    """
    t_start = time.perf_counter()

    # ── Step 1: Emotion classification (Groq) ─────────────────────────────────
    try:
        emotion_data = classify_emotion(req.text)
    except Exception as exc:
        logger.exception("Emotion classification failed")
        raise HTTPException(status_code=502, detail=f"Emotion engine error: {exc}")

    emotion   = emotion_data["emotion"]
    intensity = emotion_data["intensity"]
    cfg       = EMOTION_CONFIGS[emotion]

    # ── Step 2: TTS synthesis (Murf) ─────────────────────────────────────────
    try:
        mp3_bytes, tts_latency = synthesize(
            text=req.text,
            emotion=emotion,
            intensity=intensity,
            voice_id=req.voice_id,
        )
    except Exception as exc:
        logger.exception("TTS synthesis failed")
        raise HTTPException(status_code=502, detail=f"TTS engine error: {exc}")

    # ── Step 3: Add ambient noise ─────────────────────────────────────────────
    try:
        processed_bytes = add_ambient_noise(
            mp3_bytes,
            noise_amplitude=cfg["noise_amplitude"],
        )
    except Exception as exc:
        logger.warning("Noise processing failed (%s) – using raw TTS audio", exc)
        processed_bytes = mp3_bytes

    total_ms = int((time.perf_counter() - t_start) * 1000)

    # ── Step 4: Encode and respond ────────────────────────────────────────────
    audio_b64 = base64.b64encode(processed_bytes).decode("utf-8")

    return SynthesizeResponse(
        emotion_result=EmotionResult(
            emotion=emotion,
            intensity=round(intensity, 3),
            rationale=emotion_data["rationale"],
            description=cfg["description"],
            emoji=cfg["emoji"],
            color=cfg["color"],
            groq_latency_ms=emotion_data["latency_ms"],
        ),
        audio_base64=audio_b64,
        audio_format="mp3",
        tts_latency_ms=tts_latency,
        total_latency_ms=total_ms,
    )


# ── Dev runner ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    from config import API_HOST, API_PORT

    uvicorn.run("api:app", host=API_HOST, port=API_PORT, reload=True)
