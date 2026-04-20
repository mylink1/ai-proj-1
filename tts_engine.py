"""
Murf Text-to-Speech engine with emotion-driven voice modulation.

The voice parameters are pulled from config.EMOTION_CONFIGS and scaled
by the intensity value returned by the emotion classifier, so a mildly
happy sentence sounds different from an ecstatically happy one even though
both fall into the same emotion bucket.

Murf parameter ranges
---------------------
  rate      : int  -50 … +50  (speed; negative = slower, positive = faster)
  pitch     : int  -50 … +50  (pitch; negative = lower, positive = higher)
  murf_style: str              named voice style ("Conversational", "Promo", "Sad", "Sobbing" …)
  variation : int  0 … N      expressiveness / natural variation

Intensity scaling
-----------------
For numeric params (rate, pitch, variation):

    value = round(neutral_value + (target_value − neutral_value) × intensity)

Style is selected from the target emotion directly (styles don't interpolate).
At very low intensity (<0.15) the neutral style is used regardless.
"""

import base64
import logging
import time
from io import BytesIO

import httpx
import murf as murf_sdk

from config import (
    MURF_API_KEY,
    MURF_VOICE_ID,
    MURF_OUTPUT_FORMAT,
    MURF_SAMPLE_RATE,
    EMOTION_CONFIGS,
)

logger = logging.getLogger(__name__)

_client: murf_sdk.Murf | None = None

# Neutral "baseline" – interpolation anchor at intensity = 0
_NEUTRAL = EMOTION_CONFIGS["neutral"]


def _get_client() -> murf_sdk.Murf:
    global _client
    if _client is None:
        if not MURF_API_KEY:
            raise ValueError("MURF_API_KEY is not set. Add it to your .env file.")
        _client = murf_sdk.Murf(api_key=MURF_API_KEY)
    return _client


def _clamp_int(value: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, round(value)))


def _interpolate_config(emotion: str, intensity: float) -> dict:
    """
    Blend numeric params with the neutral baseline by intensity.
    Returns: rate (int), pitch (int), variation (int), murf_style (str).
    """
    target = EMOTION_CONFIGS.get(emotion, _NEUTRAL)

    def blend(key: str) -> float:
        return _NEUTRAL[key] + (target[key] - _NEUTRAL[key]) * intensity

    # Use the emotion's named style only when intensity is meaningful;
    # otherwise fall back to neutral's style to avoid jarring delivery.
    style = target["murf_style"] if intensity >= 0.15 else _NEUTRAL["murf_style"]

    return {
        "rate":       _clamp_int(blend("rate"),      -50, 50),
        "pitch":      _clamp_int(blend("pitch"),     -50, 50),
        "variation":  _clamp_int(blend("variation"),   0, 10),
        "murf_style": style,
    }


def synthesize(
    text: str,
    emotion: str = "neutral",
    intensity: float = 0.5,
    voice_id: str | None = None,
) -> tuple[bytes, int]:
    """
    Convert *text* to speech with Murf voice parameters modulated by
    *emotion* and *intensity*.

    Returns
    -------
    (mp3_bytes, latency_ms)
    """
    client = _get_client()
    vid    = voice_id or MURF_VOICE_ID
    cfg    = _interpolate_config(emotion, intensity)

    logger.info(
        "TTS | emotion=%s intensity=%.2f rate=%d pitch=%d style=%s variation=%d",
        emotion, intensity, cfg["rate"], cfg["pitch"],
        cfg["murf_style"], cfg["variation"],
    )

    t0 = time.perf_counter()

    response = client.text_to_speech.generate(
        text=text,
        voice_id=vid,
        format=MURF_OUTPUT_FORMAT,
        sample_rate=MURF_SAMPLE_RATE,
        rate=cfg["rate"],
        pitch=cfg["pitch"],
        style=cfg["murf_style"],
        variation=cfg["variation"],
        encode_as_base_64=True,       # receive audio directly, no second download
        model_version="GEN2",
    )

    latency_ms = int((time.perf_counter() - t0) * 1000)

    # encoded_audio is a base64 string when encode_as_base_64=True
    if not response.encoded_audio:
        # Fallback: download from URL if base64 wasn't returned
        logger.warning("encoded_audio missing — downloading from URL")
        dl = httpx.get(response.audio_file, timeout=30)
        dl.raise_for_status()
        audio_bytes = dl.content
    else:
        audio_bytes = base64.b64decode(response.encoded_audio)

    logger.info("TTS complete | %d bytes | %d ms", len(audio_bytes), latency_ms)
    return audio_bytes, latency_ms
