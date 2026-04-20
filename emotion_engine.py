"""
Emotion classification using Groq LLM.

Returns one of: extremely_happy | happy | neutral | sad | very_sad
plus an intensity score (0–1) and a short rationale.

Design notes
------------
* We use JSON-mode so the LLM must output a parseable object — no free-text
  surprises to handle.
* Temperature is set very low (0.05) so results are deterministic.
* We keep max_tokens small (120) to minimise time-to-first-token.
* The system prompt contains few-shot examples to anchor the classifier.
"""

import json
import time
import logging
from groq import Groq
from config import GROQ_API_KEY, GROQ_MODEL, VALID_EMOTIONS

logger = logging.getLogger(__name__)

_client: Groq | None = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is not set. Add it to your .env file.")
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


SYSTEM_PROMPT = """You are an expert emotion classifier for spoken-language generation.
Classify the EMOTION of the input text into EXACTLY ONE of these five categories:
  - extremely_happy : Euphoric, ecstatic, thrilled, over the moon
  - happy           : Pleased, cheerful, content, optimistic
  - neutral         : Matter-of-fact, informational, balanced, calm
  - sad             : Disappointed, unhappy, melancholic, regretful
  - very_sad        : Devastated, heartbroken, grieving, despairing

Also output an intensity score from 0.0 to 1.0 indicating HOW strongly the emotion
is expressed (0 = barely detectable, 1 = maximum intensity).

Respond ONLY with valid JSON matching this schema — no extra keys, no markdown:
{
  "emotion": "<one of the five labels>",
  "intensity": <float 0.0–1.0>,
  "rationale": "<one sentence explaining the classification>"
}

Few-shot examples:

Input: "I just got the promotion I've been working toward for five years!!"
Output: {"emotion": "extremely_happy", "intensity": 0.95, "rationale": "Multiple exclamation marks and a major life achievement signal extreme joy."}

Input: "Had a nice lunch with a friend today."
Output: {"emotion": "happy", "intensity": 0.45, "rationale": "A pleasant social event described in a calm, positive tone."}

Input: "The meeting is scheduled for 3 PM on Tuesday."
Output: {"emotion": "neutral", "intensity": 0.05, "rationale": "Pure factual statement with no emotional language."}

Input: "I didn't get the role. I really thought I had a shot this time."
Output: {"emotion": "sad", "intensity": 0.60, "rationale": "Disappointment and dashed expectations expressed in a subdued tone."}

Input: "He's gone. I can't believe he's actually gone. I don't know how to go on."
Output: {"emotion": "very_sad", "intensity": 0.97, "rationale": "Profound grief, denial, and hopelessness point to maximum sadness."}
"""


def classify_emotion(text: str) -> dict:
    """
    Classify the emotion of *text*.

    Returns
    -------
    dict with keys:
        emotion   – str, one of VALID_EMOTIONS
        intensity – float 0–1
        rationale – str
        latency_ms – int, Groq round-trip in milliseconds
    """
    if not text or not text.strip():
        return {
            "emotion": "neutral",
            "intensity": 0.0,
            "rationale": "Empty input; defaulting to neutral.",
            "latency_ms": 0,
        }

    client = _get_client()
    t0 = time.perf_counter()

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": f"Classify the emotion of this text:\n\n{text}"},
        ],
        response_format={"type": "json_object"},
        temperature=0.05,
        max_tokens=120,
    )

    latency_ms = int((time.perf_counter() - t0) * 1000)
    raw = response.choices[0].message.content.strip()

    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("Groq returned non-JSON: %s — %s", raw, exc)
        result = {"emotion": "neutral", "intensity": 0.5, "rationale": raw}

    # Sanitise
    emotion = result.get("emotion", "neutral")
    if emotion not in VALID_EMOTIONS:
        logger.warning("Unknown emotion '%s', falling back to neutral", emotion)
        emotion = "neutral"

    intensity = float(result.get("intensity", 0.5))
    intensity = max(0.0, min(1.0, intensity))

    return {
        "emotion":    emotion,
        "intensity":  intensity,
        "rationale":  result.get("rationale", ""),
        "latency_ms": latency_ms,
    }
