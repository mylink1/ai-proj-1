"""
Audio post-processing: layers realistic ambient noise over synthesised speech
to make the voice sound like it was captured in a real room rather than a
studio isolation booth.

Noise layers
------------
1. Pink noise  (1/f)  – primary room ambience; warm, mid-forward
2. Brown noise (1/f²) – low-frequency HVAC rumble and room resonance
3. Crackle           – sparse, very-low-amplitude impulses that simulate
                       subtle microphone handling or tape character
4. Voice micro-variation – a slow random amplitude envelope (2–6 Hz) applied
                       to the speech itself, mimicking natural breath and
                       proximity inconsistency

All four layers are mixed, then soft-clipped with tanh to prevent clipping.

Pipeline
--------
  MP3 bytes → decode (pydub) → float32 numpy array
  → layer noise + voice micro-variation
  → tanh soft-clip → re-encode to MP3 bytes → return
"""

import io
import logging
import numpy as np
from scipy.signal import lfilter
from pydub import AudioSegment

logger = logging.getLogger(__name__)


# ── Noise generators ──────────────────────────────────────────────────────────

def _pink_noise(n: int, amplitude: float) -> np.ndarray:
    """
    1/f pink noise via Voss-McCartney IIR (Paul Kellett coefficients).
    Spectral slope: −3 dB/octave — matches room ambience energy profile.
    """
    white = np.random.randn(n).astype(np.float64)
    b = np.array([0.049922035, -0.095993537,  0.050612699, -0.004408786])
    a = np.array([1.0,         -2.494956002,  2.017265875, -0.522189400])
    pink = lfilter(b, a, white).astype(np.float32)
    rms = np.sqrt(np.mean(pink ** 2))
    return (pink / rms * amplitude) if rms > 0 else pink


def _brown_noise(n: int, amplitude: float) -> np.ndarray:
    """
    1/f² brown (red) noise by cumulative sum of white noise + high-pass wash.
    Emphasises very low frequencies — HVAC hum, room resonance, floor rumble.
    """
    white = np.random.randn(n).astype(np.float64)
    brown = np.cumsum(white)

    # Drift-correct: subtract slow trend so DC doesn't saturate
    brown -= np.linspace(brown[0], brown[-1], n)

    # Gentle high-pass at ~20 Hz to remove inaudible DC swell
    # One-pole IIR: y[n] = x[n] - x[n-1] + 0.995*y[n-1]
    hp = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        hp[i] = brown[i] - brown[i - 1] + 0.995 * hp[i - 1]

    hp = hp.astype(np.float32)
    rms = np.sqrt(np.mean(hp ** 2))
    return (hp / rms * amplitude) if rms > 0 else hp


def _crackle(n: int, amplitude: float, density: float = 0.0004) -> np.ndarray:
    """
    Sparse random impulses — subtle microphone handling noise / tape character.

    density : fraction of samples that fire (0.0004 ≈ 17 clicks/second @ 44 kHz).
    Each impulse decays over ~3 ms via a fast exponential so it sounds like a
    soft pop rather than a click.
    """
    out = np.zeros(n, dtype=np.float32)
    decay_len = 132                              # ~3 ms at 44.1 kHz
    decay_curve = np.exp(-np.arange(decay_len) / 20.0).astype(np.float32)

    # Random impulse positions
    n_impulses = max(1, int(n * density))
    positions  = np.random.randint(0, n - decay_len, size=n_impulses)
    signs      = np.random.choice([-1.0, 1.0], size=n_impulses)

    for pos, sign in zip(positions, signs):
        out[pos : pos + decay_len] += sign * decay_curve

    peak = np.abs(out).max()
    return (out / peak * amplitude) if peak > 0 else out


def _voice_micro_variation(raw: np.ndarray, sample_rate: int,
                            depth: float = 0.025) -> np.ndarray:
    """
    Apply a slow random amplitude envelope (2–6 Hz) to the voice signal.

    This simulates natural breath variation, microphone proximity drift, and
    the tiny inconsistencies that make a voice feel live rather than processed.

    depth : peak-to-peak modulation as a fraction of full scale (0.025 = 2.5 %).
    """
    n = len(raw)

    # Build a smooth low-frequency random envelope using a running average
    # of white noise — avoids scipy dependency for a simple need.
    lfo_raw    = np.random.randn(n).astype(np.float32)

    # Smooth with a box filter wide enough to keep only 2–6 Hz content
    # Window ≈ sample_rate / 4  (keeps energy below ~4 Hz)
    win = max(1, sample_rate // 4)
    kernel = np.ones(win, dtype=np.float32) / win
    lfo = np.convolve(lfo_raw, kernel, mode='same')

    lfo_peak = np.abs(lfo).max()
    if lfo_peak > 0:
        lfo = lfo / lfo_peak          # normalise to ±1

    # Scale to depth and shift to (1 - depth/2) … (1 + depth/2)
    envelope = 1.0 + lfo * (depth / 2.0)
    return raw * envelope


# ── Main entry point ──────────────────────────────────────────────────────────

def add_ambient_noise(
    mp3_bytes: bytes,
    noise_amplitude: float = 0.008,
    output_format: str = "mp3",
) -> bytes:
    """
    Layer realistic ambient noise over *mp3_bytes* and return processed audio.

    Parameters
    ----------
    mp3_bytes       : Raw MP3 bytes from Murf.
    noise_amplitude : Base RMS amplitude for the pink noise layer.
                      Brown noise is added at 55 % of this, crackle at 12 %.
                      Range: 0.004 (subtle) – 0.020 (clearly noticeable room).
    output_format   : "mp3" or "wav"

    Noise layer proportions
    -----------------------
      Pink  noise : noise_amplitude         (primary room tone)
      Brown noise : noise_amplitude × 0.55  (low-frequency rumble)
      Crackle     : noise_amplitude × 0.12  (sparse impulse character)
    """
    if not mp3_bytes:
        raise ValueError("Received empty audio bytes.")

    # ── Decode ────────────────────────────────────────────────────────────────
    try:
        segment: AudioSegment = AudioSegment.from_file(
            io.BytesIO(mp3_bytes), format="mp3"
        )
    except Exception as exc:
        logger.error("pydub decode failed: %s", exc)
        raise

    sample_rate  = segment.frame_rate
    n_channels   = segment.channels
    sample_width = segment.sample_width
    max_val      = float(2 ** (8 * sample_width - 1))

    raw = np.array(segment.get_array_of_samples(), dtype=np.float32)
    raw_norm = raw / max_val                   # float32 in [-1, 1]

    n = len(raw_norm)

    # ── Layer 1 — pink noise (room ambience) ──────────────────────────────────
    pink   = _pink_noise(n, noise_amplitude)

    # ── Layer 2 — brown noise (low-frequency rumble) ─────────────────────────
    brown  = _brown_noise(n, noise_amplitude * 0.55)

    # ── Layer 3 — crackle (sparse impulse character) ─────────────────────────
    crack  = _crackle(n, noise_amplitude * 0.12)

    # ── Layer 4 — voice micro-variation (breath inconsistency) ───────────────
    voice  = _voice_micro_variation(raw_norm, sample_rate, depth=0.03)

    # ── Mix all layers ────────────────────────────────────────────────────────
    mixed = voice + pink + brown + crack

    # Soft-clip to prevent digital clipping while preserving loudness
    mixed = np.tanh(mixed)

    # ── Convert back to 16-bit PCM ────────────────────────────────────────────
    mixed_int = (mixed * max_val).astype(np.int16)

    # ── Re-encode via pydub ───────────────────────────────────────────────────
    out_segment = AudioSegment(
        mixed_int.tobytes(),
        frame_rate=sample_rate,
        sample_width=2,
        channels=n_channels,
    )

    buf = io.BytesIO()
    out_segment.export(buf, format=output_format, bitrate="128k")
    buf.seek(0)
    return buf.read()
