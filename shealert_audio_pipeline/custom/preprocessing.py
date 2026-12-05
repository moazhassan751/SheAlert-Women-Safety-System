"""ONE shared audio preprocessing contract for training, evaluation, the Python cascade and Kotlin.

Contract (mirrors android_handover/kotlin/SheAlertAudioClassifier.kt):
  1. load -> mono float32 at 16 kHz (soundfile; polyphase resampling when the file rate differs);
  2. take the centre 3.0 s (48,000 samples) of a longer clip;
  3. fill a shorter clip to 3.0 s with the chosen ``pad`` policy (the phone never needs padding:
     it always has a full 3 s window from the microphone ring buffer);
  4. peak-normalise THE WINDOW (x / max|x| when max|x| > 1e-6), exactly like the phone.

Phase 0 evidence (output/phase0_custom_zeroshot/phase0_preproc_zeroshot.json, custom folds 1-4):
whole-clip vs per-window normalisation changes 0.6 % of predictions (cosine 0.998) - so the phone
rule (per window) is adopted everywhere at no accuracy cost. Padding changes embeddings a lot
(mean cosine 0.74-0.76 vs zero padding), so the pad policy is chosen on VALIDATION in Phase 4
among {"zero", "native", "noise"}.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

TARGET_SR = 16000
WINDOW_SAMPLES = 48000
PEAK_FLOOR = 1e-6
PAD_POLICIES = ("zero", "native", "loop", "noise")


def load_audio(path: Path | str, target_sr: int = TARGET_SR) -> np.ndarray:
    """Load any audio file as mono float32 at ``target_sr``. Raises on failure (callers log it)."""
    import soundfile as sf

    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        import librosa  # mp3/ogg/webm fallback

        data, sr = librosa.load(str(path), sr=None, mono=True)
    data = np.asarray(data, dtype=np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != target_sr:
        from scipy.signal import resample_poly

        g = math.gcd(int(sr), int(target_sr))
        data = resample_poly(data, target_sr // g, int(sr) // g).astype(np.float32)
    return data


def peak_normalise(window: np.ndarray, floor: float = PEAK_FLOOR) -> np.ndarray:
    """x / max|x| if max|x| > floor (identical to the Kotlin classifier)."""
    peak = float(np.max(np.abs(window))) if len(window) else 0.0
    if peak > floor:
        window = window / peak
    return window.astype(np.float32)


def centre_crop(y: np.ndarray, n: int = WINDOW_SAMPLES) -> np.ndarray:
    if len(y) > n:
        start = (len(y) - n) // 2
        return y[start:start + n]
    return y


def room_tone_level(y: np.ndarray, frame: int = 400) -> float:
    """10th-percentile 25 ms frame RMS of the clip: the level of its own background."""
    n = len(y) // frame
    if n < 3:
        return float(np.sqrt(np.mean(y ** 2) + 1e-12)) * 0.05
    rms = np.sqrt(np.mean(y[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    return float(np.percentile(rms, 10))


def _fit_noise(noise: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    if len(noise) == 0:
        raise ValueError("empty noise array")
    if len(noise) < length:
        noise = np.tile(noise, int(math.ceil(length / len(noise))))
    start = int(rng.integers(0, len(noise) - length + 1))
    return noise[start:start + length].astype(np.float32)


def pad_window(
    y: np.ndarray,
    pad: str = "zero",
    n: int = WINDOW_SAMPLES,
    noise: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Bring a (cropped) clip to ``n`` samples with one pad policy; the clip stays centred."""
    if pad not in PAD_POLICIES:
        raise ValueError(f"unknown pad policy {pad!r}")
    if len(y) >= n or pad == "native":
        return y.astype(np.float32)
    missing = n - len(y)
    left = missing // 2
    if pad == "zero":
        return np.pad(y, (left, missing - left)).astype(np.float32)
    if pad == "loop":
        reps = np.tile(y, int(math.ceil(n / max(len(y), 1))) + 1)
        return reps[:n].astype(np.float32)
    # pad == "noise": real background (training-pool noise) at the clip's own room-tone level
    if noise is None:
        raise ValueError("pad='noise' needs a noise array")
    rng = rng or np.random.default_rng(0)
    bed = _fit_noise(noise, n, rng)
    bed = bed / (np.sqrt(np.mean(bed ** 2)) + 1e-12) * room_tone_level(y)
    out = bed.copy()
    out[left:left + len(y)] += y
    return out.astype(np.float32)


def make_window(
    y: np.ndarray,
    pad: str = "zero",
    normalise: bool = True,
    noise: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """The shared contract: centre 3 s crop -> pad policy -> per-window peak normalisation."""
    window = pad_window(centre_crop(np.asarray(y, dtype=np.float32)), pad=pad, noise=noise, rng=rng)
    return peak_normalise(window) if normalise else window


def stream_windows(y: np.ndarray, hop: int = 8000, n: int = WINDOW_SAMPLES) -> Iterator[tuple[int, np.ndarray]]:
    """Sliding raw windows over a long stream (start sample, window); normalise per window later."""
    for start in range(0, max(len(y) - n, 0) + 1, hop):
        yield start, y[start:start + n]
