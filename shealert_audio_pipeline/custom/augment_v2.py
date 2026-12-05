"""Augmentation v2 for the custom Urdu data (training speakers only; clean originals always kept).

Operations (all on 16 kHz float32, applied in memory - original audio is never modified):
  * real background noise from the TRAIN noise pool at 0-20 dB SNR (same distribution for every
    class), SNR measured against the ACTIVE speech level (frames above the median energy), so
    silences inside a clip do not inflate the effective SNR;
  * room reverb (synthetic exponentially decaying RIR, RT60 0.2-0.8 s);
  * cheap-mic band-limiting (300-3400 Hz Butterworth band-pass);
  * clipping at several drive levels (x2, x4, x8 before hard clip);
  * dropped segments (1-3 gaps of 40-200 ms set to zero: packet loss / mic dropouts);
  * pitch shift (+-2 st) / time stretch (0.9-1.1) only when ``with_pitch=True`` (kept only if
    validation shows they help).
Gain change is deliberately NOT a model augmentation: every window is peak-normalised (shared
preprocessing contract), so a gain before normalisation is an exact no-op for the classifier. Gain
(speaker distance) is simulated in the stream simulation where Tier 1/2 see raw levels.

Levels: each dev clip (folds 1-4) gets ONE augmented copy with a per-clip rank u in [0, 1) derived
from its filename. Level L keeps the copies with u < L, so levels are nested (20 c 30 c 50 c 100 %)
and the number of copies is ~L x the rotation's training-set size, class ratio unchanged.
Copies of a validation speaker are dropped in that rotation (``copies_for_training``).
"""

from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

LEVELS = (0.0, 0.2, 0.3, 0.5, 1.0)

TRAIN_RECIPE = {"noise_p": 0.8, "snr_db": (0.0, 20.0), "reverb_p": 0.4, "band_p": 0.3, "clip_p": 0.15, "drop_p": 0.15}
NOISY_EVAL = {
    "moderate": {"noise_p": 1.0, "snr_db": (10.0, 20.0), "reverb_p": 0.3, "band_p": 0.2, "clip_p": 0.0, "drop_p": 0.0},
    "hard": {"noise_p": 1.0, "snr_db": (0.0, 10.0), "reverb_p": 0.6, "band_p": 0.5, "clip_p": 0.2, "drop_p": 0.1},
}


def stable_unit(key: str, salt: str = "aug-v2") -> float:
    """Deterministic number in [0, 1) from a string (platform independent)."""
    h = hashlib.sha256(f"{salt}:{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def stable_seed(key: str, salt: str = "aug-v2") -> int:
    return int(stable_unit(key, salt) * (2 ** 31 - 1))


def active_rms(y: np.ndarray, frame: int = 400) -> float:
    n = len(y) // frame
    if n < 3:
        return float(np.sqrt(np.mean(y ** 2) + 1e-12))
    e = np.mean(y[: n * frame].reshape(n, frame) ** 2, axis=1)
    return float(np.sqrt(np.mean(e[e >= np.median(e)]) + 1e-12))


def add_noise(y: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    if len(noise) < len(y):
        noise = np.tile(noise, int(np.ceil(len(y) / len(noise))))
    start = int(rng.integers(0, len(noise) - len(y) + 1))
    seg = noise[start:start + len(y)].astype(np.float32)
    seg_rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
    target = active_rms(y) / (10.0 ** (snr_db / 20.0))
    return (y + seg * (target / seg_rms)).astype(np.float32)


def reverb(y: np.ndarray, rng: np.random.Generator, sr: int = 16000, rt60: Optional[float] = None) -> tuple[np.ndarray, float]:
    from scipy.signal import fftconvolve

    rt60 = float(rng.uniform(0.2, 0.8)) if rt60 is None else rt60
    n = int(sr * rt60)
    t = np.arange(n) / sr
    rir = rng.standard_normal(n) * np.exp(-6.9078 * t / rt60)  # -60 dB at rt60
    rir[0] = 1.0
    rir /= np.sqrt(np.sum(rir ** 2))
    wet = fftconvolve(y, rir)[: len(y)]
    return wet.astype(np.float32), rt60


def band_limit(y: np.ndarray, sr: int = 16000, low: float = 300.0, high: float = 3400.0) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, [low, high], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def hard_clip(y: np.ndarray, drive: float) -> np.ndarray:
    peak = float(np.max(np.abs(y))) or 1.0
    return np.clip(y / peak * drive, -1.0, 1.0).astype(np.float32)


def drop_segments(y: np.ndarray, rng: np.random.Generator, sr: int = 16000) -> tuple[np.ndarray, int]:
    out = y.copy()
    k = int(rng.integers(1, 4))
    for _ in range(k):
        length = int(rng.uniform(0.04, 0.2) * sr)
        if len(out) > length:
            s = int(rng.integers(0, len(out) - length))
            out[s:s + length] = 0.0
    return out, k


def pitch_stretch(y: np.ndarray, rng: np.random.Generator, sr: int = 16000) -> tuple[np.ndarray, Dict]:
    import librosa

    steps = float(rng.choice([-1, 1]) * rng.uniform(0.3, 2.0))
    rate = float(rng.choice([rng.uniform(0.9, 0.97), rng.uniform(1.03, 1.1)]))
    out = librosa.effects.pitch_shift(y=y, sr=sr, n_steps=steps)
    out = librosa.effects.time_stretch(y=out, rate=rate)
    return out.astype(np.float32), {"semitones": round(steps, 2), "rate": round(rate, 3)}


def augment(
    y: np.ndarray,
    noise_pool: Sequence[np.ndarray],
    rng: np.random.Generator,
    recipe: Dict = TRAIN_RECIPE,
    with_pitch: bool = False,
) -> tuple[np.ndarray, Dict]:
    """Apply one random chain (reverb -> band -> noise -> clip -> drop). Returns (audio, params)."""
    params: Dict = {}
    out = np.asarray(y, dtype=np.float32).copy()
    if with_pitch:
        out, p = pitch_stretch(out, rng)
        params.update(p)
    if rng.random() < recipe["reverb_p"]:
        out, rt = reverb(out, rng)
        params["rt60_s"] = round(rt, 3)
    if rng.random() < recipe["band_p"]:
        out = band_limit(out)
        params["band_limit"] = "300-3400"
    if noise_pool and rng.random() < recipe["noise_p"]:
        idx = int(rng.integers(0, len(noise_pool)))
        snr = float(rng.uniform(*recipe["snr_db"]))
        out = add_noise(out, noise_pool[idx], snr, rng)
        params.update({"noise_index": idx, "snr_db": round(snr, 2)})
    if rng.random() < recipe["clip_p"]:
        drive = float(rng.choice([2.0, 4.0, 8.0]))
        out = hard_clip(out, drive)
        params["clip_drive"] = drive
    if rng.random() < recipe["drop_p"]:
        out, k = drop_segments(out, rng)
        params["dropped_segments"] = k
    if not params:  # never emit an unchanged "augmented" copy
        idx = int(rng.integers(0, len(noise_pool))) if noise_pool else None
        if idx is not None:
            snr = float(rng.uniform(*recipe["snr_db"]))
            out = add_noise(out, noise_pool[idx], snr, rng)
            params.update({"noise_index": idx, "snr_db": round(snr, 2)})
        else:
            out, rt = reverb(out, rng)
            params["rt60_s"] = round(rt, 3)
    if not np.all(np.isfinite(out)):
        raise ValueError("non-finite augmented audio")
    return out, params


def plan_copies(dev: pd.DataFrame) -> pd.DataFrame:
    """One planned copy per dev clip with its nested-level rank and its own seed."""
    if (dev["fold"] == 0).any():
        raise ValueError("augmentation plan must never include the frozen test fold")
    plan = dev[["filename", "path", "speaker_id", "class", "label", "fold"]].copy()
    plan["rank_u"] = [stable_unit(f) for f in plan["filename"]]
    plan["seed"] = [stable_seed(f, "copy") for f in plan["filename"]]
    plan["copy_id"] = [f"{f}__augv2" for f in plan["filename"]]
    return plan


def copies_for_training(plan: pd.DataFrame, train_folds: Sequence[int], level: float) -> pd.DataFrame:
    """Copies usable in a rotation: sources in its training folds and rank below the level."""
    return plan[plan["fold"].isin(list(train_folds)) & (plan["rank_u"] < level)]


def level_report(plan: pd.DataFrame, dev: pd.DataFrame) -> List[Dict]:
    """Class balance and copy counts per level and rotation (logged in every run)."""
    rows = []
    for val_fold in sorted(dev["fold"].unique()):
        train_folds = [f for f in sorted(dev["fold"].unique()) if f != val_fold]
        train = dev[dev["fold"].isin(train_folds)]
        for level in LEVELS:
            copies = copies_for_training(plan, train_folds, level)
            total = pd.concat([train["class"], copies["class"]]).value_counts()
            rows.append({"val_fold": int(val_fold), "level": level, "train_clean": len(train), "copies": len(copies),
                         "copies_pct_of_train": round(100 * len(copies) / len(train), 1),
                         **{f"share_{k}": round(100 * float(v) / float(total.sum()), 1) for k, v in total.items()}})
    return rows


def noisy_eval_params(filename: str, kind: str) -> int:
    """Fixed seed per (clip, noisy-set kind) so the noisy evaluation sets are reproducible."""
    return stable_seed(f"{filename}|{kind}", "noisy-eval")


if __name__ == "__main__":
    print(json.dumps({"levels": LEVELS, "train_recipe": TRAIN_RECIPE, "noisy_eval": NOISY_EVAL}, indent=2))
