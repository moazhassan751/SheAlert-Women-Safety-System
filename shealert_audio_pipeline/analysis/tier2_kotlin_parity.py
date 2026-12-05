"""Tier 2 parity: cascade/tier2_rules.py vs the Android Kotlin Tier 2 on the same WAV windows.

No JVM is assumed, so the Kotlin is checked through a line-for-line Python transcription of
android_handover/kotlin/AudioCascadeManager.kt (``kotlin_new_*``). The pre-fix Kotlin algorithm
(``kotlin_old_*``) is kept to quantify how far the old phone gate diverged.
LIMIT: this proves the algorithm, not the compiled app; float/JIT details on a phone are untested.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from cascade.tier2_rules import Tier2RuleFilter  # noqa: E402
from custom.preprocessing import load_audio, make_window  # noqa: E402

RMS_T, PITCH_T, ZCR_T = 1500.0, 300.0, 0.30


# ---- transcription of the NEW Kotlin (AudioCascadeManager.kt after the fix) -------------------
def kotlin_new_rms(s: np.ndarray) -> float:
    return float(np.sqrt(np.sum(s.astype(np.float64) ** 2) / len(s)) * 32768.0) if len(s) else 0.0


def kotlin_new_zcr(s: np.ndarray) -> float:
    if len(s) < 2:
        return 0.0
    pos = s >= 0.0
    return float(np.count_nonzero(pos[1:] != pos[:-1]) / (2.0 * (len(s) - 1)))


def kotlin_new_pitch(s: np.ndarray, sr: int = 16000) -> float:
    if len(s) < 256:
        return 0.0
    frame_len = min(len(s), 1024)
    best_start = 0
    if len(s) > frame_len:
        hop = frame_len // 2
        best_energy = -1.0
        for h in range((len(s) - frame_len) // hop + 1):
            start = h * hop
            energy = float(np.sum(s[start:start + frame_len].astype(np.float64) ** 2))
            if energy > best_energy:
                best_energy, best_start = energy, start
    seg = s[best_start:best_start + frame_len].astype(np.float64)
    i = np.arange(frame_len)
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * i / (frame_len - 1))
    frame = (seg - seg.mean()) * w
    min_lag, max_lag = int(sr / 1200.0), int(sr / 80.0)
    lag_count = min(max_lag + 2, frame_len)
    acorr = np.array([np.dot(frame[: frame_len - lag], frame[lag:]) for lag in range(lag_count)])
    if acorr[0] <= 1e-9:
        return 0.0
    best_lag, best_val = -1, -1.0
    for lag in range(min_lag, min(max_lag, lag_count - 1)):
        c, prev, nxt = acorr[lag] / acorr[0], acorr[lag - 1] / acorr[0], acorr[lag + 1] / acorr[0]
        if c > prev and c > nxt and c > 0.30 and c > best_val:
            best_val, best_lag = c, lag
    return float(sr / best_lag) if best_lag > 0 else 0.0


# ---- transcription of the OLD Kotlin (before the fix) -----------------------------------------
def kotlin_old_zcr(s):
    pos = s >= 0
    return float(np.count_nonzero(pos[1:] != pos[:-1]) / (len(s) - 1))


def kotlin_old_pitch(s, sr=16000):
    n = min(8000, len(s)); st = (len(s) - n) // 2; seg = s[st:st + n].astype(np.float32)
    best_lag, best = -1, 0.0
    for lag in range(sr // 600, sr // 50 + 1):
        c = float(np.dot(seg[: n - lag], seg[lag:]))
        if c > best:
            best, best_lag = c, lag
    return float(sr / best_lag) if best_lag > 0 else 0.0


def decide(rms, pitch, zcr, strict=True):
    if strict:
        return int(rms > RMS_T) + int(pitch > PITCH_T) + int(zcr > ZCR_T) >= 2
    return int(rms >= RMS_T) + int(pitch >= PITCH_T) + int(zcr >= ZCR_T) >= 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, default=PIPELINE_ROOT.parent / "audio data set fyp" / "custom dataset" / "dataset_fyp")
    ap.add_argument("--noise-dir", type=Path, default=PIPELINE_ROOT.parent / "audio data set fyp" / "ESC-50" / "audio")
    ap.add_argument("--n-speech", type=int, default=120)
    ap.add_argument("--n-noise", type=int, default=60)
    ap.add_argument("--output", type=Path, default=PIPELINE_ROOT / "output" / "tier2_parity" / "tier2_parity.json")
    args = ap.parse_args()

    splits = pd.read_csv(args.custom_root / "dataset_splits.csv")
    splits = splits[splits["fold"] != 0]  # never touch the frozen test fold for checks
    speech = splits.groupby("class", group_keys=False).apply(lambda d: d.sample(min(len(d), args.n_speech // 3), random_state=7))
    paths = [(args.custom_root.joinpath(*fp.split(chr(92))[2:]), "speech_" + c) for fp, c in zip(speech.filepath, speech["class"])]
    paths += [(p, "noise") for p in sorted(args.noise_dir.glob("*.wav"))[: args.n_noise]]

    ref = Tier2RuleFilter()
    rows = []
    for path, kind in paths:
        raw = load_audio(path)
        for scale_name, scale in (("as_recorded", 1.0), ("quiet_x0.1", 0.1)):
            win = make_window(raw, pad="zero", normalise=False) * scale  # Tier 2 sees the raw (un-normalised) window
            r = ref.evaluate(win.astype(np.float32))
            kn = (kotlin_new_rms(win), kotlin_new_pitch(win), kotlin_new_zcr(win))
            ko = (kotlin_new_rms(win), kotlin_old_pitch(win), kotlin_old_zcr(win))
            rows.append({
                "file": path.name, "kind": kind, "scale": scale_name,
                "py_pass": r.passed, "kt_new_pass": decide(*kn, strict=True), "kt_old_pass": decide(*ko, strict=False),
                "py_pitch": r.pitch_hz, "kt_new_pitch": kn[1], "kt_old_pitch": ko[1],
                "py_zcr": r.zcr_value, "kt_new_zcr": kn[2], "kt_old_zcr": ko[2], "py_rms": r.rms_value, "kt_rms": kn[0],
            })
    df = pd.DataFrame(rows)
    out = {
        "windows": len(df),
        "new_kotlin_decision_agreement_pct": round(100 * float((df.py_pass == df.kt_new_pass).mean()), 2),
        "new_kotlin_max_abs_pitch_diff_hz": round(float((df.py_pitch - df.kt_new_pitch).abs().max()), 4),
        "new_kotlin_max_abs_zcr_diff": float((df.py_zcr - df.kt_new_zcr).abs().max()),
        "new_kotlin_max_rel_rms_diff": float(((df.py_rms - df.kt_rms).abs() / df.py_rms.clip(lower=1e-9)).max()),
        "old_kotlin_decision_agreement_pct": round(100 * float((df.py_pass == df.kt_old_pass).mean()), 2),
        "pass_rate_pct": {k: {"python": round(100 * float(d.py_pass.mean()), 1), "old_kotlin": round(100 * float(d.kt_old_pass.mean()), 1)}
                          for k, d in df.groupby("kind")},
        "limit": "Python transcription of the Kotlin, not the compiled app; on-device behaviour is untested.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    df.to_csv(args.output.with_suffix(".csv"), index=False)
    print(json.dumps(out, indent=2))
    return 0 if out["new_kotlin_decision_agreement_pct"] == 100.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
