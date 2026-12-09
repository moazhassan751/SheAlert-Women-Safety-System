"""Experiment 5 (custom/stream_boost.py): smoothing, voice augmentation, selection rule."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))


def test_smoothing_is_the_mean_of_the_last_m_windows_and_keeps_silence_silent():
    from custom.stream_boost import smooth

    p = np.array([0.9, np.nan, 0.6, 0.3, 0.0, 1.0])
    f = pd.DataFrame({"t_s": np.arange(6) * 0.5, "end_s": np.arange(6) * 0.5 + 3, "p_distress": p})
    assert smooth(f, 1) is f
    got = smooth(f, 2)["p_distress"].to_numpy()
    want = np.array([0.45, np.nan, 0.3, 0.45, 0.15, 0.5])
    assert np.allclose(got, want, equal_nan=True)
    got3 = smooth(f, 3)["p_distress"].to_numpy()
    assert np.isclose(got3[3], (0.0 + 0.6 + 0.3) / 3) and np.isnan(got3[1])


def test_voice_augmentation_raises_pitch_and_shortens():
    import librosa

    from custom.stream_boost import voice_augment

    sr = 16000
    t = np.arange(int(1.5 * sr)) / sr
    y = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    out = voice_augment(y, np.random.default_rng(3))
    assert len(out) <= len(y) + 1
    f0_in = np.median(librosa.yin(y, fmin=80, fmax=800, sr=sr))
    f0_out = np.median(librosa.yin(out, fmin=80, fmax=800, sr=sr))
    assert f0_out > f0_in * 1.02


def test_choice_prefers_simpler_candidates_within_one_point():
    from custom.stream_boost import choose

    base = {"alpha": None, "epochs": None}
    rows = [{**base, "data": "nb05+extra+hard", "head": "ens", "epochs": 10, "smooth": 2, "val_selection_score": 72.0},
            {**base, "data": "nb05+extra", "head": "mlp", "epochs": 20, "smooth": 1, "val_selection_score": 71.3},
            {**base, "data": "nb05+extra", "head": "mlp", "epochs": 10, "smooth": 1, "val_selection_score": 71.2},
            {**base, "data": "nb05+extra", "head": "ridge", "alpha": 1000.0, "smooth": 1, "val_selection_score": 68.75}]
    assert choose(rows) == rows[2]
    assert choose([rows[0], rows[3]]) == rows[0]
