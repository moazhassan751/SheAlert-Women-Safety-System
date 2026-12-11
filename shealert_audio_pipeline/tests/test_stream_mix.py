"""Experiment 6 (custom/stream_mix.py): lean Ridge, hard-example weights, mixed augmentation, selection rule."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))


def test_lean_ridge_equals_fast_ridge_path():
    from custom.heads import FastRidgePath, class_balanced_weights
    from custom.stream_mix import lean_ridge

    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 12)).astype(np.float32) * rng.uniform(0.5, 3, 12).astype(np.float32) + 2.0
    x[:, 3] = 1.0  # a constant column (scale 1)
    y = rng.integers(0, 3, 300)
    w = class_balanced_weights(y) * rng.uniform(0.5, 2.0, 300)
    ref, got = FastRidgePath(x, y, w), lean_ridge(x, y, w, chunk=37)
    for a in (0.1, 10.0, 1000.0):
        assert np.allclose(ref.model(a).decision(x), got.model(a).decision(x), atol=1e-8)


def test_hard_example_weights_upweight_the_confusing_windows():
    from custom.stream_mix import hard_example_weights

    y = np.array([0] * 10 + [2] * 10)
    p = np.concatenate([np.linspace(0.05, 0.95, 10), np.linspace(0.0, 0.9, 10)])
    w = hard_example_weights(y, p, np.ones(20), top=0.1, neg=3.0, pos=2.0)
    assert np.isclose(w.mean(), 1.0)
    assert w[19] == w.max() and np.isclose(w[19] / w[10], 3.0)  # most Distress-like Normal window: x3
    assert np.isclose(w[0] / w[5], 2.0)  # least Distress-like Distress window: x2
    assert np.allclose(w[1:10], w[1]) and np.allclose(w[10:19], w[10])


def test_mix_augment_and_stream_are_sane():
    from custom.stream_mix import mix_augment

    sr = 16000
    t = np.arange(int(1.5 * sr)) / sr
    y = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    for seed in range(6):
        out = mix_augment(y, np.random.default_rng(seed))
        assert out.dtype == np.float32 and np.all(np.isfinite(out)) and 0.7 * len(y) < len(out) < 1.5 * len(y)


def test_build_mix_stream_events_fit_and_keep_labels(tmp_path):
    import soundfile as sf

    from custom.stream_mix import build_mix_stream

    sr = 16000
    rows = []
    for i, lab in enumerate((0, 1, 2)):
        p = tmp_path / f"c{i}.wav"
        sf.write(p, (0.3 * np.sin(2 * np.pi * (200 + 50 * i) * np.arange(sr * 2) / sr)).astype(np.float32), sr)
        rows.append({"path": str(p), "label": lab, "filename": p.name})
    noise = [np.random.default_rng(1).normal(size=3 * sr).astype(np.float32) * 0.01]
    audio, events = build_mix_stream(pd.DataFrame(rows), noise, 0.5, np.random.default_rng(2), -30.0)
    assert len(audio) == int(0.5 * 60 * sr) and np.all(np.isfinite(audio))
    assert events and all(0 <= e["start_s"] < e["end_s"] <= 30.0 for e in events)
    assert {e["label"] for e in events} <= {0, 1, 2}
    gaps = [b["start_s"] - a["end_s"] for a, b in zip(events, events[1:])]
    assert all(1.99 <= g <= 9.01 for g in gaps)


def test_candidate_keys():
    from custom.stream_mix import CHECK_KEY, key_of

    assert key_of("base|plain", "ridge", 1000.0, None, 3) == CHECK_KEY
    assert key_of("base+mix|hnm", "bag", None, 20, 1) == "base+mix|hnm|bag|e20|m1"
    assert key_of("base|hnm", "ens", 300.0, 10, 2) == "base|hnm|ens|a300|e10|m2"


def test_choice_prefers_simpler_candidates_within_one_point():
    from custom.stream_mix import choose

    def r(data, weights, head, smooth, score, alpha=None, epochs=None):
        return {"data": data, "weights": weights, "head": head, "smooth": smooth, "alpha": alpha, "epochs": epochs,
                "val_selection_score": score}

    rows = [r("base+mix", "hnm", "ens", 3, 75.0, 300.0, 20), r("base+mix", "plain", "bag", 1, 74.2, epochs=10),
            r("base+mix", "plain", "ridge", 2, 74.1, alpha=1000.0), r("base", "hnm", "ens", 1, 73.0, 300.0, 10)]
    assert choose(rows) == rows[2]
    assert choose([rows[0], rows[3]]) == rows[0]
