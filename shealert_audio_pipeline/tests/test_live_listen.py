"""demo/live_listen.py: the live alarm rule, the folded heads and the settings must match the two-stage experiment."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))


def test_live_alarm_rule_equals_alerts_from():
    from custom.stream_sim import alerts_from
    from demo.live_listen import AlarmRule

    rng = np.random.default_rng(7)
    for _ in range(200):
        m = int(rng.integers(20, 400))
        passed = rng.uniform(size=m) < rng.uniform(0.05, 0.6)
        ends = 3.0 + 0.5 * np.arange(m)
        n = int(rng.integers(1, 5)); k = int(rng.integers(1, n + 1))
        rule = AlarmRule(k, n)
        live = [float(e) for p, e in zip(passed, ends) if rule.update(p, e)]
        frame = pd.DataFrame({"end_s": ends, "p_distress": np.where(passed, 1.0, np.nan)})
        assert live == alerts_from(frame, 0.5, k, n)


def test_folded_head_equals_the_trained_ridge(tmp_path):
    from custom.heads import FastRidgePath
    from demo.live_listen import Dense

    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 12)) * rng.uniform(0.1, 5, size=12) + rng.normal(size=12)
    y = rng.integers(0, 3, size=300)
    model = FastRidgePath(x, y).model(10.0)
    w, b = model.folded_dense()
    np.savez(tmp_path / "head.npz", kernel=w, bias=b, note=np.array("test"))
    assert np.allclose(Dense(tmp_path / "head.npz").proba(x), model.predict_proba(x))


def test_settings_follow_the_validation_choice(tmp_path):
    from demo.live_listen import load_settings

    op = {"threshold": 0.8, "k": 2, "n": 3, "val_recall": 0.25, "val_fa_per_hour": 4.0}
    v = {"chosen_on_validation": "clip_concat|share_10pct", "gates": {"0.1": 0.498, "0.3": 0.34},
         "candidates": {"clip_concat|share_10pct": {"confirmer": "clip_concat", "share": 0.1},
                        "stage1_only": {"confirmer": "stage1_only", "share": None}},
         "operating_points": {"clip_concat|share_10pct": {"10": op, "5": {**op, "threshold": 1.01, "note": "budget unreachable"}},
                              "stage1_only": {"10": op}}}
    path = tmp_path / "two_stage_validation.json"
    path.write_text(json.dumps(v))
    s = load_settings(path, None, 10.0)
    assert (s["key"], s["gate"], s["threshold"], s["k"], s["n"], s["val_recall_pct"], s["unreachable"]) == \
           ("clip_concat|share_10pct", 0.498, 0.8, 2, 3, 25.0, False)
    assert load_settings(path, None, 5.0)["unreachable"]
    assert load_settings(path, "stage1_only", 10.0)["gate"] is None
    with pytest.raises(SystemExit):
        load_settings(path, "no_such_candidate", 10.0)


def test_live_smoothing_equals_stream_boost_smooth():
    from custom.stream_boost import smooth
    from demo.live_listen import Smoother

    rng = np.random.default_rng(5)
    for m in (1, 2, 3):
        p = rng.uniform(size=300)
        p[rng.uniform(size=300) < 0.2] = np.nan
        frame = pd.DataFrame({"end_s": np.arange(300) * 0.5 + 3, "p_distress": p})
        want = smooth(frame, m)["p_distress"].to_numpy()
        sm = Smoother(m)
        got = np.array([np.nan if (v := sm.update(None if np.isnan(x) else float(x))) is None else v for x in p])
        assert np.allclose(got, want, equal_nan=True)


def test_boost_judge_averages_several_mlp_files_then_the_ridge(tmp_path):
    import tensorflow as tf

    from demo.live_listen import BoostJudge

    rng = np.random.default_rng(3)
    x = rng.normal(size=(20, 5)).astype(np.float32)
    mean, scale = rng.normal(size=5), rng.uniform(0.5, 2.0, size=5)
    np.savez(tmp_path / "boost_mlp_scaler.npz", mean=mean, scale=scale)
    nets = []
    for k in range(3):
        tf.keras.utils.set_random_seed(k)
        inp = tf.keras.Input(shape=(5,))
        net = tf.keras.Model(inp, tf.keras.layers.Dense(3, activation="softmax")(inp))
        net.save(tmp_path / f"boost_mlp_seed{k}.keras")
        nets.append(net)
    w, b = rng.normal(size=(5, 3)), rng.normal(size=3)
    np.savez(tmp_path / "boost_ridge_dense.npz", kernel=w, bias=b)
    xs = (x - mean) / scale
    bag = np.mean([n.predict(xs, verbose=0) for n in nets], axis=0)
    z = x @ w + b
    ridge = np.exp(z - z.max(1, keepdims=True)); ridge /= ridge.sum(1, keepdims=True)
    assert np.allclose(BoostJudge("bag", tmp_path).proba(x), bag, atol=1e-5)
    assert np.allclose(BoostJudge("ens", tmp_path).proba(x), 0.5 * (bag + ridge), atol=1e-5)
    assert np.allclose(BoostJudge("ridge", tmp_path).proba(x), ridge, atol=1e-6)


def test_stream_settings_follow_experiment_4s_validation_choice(tmp_path):
    from demo.live_listen import load_stream_settings

    op = {"threshold": 0.7, "k": 3, "n": 4, "val_recall": 0.596, "val_fa_per_hour": 0.75}
    v = {"chosen_on_validation": "nb05+extra|a1000", "adopted": True,
         "operating_points": {"nb05+extra|a1000": {"1": op, "10": {**op, "k": 1}}, "nb05|a1000": {"1": {**op, "k": 4}}}}
    path = tmp_path / "stream_whisper_validation.json"
    path.write_text(json.dumps(v))
    s = load_stream_settings(path, 1.0)
    assert (s["key"], s["confirmer"], s["gate"], s["threshold"], s["k"], s["n"], s["val_recall_pct"], s["unreachable"]) == \
           ("stream_whisper|nb05+extra|a1000", "stream_concat", None, 0.7, 3, 4, 59.6, False)
    assert load_stream_settings(path, 10.0)["k"] == 1
    with pytest.raises(SystemExit):
        load_stream_settings(tmp_path / "missing.json", 1.0)
