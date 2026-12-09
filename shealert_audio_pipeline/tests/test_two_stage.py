"""Experiment 3 (two-stage detector): gating, the multi-budget operating-point fit, selection, CIs, stream replay."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))


def _frame(tier1: np.ndarray) -> pd.DataFrame:
    t = np.arange(len(tier1)) * 0.5
    fidx = np.full(len(tier1), -1)
    fidx[tier1] = np.arange(int(tier1.sum()))
    return pd.DataFrame({"t_s": t, "end_s": t + 3.0, "tier1": tier1, "feat_idx": fidx})


def test_combined_frame_scores_only_windows_that_pass_tier1_and_stage1():
    from custom.two_stage import combined_frame

    fr = _frame(np.array([True, False, True, True, True, False]))  # feat_idx 0, -, 1, 2, 3, -
    p1 = np.array([0.9, 0.1, 0.5, 0.95])
    p2 = np.array([0.7, np.nan, np.nan, 0.4])  # stage 2 computed only where stage 1 passes (gate 0.8)
    out = combined_frame(fr, p1, p2, 0.8)["p_distress"].to_numpy()
    assert np.allclose(out, [0.7, np.nan, np.nan, np.nan, 0.4, np.nan], equal_nan=True)
    alone = combined_frame(fr, p1, None, None)["p_distress"].to_numpy()  # stage 1 alone: every Tier-1 window
    assert np.allclose(alone, [0.9, np.nan, 0.1, 0.5, 0.95, np.nan], equal_nan=True)
    with pytest.raises(ValueError):  # a looser gate needs stage-2 scores that were never computed
        combined_frame(fr, p1, p2, 0.05)


def test_fit_operating_points_equals_fit_operating_point_per_budget():
    from custom.stream_sim import fit_operating_point
    from custom.two_stage import fit_operating_points

    rng = np.random.default_rng(3)
    scored = []
    for _ in range(3):
        n = 240
        t = np.arange(n) * 0.5
        p = rng.uniform(size=n)
        p[rng.uniform(size=n) < 0.2] = np.nan
        starts = np.sort(rng.uniform(0, 110, 6))
        events = [{"start_s": float(s), "end_s": float(s) + 2.0, "label": 0 if i < 3 else int(rng.integers(1, 3))} for i, s in enumerate(starts)]
        scored.append((pd.DataFrame({"t_s": t, "end_s": t + 3.0, "p_distress": p}), events, n * 0.5 / 3600))
    budgets = (0.5, 50.0, 400.0)  # 0, 1 and 13 false alarms in these 6 minutes
    for dense in (False, True):
        multi = fit_operating_points(scored, budgets, dense_top=dense)
        for b in budgets:
            assert multi[b] == fit_operating_point(scored, b, dense_top=dense)


def test_gate_lets_the_declared_share_through():
    from custom.two_stage import gate_for

    p = np.random.default_rng(0).uniform(size=20000)
    for share in (0.02, 0.1, 0.3):
        assert abs(np.mean(p >= gate_for(p, share)) - share) < 1e-3


def test_choice_prefers_the_cheaper_candidate_within_one_point():
    from custom.two_stage import choose

    rows = [{"confirmer": "stage1_only", "declared_share": 0.0, "val_selection_score": 8.0},
            {"confirmer": "clip_yamnet", "declared_share": 0.1, "val_selection_score": 20.0},
            {"confirmer": "clip_concat", "declared_share": 0.05, "val_selection_score": 20.9},
            {"confirmer": "clip_concat", "declared_share": 0.02, "val_selection_score": 30.0},
            {"confirmer": "clip_concat", "declared_share": 0.2, "val_selection_score": 30.5}]
    assert choose(rows) == rows[3]  # within 1 point of 30.5: the smaller Whisper share wins
    assert choose(rows[:3]) == rows[1]  # clip_yamnet within 1 point of clip_concat: no Whisper needed


def test_clopper_pearson_matches_the_published_interval():
    from custom.two_stage import clopper_pearson

    assert clopper_pearson(28, 72) == [27.6, 51.1]  # docs/CUSTOM_URDU_PROGRESS_REPORT.md section 5.4
    assert clopper_pearson(0, 10)[0] == 0.0 and clopper_pearson(10, 10)[1] == 100.0
    assert clopper_pearson(0, 0) == [None, None]


def test_rebuilt_streams_are_identical(tmp_path):
    """The Whisper pass rebuilds the streams from their seeds; it must get the same audio and events."""
    import soundfile as sf
    from custom.two_stage import split_audio

    rng = np.random.default_rng(1)
    rows = []
    for i, label in enumerate((0, 1, 2, 2)):
        path = tmp_path / f"clip{i}.wav"
        sf.write(path, (0.3 * rng.standard_normal(16000)).astype(np.float32), 16000)
        rows.append({"path": str(path), "filename": path.name, "label": label, "fold": 4})
    clips = pd.DataFrame(rows)
    noise = [(0.05 * rng.standard_normal(16000 * 4)).astype(np.float32) for _ in range(3)]
    a = list(split_audio("val", clips, noise, minutes=(0.3, 0.3)))
    b = list(split_audio("val", clips, noise, minutes=(0.3, 0.3)))
    assert len(a) == 4 and any(len(e) for _, _, _, e in a)
    for (bed1, k1, x1, e1), (bed2, k2, x2, e2) in zip(a, b):
        assert (bed1, k1) == (bed2, k2) and e1 == e2 and np.array_equal(x1, x2)
