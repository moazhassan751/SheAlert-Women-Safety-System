"""Tests for src/motion_aug_experiment.py that need NO motion data (synthetic recordings).

Run from shealert_motion_pipeline/:  python -m pytest -q tests/test_motion_aug.py
"""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from src import motion_aug_experiment as A
from src import motion_stream_experiment as M
from src.augment import Augmenter
from src.config import load_config
from src.windowing import make_windows

QUIET = lambda *a, **k: None


def _synthetic(seed=0):
    """Same synthetic set as tests/test_motion_stream.py, plus the parent recordings (needed for the time shift)."""
    rng = np.random.default_rng(seed)
    cfg = load_config()
    cfg["baseline"]["rf"] = dict(n_estimators=20, min_samples_leaf=2, n_jobs=1)
    cfg4 = copy.deepcopy(cfg); cfg4["classes"] = list(cfg["final_model"]["classes"])

    def rec(sid, cls, n, amp, ev=None):
        x = np.zeros((n, 6), np.float32); x[:, 1] = 9.8
        x += rng.normal(0, amp, (n, 6)).astype(np.float32)
        es, ee = ev if ev else (2.0, (n - 1) / 50 - 2.0)
        return dict(x=x, t0=0.0, ev_start=es, ev_end=ee, subject_id=sid, cls=cls, scenario=cls, trial=1)

    recs = {}
    for s in ["S01", "S02", "S03"]:
        recs[f"{s}_str"] = rec(s, "Struggle", 800, 3.0); recs[f"{s}_frc"] = rec(s, "Forced", 800, 1.5)
    recs["S03_nor"] = rec("S03", "Normal", 1200, 0.3)
    recs["S07_nor"] = rec("S07", "Normal", 1200, 0.3)
    for i in range(1, 13):
        recs[f"M{i:02d}_fall"] = rec(f"M{i:02d}", "Fall", 400, 5.0, ev=(3.0, 5.0))
    X, meta = make_windows(cfg4, recs)
    madl = pd.DataFrame(dict(subject_id=[f"M{i % 12 + 1:02d}" for i in range(240)], activity=["WAL", "STD"] * 120))
    Xadl = (np.tile([0, 9.8, 0, 0, 0, 0], (240, 100, 1)) + rng.normal(0, 0.4, (240, 100, 6))).astype(np.float32)
    ms = pd.DataFrame([dict(rec_id=f"ADL_WAL_M{i:02d}_1", subject_id=f"M{i:02d}", scenario="WAL", widx=w) for i in range(1, 13) for w in range(30)])
    Xs = (np.tile([0, 9.8, 0, 0, 0, 0], (len(ms), 100, 1)) + rng.normal(0, 0.4, (len(ms), 100, 6))).astype(np.float32)
    return cfg, cfg4, dict(recs=recs, X=X, meta=meta, Xadl=Xadl, madl=madl, Xs=Xs, ms=ms)


def test_without_augmentation_reproduces_the_stream_experiment():
    cfg, cfg4, data = _synthetic()
    t_ref, p_ref = M.run_training(cfg, cfg4, data, models=["rf"], n_seeds=2, log=QUIET)
    t, p = A.run_training(cfg, cfg4, data, ["rf_rep"], n_seeds=2, log=QUIET)
    assert A.same_stream_table(t, t_ref)
    for s in range(2):
        assert np.array_equal(p[("rf_rep", s)], p_ref[("rf", s)])


def test_augmented_forests_predict_the_same_held_out_windows():
    cfg, cfg4, data = _synthetic()
    t_ref, _ = M.run_training(cfg, cfg4, data, models=["rf"], n_seeds=1, log=QUIET)
    t, p = A.run_training(cfg, cfg4, data, ["rf_aug", "rf_augstrong"], n_seeds=1, log=QUIET)
    assert A.same_stream_table(t, t_ref)
    for name in ("rf_aug", "rf_augstrong"):
        assert p[(name, 0)].shape == (len(t), len(cfg4["classes"]))
        assert np.allclose(p[(name, 0)].sum(1), 1, atol=1e-5)
    assert not np.array_equal(p[("rf_aug", 0)], p[("rf_augstrong", 0)])


def test_copies_are_deterministic_ordered_and_new():
    cfg, cfg4, data = _synthetic()
    meta, X = data["meta"], data["X"]
    tr = meta.index[meta.kept & meta.subject_id.isin(["S01", "S02"])].to_numpy()
    ia = np.arange(10)
    std = X[tr].reshape(-1, 6).std(0)
    c1 = A.make_copies(Augmenter(cfg, data["recs"], std, seed=7), meta, tr, data["Xadl"], ia, 2)
    c2 = A.make_copies(Augmenter(cfg, data["recs"], std, seed=7), meta, tr, data["Xadl"], ia, 2)
    assert c1.shape == (2 * (len(tr) + len(ia)), 100, 6) and np.array_equal(c1, c2)
    assert not np.allclose(c1[:len(tr)], X[tr])                     # copies are changed windows, not duplicates
    assert A.make_copies(Augmenter(cfg, data["recs"], std, seed=7), meta, tr, data["Xadl"], ia, 0).shape[0] == 0


def test_window_without_parent_recording_gets_no_time_shift():
    cfg, _, data = _synthetic()
    only_shift = copy.deepcopy(cfg)
    for k, v in only_shift["augment"].items():
        if isinstance(v, dict):
            v["enabled"] = k == "time_shift"
    aug = Augmenter(only_shift, data["recs"], np.ones(6), seed=0)
    x = data["Xadl"][0]
    assert np.array_equal(A.augment_copy(aug, x=x), x.astype(np.float32))


def test_strong_settings_only_change_the_augment_block():
    cfg = load_config()
    acfg = A.augment_cfgs(cfg)
    assert acfg["config"] is cfg
    s = acfg["strong"]
    assert s["augment"]["window_slice"]["enabled"] and s["augment"]["scaling"]["low"] == 0.8
    assert {k: v for k, v in s.items() if k != "augment"} == {k: v for k, v in cfg.items() if k != "augment"}
    assert cfg["augment"]["window_slice"]["enabled"] is False        # the original settings are not modified


def test_pool_summary_and_analysis(tmp_path):
    cfg, cfg4, data = _synthetic()
    t, p_old = M.run_training(cfg, cfg4, data, models=["rf"], n_seeds=1, log=QUIET)
    _, p_new = A.run_training(cfg, cfg4, data, ["rf_aug"], n_seeds=1, log=QUIET)
    A.save_aug(tmp_path, p_new)
    assert set(A.load_aug(tmp_path)) == {("rf_aug", 0)}
    probs = dict(p_old); probs.update(A.load_aug(tmp_path))
    _, agg, *_ = M.analyse(t, probs, cfg4["classes"], 1.0, tmp_path, log=QUIET)
    pools = A.pool_summary(agg)
    assert {"A. section 22 pool (no augmentation)", "B. section 22 pool + augmented models", "C. augmented models only",
            "D. forest, no augmentation", "E. forest, augmented"} <= set(pools["pool"])
    assert set(pools.budget) == set(A.POOL_BUDGETS)
    a = pools[pools["pool"].str.startswith("A.")]
    assert all(m == "rf" for r in a.chosen_models for m in json.loads(r))


def test_lstm_augmented_synthetic():
    pytest.importorskip("tensorflow")
    cfg, cfg4, data = _synthetic()
    t, p = A.run_training(cfg, cfg4, data, ["lstm_aug"], n_seeds=1, epochs=1, log=QUIET)
    assert p[("lstm_aug", 0)].shape == (len(t), len(cfg4["classes"]))


def test_paired_check_matches_nested_rates_and_is_zero_against_itself(tmp_path):
    cfg, cfg4, data = _synthetic()
    t, probs = M.run_training(cfg, cfg4, data, models=["rf"], n_seeds=2, log=QUIET)
    _, p_new = A.run_training(cfg, cfg4, data, ["rf_aug"], n_seeds=2, log=QUIET)
    probs.update(p_new)
    nid = cfg4["classes"].index("Normal")
    _, agg, *_ = M.analyse(t, probs, cfg4["classes"], 1.0, tmp_path, log=QUIET)
    pools = A.pools_of(agg.model.unique())
    pool = pools["D. forest, no augmentation"]
    picks, nested = M.nested_select(agg[agg.model.isin(pool)], budgets=[20.0])
    rec = A.per_recording(t, probs, nid, {r["held_out_fold"]: tuple(r[c] for c in M.KEY) for r in picks.to_dict("records")})
    n = nested.iloc[0]
    assert rec[rec.kind == "threat"].det.mean() == pytest.approx(n.threat_recall)
    assert rec[rec.kind == "fall"].det.mean() == pytest.approx(n.fall_recall)
    ev = rec[rec.kind.isin(["normal_own", "adl"])]
    assert ev.alarms.sum() / ev.hours.sum() == pytest.approx(n.fa_per_h_everyday)
    same = A.paired_difference(t, probs, nid, agg, pool, pool, 20.0, n_boot=200)
    assert same["threat_diff"] == 0 and same["fall_diff"] == 0 and same["fa_per_h_diff"] == 0
    assert same["threat_diff_ci95"] == [0.0, 0.0]
    both = A.paired_difference(t, probs, nid, agg, pool, pools["E. forest, augmented"], 20.0, n_boot=200)
    assert both["threat_recs"] == int((rec.kind == "threat").sum()) and sum(both["persons_better_same_worse"]) == rec[rec.kind == "threat"].fold.nunique()
