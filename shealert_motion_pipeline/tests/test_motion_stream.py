"""Tests for src/motion_stream_experiment.py that need NO motion data (synthetic recordings).

Run from shealert_motion_pipeline/:  python -m pytest -q tests/test_motion_stream.py
"""
import copy

import numpy as np
import pandas as pd
import pytest

from src import motion_stream_experiment as M
from src.config import load_config
from src.windowing import make_windows


# ------------------------------------------------------------------ alarm logic
def test_trailing_mean():
    P = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    S = M.trailing_mean(P, 3)
    assert np.allclose(S[0], [1, 0]) and np.allclose(S[1], [0.5, 0.5])
    assert np.allclose(S[2], [1 / 3, 2 / 3]) and np.allclose(S[3], [1 / 3, 2 / 3])
    assert M.trailing_mean(P, 1) is P


def test_alarm_times_k_of_m_and_refractory():
    hit = np.array([1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1], bool)
    assert M.alarm_times(hit, 1, 1, 1).tolist() == [0, 2, 3, 4, 5, 13, 14]
    assert M.alarm_times(hit, 2, 3, 1).tolist() == [2, 3, 4, 5, 6, 14]
    assert M.alarm_times(hit, 3, 3, 1).tolist() == [4, 5]
    assert M.alarm_times(hit, 1, 1, 10).tolist() == [0, 13]        # refractory 10 steps
    assert M.alarm_times(np.zeros(5, bool), 1, 1, 10).size == 0


def test_alert_hits():
    P = np.array([[0.3, 0.3, 0.4, 0.0], [0.1, 0.1, 0.8, 0.0], [0.45, 0.0, 0.35, 0.2], [0.35, 0.0, 0.35, 0.3]])
    assert M.alert_hits(P, 2, "argmax").tolist() == [False, False, True, True]
    assert M.alert_hits(P, 2, "0.62").tolist() == [False, False, True, True]
    assert M.alert_hits(P, 2, "0.5").tolist() == [True, False, True, True]


def _toy_table():
    # 2 folds; per fold one threat recording, one fall, one everyday recording of 3600 windows (1 h at 1 s)
    rows, P = [], []
    for f in ["S01", "S02"]:
        for rid, kind, pr in [(f"{f}_thr", "threat", [0.9, 0, 0.1, 0]), (f"{f}_fall", "fall", [0, 0, 0.1, 0.9])]:
            for i in range(5):
                rows.append(dict(fold=f, rec_id=rid, subject_id=f, kind=kind, widx=i, label=0, in_te=True)); P.append(pr)
        for i in range(3600):   # one false-alarm burst of 3 windows at 100-102
            rows.append(dict(fold=f, rec_id=f"{f}_adl", subject_id="M01", kind="adl", widx=i, label=2, in_te=False))
            P.append([0.7, 0, 0.3, 0] if 100 <= i <= 102 else [0.05, 0, 0.95, 0])
    return pd.DataFrame(rows), np.array(P, float)


def test_event_counts_and_pooled():
    table, P = _toy_table()
    c = M.event_counts(M.stream_groups(table), P, nid=2, stride_s=1.0, smooths=[1], rules=[(1, 1), (3, 3)], thresholds=["argmax"])
    one = c[(c.k == 1)].sum(numeric_only=True)
    assert one.threat_n == 2 and one.threat_det == 2 and one.fall_det == 2
    assert one.adl_alarms == 2 and abs(one.adl_h - 2.0) < 1e-9            # burst -> 1 alarm per fold (refractory)
    p = M.pooled(c[c.k == 1])
    assert p["threat_recall"] == 1 and p["fa_per_h_everyday"] == pytest.approx(1.0)
    assert M.pooled(c[c.k == 3])["fa_per_h_everyday"] == pytest.approx(1.0)  # 3 windows in a row still fire once


def test_nested_select_never_uses_the_held_out_fold():
    # setting A is best on fold S01 only, B on all other folds: when S01 is held out B must be chosen
    rows = []
    for f in ["S01", "S02", "S03"]:
        for name, det in [("A", 10 if f == "S01" else 0), ("B", 6)]:
            rows.append(dict(fold=f, model=name, smooth=1, k=1, m=1, thr="argmax", threat_n=10, threat_det=det, fall_n=10, fall_det=det,
                             normal_h=1.0, normal_alarms=0, adl_h=1.0, adl_alarms=0, lat_sum=0, lat_n=0))
    picks, summary = M.nested_select(pd.DataFrame(rows), budgets=[60.0])
    assert picks.set_index("held_out_fold").loc["S01", "model"] == "B"
    assert (picks.model == "B").all()
    assert summary.threat_recall.iloc[0] == pytest.approx(18 / 30)


def test_budget_respected_when_feasible():
    rows = []
    for f in ["S01", "S02"]:
        rows.append(dict(fold=f, model="loud", smooth=1, k=1, m=1, thr="argmax", threat_n=10, threat_det=10, fall_n=10, fall_det=10,
                         normal_h=1.0, normal_alarms=100, adl_h=1.0, adl_alarms=100, lat_sum=0, lat_n=0))
        rows.append(dict(fold=f, model="quiet", smooth=3, k=3, m=3, thr="0.9", threat_n=10, threat_det=6, fall_n=10, fall_det=6,
                         normal_h=1.0, normal_alarms=1, adl_h=1.0, adl_alarms=1, lat_sum=0, lat_n=0))
    key, _ = M.choose(pd.DataFrame(rows), 6.0)
    assert key[0] == "quiet"
    key, _ = M.choose(pd.DataFrame(rows), 1000.0)
    assert key[0] == "loud"
    key, _ = M.choose(pd.DataFrame(rows), 0.1)      # nothing meets the budget: the quietest setting, not the best recall
    assert key[0] == "quiet"


# ------------------------------------------------------------------ end to end on synthetic recordings
def _synthetic(seed=0):
    rng = np.random.default_rng(seed)
    cfg = load_config()
    cfg4 = copy.deepcopy(cfg); cfg4["classes"] = list(cfg["final_model"]["classes"])
    cfg4["baseline"]["rf"] = dict(n_estimators=20, min_samples_leaf=2, n_jobs=1)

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
    return cfg, cfg4, dict(X=X, meta=meta, Xadl=Xadl, madl=madl, Xs=Xs, ms=ms)


def test_end_to_end_rf_synthetic(tmp_path):
    cfg, cfg4, data = _synthetic()
    table, probs = M.run_training(cfg, cfg4, data, models=["rf"], n_seeds=1, log=lambda *_: None)
    assert set(table.kind) == {"threat", "normal_own", "fall", "adl"}
    assert len(table) == len(probs[("rf", 0)])
    assert np.allclose(probs[("rf", 0)].sum(1), 1, atol=1e-5)
    for f, g in table.groupby("fold"):                       # nobody held out in a fold is the fold's training person
        assert f in set(g.subject_id)
    sizes = M.save_oof(tmp_path, table, probs)
    t2, p2 = M.load_oof(tmp_path)
    assert len(t2) == len(table) and np.allclose(p2[("rf", 0)], probs[("rf", 0)], atol=1e-3) and sum(sizes.values()) < 10
    wres, agg, picks, nested, rec = M.analyse(t2, p2, cfg4["classes"], 1.0, tmp_path, log=lambda *_: None)
    assert set(nested.budget) == set(M.BUDGETS) and len(rec["budgets"]) == len(M.BUDGETS)
    assert (tmp_path / "motion_stream_recommendation.json").exists()
    assert wres.binary_macro_f1.mean() > 0.8                 # easy synthetic data must be learnable


def test_end_to_end_nn_synthetic(tmp_path):
    pytest.importorskip("tensorflow")
    cfg, cfg4, data = _synthetic()
    table, probs = M.run_training(cfg, cfg4, data, models=["rf", "cnn", "lstm"], n_seeds=1, epochs=1, log=lambda *_: None)
    assert {m for m, _ in probs} == {"rf", "cnn", "lstm"}
    wres, *_ = M.analyse(table, probs, cfg4["classes"], 1.0, tmp_path, log=lambda *_: None)
    assert {"cnn+lstm", "rf+cnn+lstm"} <= set(wres.model)


# ------------------------------------------------------------------ motion_rf_v2 (seed-averaged forest + alarm rule)
def test_motion_alert_rule():
    from src.motion_ensemble import motion_alert
    flag, p, top = motion_alert(np.array([[0.05, 0.03, 0.92, 0.0], [0.5, 0.2, 0.3, 0.0], [0.0, 0.0, 0.05, 0.95]]))
    assert flag.tolist() == [False, False, True] and top == ["Normal", "Struggle", "Fall"]
    assert p[2] == pytest.approx(0.95)


def test_seed_average_is_the_mean():
    from sklearn.ensemble import RandomForestClassifier
    from src.motion_ensemble import SeedAveragedForest
    rng = np.random.default_rng(0)
    F, y = rng.normal(size=(200, 5)), rng.integers(0, 4, 200)
    fs = [RandomForestClassifier(n_estimators=10, random_state=s).fit(F, y) for s in range(3)]
    m = SeedAveragedForest(fs)
    assert np.allclose(m.predict_proba(F), np.mean([f.predict_proba(F) for f in fs], 0))
    assert m.predict_proba(F).shape == (200, 4) and np.allclose(m.predict_proba(F).sum(1), 1)


def test_saved_v2_model_loads_and_files_are_small():
    from pathlib import Path
    from src.baseline import window_features
    from src.motion_ensemble import load_v2, motion_alert
    d = Path(__file__).resolve().parents[1] / "models" / "motion_rf_v2"
    if not d.exists():
        pytest.skip("models/motion_rf_v2 not present (python -m src.train_final_v2)")
    assert all(f.stat().st_size < 10e6 for f in d.glob("*.joblib"))
    m = load_v2(d)
    rng = np.random.default_rng(1)
    still = np.tile([0, 9.8, 0, 0, 0, 0], (4, 100, 1)) + rng.normal(0, 0.05, (4, 100, 6))
    P = m.predict_proba(window_features(still.astype(np.float32), kind="invariant"))
    assert P.shape == (4, 4) and np.allclose(P.sum(1), 1)
    assert not motion_alert(P)[0].any()                 # a phone lying still must not vote "threat"


def test_ae_scores_to_probs():
    P = M.ae_scores_to_probs(np.array([0.5, 2.0, 100.0]), np.arange(1, 101) / 100, 4, 2)
    assert np.allclose(P.sum(1), 1) and P[0, 2] == pytest.approx(0.5) and P[2, 2] == pytest.approx(0.0)
    assert M.alert_hits(P, 2, "0.99").tolist() == [False, True, True]


def test_end_to_end_autoencoder_synthetic(tmp_path):
    pytest.importorskip("tensorflow")
    cfg, cfg4, data = _synthetic()
    table, probs = M.run_training(cfg, cfg4, data, models=["ae"], n_seeds=1, epochs=1, log=lambda *_: None)
    P = probs[("ae", 0)]
    assert P.shape == (len(table), 4) and np.allclose(P.sum(1), 1, atol=1e-5) and (P >= 0).all()
    M.analyse(table, probs, cfg4["classes"], 1.0, tmp_path, log=lambda *_: None)
