import copy
import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src import augment as A
from src.balance import build_training_set
from src.splits import grouped_folds
from src.windowing import load_recordings, make_windows


@pytest.fixture(scope="module")
def data():
    cfg = load_config()
    recs = load_recordings(cfg)
    X, meta = make_windows(cfg, recs)
    return cfg, recs, X, meta


def test_resampled_to_50hz_no_nans(data):
    cfg, recs, X, meta = data
    qc = pd.read_csv(cfg["paths"]["qc_table"])
    assert (qc.nan_after == 0).all() and (qc.hz_after == 50).all()
    assert all(np.isfinite(r["x"]).all() and r["x"].shape[1] == 6 for r in recs.values())


def test_folds_no_subject_overlap(data):
    cfg, recs, X, meta = data
    folds = list(grouped_folds(meta, cfg))
    assert len(folds) == 6
    for fold, tr, te in folds:
        held = set(fold["held_out"])
        assert held.isdisjoint(set(meta.loc[tr, "subject_id"]))          # nobody in both train and test
        assert set(meta.loc[te, "subject_id"]) <= held
        assert set(tr).isdisjoint(set(te))
        assert set(meta.loc[te, "label_name"]) == {"Struggle", "Forced", "Normal"}   # every fold tests all three classes


def test_augmented_copies_never_from_test_subjects(data):
    cfg, recs, X, meta = data
    for fold, tr, te in grouped_folds(meta, cfg):
        Xtr, ytr, subjs, is_aug, rep = build_training_set(cfg, X, meta, recs, tr, seed=0, multiplier=2.0)
        assert set(fold["held_out"]).isdisjoint(set(subjs))
        assert len(Xtr) == len(tr) + is_aug.sum()


def test_rotation_is_rigid_and_small(data):
    cfg = data[0]
    rng = np.random.default_rng(0)
    x = rng.normal(size=(100, 6))
    for _ in range(200):
        R = A.rotation_matrix(rng, 15.0)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1)
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        assert ang <= 15.0 + 1e-6
    y = A.rotation(x, rng, 15.0)
    assert np.allclose(np.linalg.norm(y[:, :3], axis=1), np.linalg.norm(x[:, :3], axis=1))   # norms preserved
    assert np.allclose(np.linalg.norm(y[:, 3:], axis=1), np.linalg.norm(x[:, 3:], axis=1))


def test_same_rotation_for_both_sensors():
    rng = np.random.default_rng(1)
    x = np.zeros((10, 6)); x[:, 0] = 1; x[:, 3] = 1          # accel and gyro both along x
    y = A.rotation(x, rng, 15.0)
    assert np.allclose(y[:, :3], y[:, 3:])


def test_scaling_keeps_gravity_mean():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(100, 6)); x[:, 2] += 9.81
    y = A.scaling(x, rng, 0.9, 1.1, around_mean=True)
    assert np.allclose(y[:, :3].mean(0), x[:, :3].mean(0)) and np.allclose(y[:, 3:].mean(0), x[:, 3:].mean(0))


def test_time_warp_is_monotone_and_keeps_length():
    rng = np.random.default_rng(3)
    x = np.tile(np.arange(100.0)[:, None], (1, 6))
    for _ in range(100):
        y = A.time_warp(x, rng, 0.15, 4)
        assert y.shape == x.shape and np.all(np.diff(y[:, 0]) >= 0)    # no time reversal
        assert np.isclose(y[0, 0], 0) and np.isclose(y[-1, 0], 99)


def _imbalanced(data, n_struggle, n_forced):
    cfg, recs, X, meta = data
    kept = meta[meta.kept]
    tr = np.concatenate([kept.index[kept.label == 0].to_numpy()[:n_struggle], kept.index[kept.label == 1].to_numpy()[:n_forced]])
    return build_training_set(copy.deepcopy(cfg), X, meta, recs, tr, seed=0, multiplier=2.0)[4].set_index("cls")


def test_balance_minority_gets_most_copies(data):
    r = _imbalanced(data, n_struggle=150, n_forced=300)          # Struggle = minority, cap not binding
    assert r.loc["Struggle", "added"] > r.loc["Forced", "added"]
    assert r.loc["Struggle", "after"] == r.loc["Forced", "after"] == 600     # both topped up to majority * 2


def test_balance_cap_prevents_mass_cloning_and_reports_shortfall(data):
    cap = data[0]["balance"]["max_copies_per_window"]
    r = _imbalanced(data, n_struggle=40, n_forced=400)
    assert (r["added"] <= cap * r["before"]).all()
    assert r.loc["Struggle", "shortfall"] > 0 and r.loc["Struggle", "max_copies_used"] <= cap


def test_reproducible_with_seed(data):
    cfg, recs, X, meta = data
    _, tr, _ = next(iter(grouped_folds(meta, cfg)))
    a = build_training_set(cfg, X, meta, recs, tr, seed=7, multiplier=2.0)[0]
    b = build_training_set(cfg, X, meta, recs, tr, seed=7, multiplier=2.0)[0]
    assert np.array_equal(a, b)
