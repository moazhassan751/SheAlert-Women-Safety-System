"""Scream check (analysis/scream_check.py): the k-of-n rule and the fixed 50/50 split."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import scream_check as sc  # noqa: E402


def test_kofn_level_one_of_one_is_the_highest_window():
    assert sc.kofn_level(np.array([0.1, 0.7, 0.3]), 1, 1) == 0.7


def test_kofn_level_needs_k_windows_inside_n():
    s = np.array([0.9, 0.0, 0.0, 0.0, 0.8])          # two high windows, four apart
    assert sc.kofn_level(s, 2, 4) == 0.0               # never 2 of 4 together
    assert sc.kofn_level(np.array([0.9, 0.0, 0.0, 0.8]), 2, 4) == 0.8
    assert sc.kofn_level(np.array([0.9, 0.6, 0.95]), 2, 2) == 0.6
    assert sc.kofn_level(np.array([0.5]), 2, 3) == 0.0  # shorter than k: never fires


def test_kofn_level_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = rng.random(rng.integers(1, 15))
        for k, n in sc.GRID_KN:
            for t in (0.2, 0.5, 0.8):
                brute = any(np.sum(s[max(0, i - n + 1): i + 1] >= t) >= k for i in range(len(s)))
                assert brute == (sc.kofn_level(s, k, n) >= t)


def test_half_split_is_fixed_and_balanced():
    keys = [f"g{i}" for i in range(2000)]
    halves = [sc.half_of(k) for k in keys]
    assert halves == [sc.half_of(k) for k in keys]
    assert 0.45 < np.mean(halves) < 0.55


def test_rates_use_the_clean_condition_and_family_average():
    per = pd.DataFrame({"half": 0, "cond": ["clean", "clean", "clean", "pocket", "clean"],
                        "family": ["scream", "scream", "laughter", "scream", "own Urdu talk"],
                        "level_1of1": [0.9, 0.2, 0.6, 0.9, 0.1]})
    r = sc.rates(per, 0, 1, 1, 0.5)
    assert r["recall"] == 0.5                     # the pocket copy does not count
    assert r["laughter"] == 1.0 and r["own_talk"] == 0.0
    assert r["neg_avg"] == 0.5                    # (laughter 1.0 + own talk 0.0) / 2 families
