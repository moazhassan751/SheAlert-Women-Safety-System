"""Seed-averaged random forest + the motion alarm rule chosen in outputs/findings.md section 22.

The class lives in its own module so joblib can reload it from anywhere (`from src.motion_ensemble import SeedAveragedForest`).
"""
from pathlib import Path

import joblib
import numpy as np

CLASSES = ["Struggle", "Forced", "Normal", "Fall"]
NORMAL = CLASSES.index("Normal")
ALARM_THRESHOLD = 0.9          # alert when P(not Normal) >= this (section 22: RF x3 seeds, 1 window, 0.9)


class SeedAveragedForest:
    """Mean of the class probabilities of several forests trained with different seeds."""

    def __init__(self, forests):
        self.forests = list(forests)
        self.classes_ = np.arange(len(CLASSES))

    def predict_proba(self, F):
        P = np.zeros((len(F), len(CLASSES)))
        for f in self.forests:
            P[:, f.classes_] += f.predict_proba(F)
        return P / len(self.forests)

    def predict(self, F):
        return self.predict_proba(F).argmax(1)


def motion_alert(proba, threshold=ALARM_THRESHOLD):
    """Motion vote for one window or an array of windows: p(not Normal) >= threshold. Returns (flag, p_not_normal, top class)."""
    P = np.atleast_2d(proba)
    p = 1.0 - P[:, NORMAL]
    return p >= threshold, p, [CLASSES[i] for i in P.argmax(1)]


def load_v2(model_dir="models/motion_rf_v2"):
    """Load the three per-seed forests saved by src/train_final_v2.py (one file each, so no file exceeds 10 MB)."""
    files = sorted(Path(model_dir).glob("forest_seed*.joblib"))
    if not files:
        raise FileNotFoundError(f"no forest_seed*.joblib in {model_dir}")
    return SeedAveragedForest([joblib.load(f) for f in files])
