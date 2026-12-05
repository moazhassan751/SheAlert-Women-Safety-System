"""Step 4: label-preserving augmentations for 2 s x 6-channel windows (ax,ay,az,gx,gy,gz).

All random draws come from a numpy Generator passed in (fixed seed => reproducible).
Deliberately NOT implemented: axis flips/mirroring, large rotations (> max_deg), time reversal.

Physical-meaning notes
- rotation: one random rotation (<= max_deg) applied to the accel triple AND the gyro triple (same matrix).
- scaling / magnitude warping: applied around the window mean (x' = m + (x-m)*f) so the gravity component of
  the accelerometer is not rescaled (|g| stays 9.81 m/s^2); accel and gyro get independent factors.
"""
import numpy as np
from scipy.interpolate import CubicSpline

ACC, GYR = slice(0, 3), slice(3, 6)


def jitter(x, rng, sigma_frac, ch_std):
    return x + rng.normal(0.0, 1.0, x.shape) * (sigma_frac * ch_std)


def scaling(x, rng, low, high, around_mean=True):
    out = x.copy()
    for sl in (ACC, GYR):
        f = rng.uniform(low, high)
        m = x[:, sl].mean(0, keepdims=True) if around_mean else 0.0
        out[:, sl] = m + (x[:, sl] - m) * f
    return out


def rotation_matrix(rng, max_deg):
    axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
    ang = np.deg2rad(rng.uniform(-max_deg, max_deg))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)   # Rodrigues


def rotation(x, rng, max_deg):
    R = rotation_matrix(rng, max_deg)
    out = x.copy()
    out[:, ACC] = x[:, ACC] @ R.T
    out[:, GYR] = x[:, GYR] @ R.T
    return out


def _smooth_curve(n, rng, sigma, knots):
    xs = np.linspace(0, n - 1, knots + 2)
    ys = rng.normal(1.0, sigma, knots + 2)
    return CubicSpline(xs, ys)(np.arange(n))


def time_warp(x, rng, sigma, knots):
    n = len(x)
    speed = np.clip(_smooth_curve(n, rng, sigma, knots), 0.3, None)
    tau = np.cumsum(speed); tau = (tau - tau[0]) / (tau[-1] - tau[0]) * (n - 1)   # monotone map [0, n-1] -> [0, n-1]
    grid = np.arange(n)
    return np.stack([np.interp(tau, grid, x[:, c]) for c in range(x.shape[1])], axis=1)


def magnitude_warp(x, rng, sigma, knots, around_mean=True):
    out = x.copy()
    for sl in (ACC, GYR):
        curve = _smooth_curve(len(x), rng, sigma, knots)[:, None]
        m = x[:, sl].mean(0, keepdims=True) if around_mean else 0.0
        out[:, sl] = m + (x[:, sl] - m) * curve
    return out


def window_slice(x, rng, min_ratio):
    n = len(x)
    L = int(rng.uniform(min_ratio, 1.0) * n)
    s = rng.integers(0, n - L + 1)
    seg = x[s:s + L]
    src = np.linspace(0, L - 1, n)
    return np.stack([np.interp(src, np.arange(L), seg[:, c]) for c in range(x.shape[1])], axis=1)


class Augmenter:
    """Creates augmented copies of windows. `recs` gives access to the parent recording for time-shift."""

    def __init__(self, cfg, recs, ch_std, seed):
        self.cfg, self.recs, self.ch_std = cfg["augment"], recs, ch_std
        self.size = cfg["windowing"]["size"]
        self.hz = cfg["preprocess"]["target_hz"]
        self.min_ef = cfg["windowing"]["min_event_fraction"]
        self.rng = np.random.default_rng(seed)

    def _shift(self, rec_id, start):
        from .windowing import event_fraction
        r, a = self.recs[rec_id], self.cfg["time_shift"]
        for _ in range(10):
            s = start + int(self.rng.integers(-a["max_samples"], a["max_samples"] + 1))
            if 0 <= s <= len(r["x"]) - self.size and \
               event_fraction(r["t0"], s, self.size, self.hz, r["ev_start"], r["ev_end"]) >= self.min_ef:
                return r["x"][s:s + self.size].astype(np.float64), s - start
        return r["x"][start:start + self.size].astype(np.float64), 0

    def make(self, rec_id, start, force=None):
        """One augmented copy of window (rec_id, start). Returns (window float32, list of applied transform names)."""
        c, rng, p = self.cfg, self.rng, self.cfg["p_each"]
        x, applied = self.recs[rec_id]["x"][start:start + self.size].astype(np.float64), []

        def use(k):
            if not c[k]["enabled"]:
                return False
            return (k in force) if force is not None else bool(rng.random() < p)

        if use("time_shift"):
            x, _ = self._shift(rec_id, start); applied.append("time_shift")
        if use("window_slice"):
            x = window_slice(x, rng, c["window_slice"]["min_ratio"]); applied.append("window_slice")
        if use("rotation"):
            x = rotation(x, rng, c["rotation"]["max_deg"]); applied.append("rotation")
        if use("time_warp"):
            x = time_warp(x, rng, c["time_warp"]["sigma"], c["time_warp"]["knots"]); applied.append("time_warp")
        if use("magnitude_warp"):
            m = c["magnitude_warp"]; x = magnitude_warp(x, rng, m["sigma"], m["knots"], m["around_mean"]); applied.append("magnitude_warp")
        if use("scaling"):
            s_ = c["scaling"]; x = scaling(x, rng, s_["low"], s_["high"], s_["around_mean"]); applied.append("scaling")
        if c["jitter"]["enabled"] and (use("jitter") or (force is None and not applied)):
            x = jitter(x, rng, c["jitter"]["sigma_frac"], self.ch_std); applied.append("jitter")
        return x.astype(np.float32), applied
