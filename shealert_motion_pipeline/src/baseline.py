"""Step 6a: LOSO baseline. Random forest on hand-crafted window features, trained with and without augmentation.

Test windows are ORIGINAL windows of the held-out subject only. No hyper-parameter or epoch selection is done on
the held-out subject (all settings fixed in config.yaml).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score

from .balance import build_training_set
from .config import load_config
from .splits import grouped_folds
from .windowing import load_recordings, make_windows


def _dynamic_features(W, hz=50):
    """Phone-invariant variant: only motion-dynamics features (no means / min / max, which carry gravity direction,
    pocket orientation and sensor bias)."""
    F = []
    amag, gmag = np.linalg.norm(W[:, :, :3], axis=2), np.linalg.norm(W[:, :, 3:], axis=2)
    for v in [W[:, :, c] for c in range(6)] + [amag - amag.mean(1, keepdims=True), gmag - gmag.mean(1, keepdims=True)]:
        d = v - v.mean(1, keepdims=True)
        F += [v.std(1), v.max(1) - v.min(1), np.abs(np.diff(v, axis=1)).mean(1), (np.diff(np.sign(d), axis=1) != 0).sum(1), skew(v, axis=1), kurtosis(v, axis=1)]
    for v in (amag, gmag):
        P = np.abs(np.fft.rfft(v - v.mean(1, keepdims=True), axis=1)) ** 2
        f = np.fft.rfftfreq(v.shape[1], 1 / hz); tot = P.sum(1) + 1e-9
        for lo, hi in [(0.3, 2), (2, 5), (5, 10), (10, 25)]:
            F.append(P[:, (f >= lo) & (f < hi)].sum(1) / tot)
    return np.nan_to_num(np.stack(F, axis=1).astype(np.float32))


def invariant_channels(W):
    """Rotation-invariant 6-channel view of a window: separates motion ALONG gravity from motion ACROSS it, so the way the
    phone sits in the pocket (upside down, rotated) cannot matter.  channels: acc_vertical (gravity removed), acc_horizontal
    magnitude, gyro about gravity, gyro across gravity (magnitude), |acc|, |gyro|."""
    a, g = W[:, :, :3].astype(np.float64), W[:, :, 3:].astype(np.float64)
    gv = a.mean(1, keepdims=True); gn = np.linalg.norm(gv, axis=2, keepdims=True) + 1e-9; u = gv / gn
    av = (a * u).sum(2) - gn[:, :, 0]
    ah = np.linalg.norm(a - (a * u).sum(2, keepdims=True) * u, axis=2)
    gyv = (g * u).sum(2)
    gyh = np.linalg.norm(g - (g * u).sum(2, keepdims=True) * u, axis=2)
    return np.stack([av, ah, gyv, gyh, np.linalg.norm(a, axis=2), np.linalg.norm(g, axis=2)], axis=2).astype(np.float32)


def _invariant_features(W, hz=50):
    C = invariant_channels(W); F = []
    for c in range(C.shape[2]):
        v = C[:, :, c]; d = v - v.mean(1, keepdims=True)
        F += [v.mean(1), v.std(1), v.min(1), v.max(1), v.max(1) - v.min(1), np.sqrt((v ** 2).mean(1)),
              np.abs(np.diff(v, axis=1)).mean(1), (np.diff(np.sign(d), axis=1) != 0).sum(1), skew(v, axis=1), kurtosis(v, axis=1)]
    for c in (4, 5):
        P = np.abs(np.fft.rfft(C[:, :, c] - C[:, :, c].mean(1, keepdims=True), axis=1)) ** 2
        f = np.fft.rfftfreq(C.shape[1], 1 / hz); tot = P.sum(1) + 1e-9
        for lo, hi in [(0.3, 2), (2, 5), (5, 10), (10, 25)]:
            F.append(P[:, (f >= lo) & (f < hi)].sum(1) / tot)
    return np.nan_to_num(np.stack(F, axis=1).astype(np.float32))


def window_features(W, hz=50, kind="full"):
    """W: (n, T, 6) -> (n, F). kind='full': per-channel stats + magnitude stats + spectral band energies; 'dynamic': see above."""
    if kind == "dynamic":
        return _dynamic_features(W, hz)
    if kind == "invariant":
        return _invariant_features(W, hz)
    F = []
    amag, gmag = np.linalg.norm(W[:, :, :3], axis=2), np.linalg.norm(W[:, :, 3:], axis=2)
    chans = [W[:, :, c] for c in range(6)] + [amag, gmag]
    for v in chans:
        d = v - v.mean(1, keepdims=True)
        F += [v.mean(1), v.std(1), v.min(1), v.max(1), v.max(1) - v.min(1), np.sqrt((v ** 2).mean(1)),
              np.abs(np.diff(v, axis=1)).mean(1), (np.diff(np.sign(d), axis=1) != 0).sum(1), skew(v, axis=1), kurtosis(v, axis=1)]
    for v in (amag, gmag):
        P = np.abs(np.fft.rfft(v - v.mean(1, keepdims=True), axis=1)) ** 2
        f = np.fft.rfftfreq(v.shape[1], 1 / hz)
        tot = P.sum(1) + 1e-9
        for lo, hi in [(0.3, 2), (2, 5), (5, 10), (10, 25)]:
            F.append(P[:, (f >= lo) & (f < hi)].sum(1) / tot)
    F.append(np.array([np.corrcoef(a, g)[0, 1] for a, g in zip(amag, gmag)]))
    return np.nan_to_num(np.stack(F, axis=1).astype(np.float32))


def run(cfg, X, meta, recs, verbose=True):
    b = cfg["baseline"]
    conds = [("none", 1.0)] + [(f"aug_x{m:g}", m) for m in b["multipliers"]]
    kind = b.get("features", "full")
    Fall = window_features(X, kind=kind)
    names = cfg["classes"]
    rows, balance_rows = [], []
    for seed in range(b["n_seeds"]):
        for fold, tr, te in grouped_folds(meta, cfg):
            subj = fold["threat_subject"]
            held = set(fold["held_out"])
            yte = meta.loc[te, "label"].to_numpy()
            nid = names.index("Normal")
            for cname, mult in conds:
                Xtr, ytr, subjs, is_aug, rep = build_training_set(cfg, X, meta, recs, tr, seed=cfg["augment"]["seed"] + 1000 * seed + int(subj[1:]), multiplier=mult)
                assert held.isdisjoint(set(subjs))                              # no leakage of any test subject
                Ftr = np.concatenate([Fall[tr], window_features(Xtr[len(tr):], kind=kind)]) if is_aug.any() else Fall[tr]
                clf = RandomForestClassifier(random_state=seed, **b["rf"]).fit(Ftr, ytr)
                p = clf.predict(Fall[te])
                tb, pb = (yte != nid).astype(int), (p != nid).astype(int)     # binary: 1 = threat (Struggle or Forced), 0 = Normal
                src = meta.loc[te, "source"].to_numpy()
                nrec = lambda m: float((pb[m] == 0).mean()) if m.any() else float("nan")
                rows.append(dict(seed=seed, test_subject=subj, normal_test_subject=fold["normal_subject"], condition=cname,
                                 macro_f1=f1_score(yte, p, average="macro"), accuracy=accuracy_score(yte, p),
                                 binary_macro_f1=f1_score(tb, pb, average="macro"), threat_recall=recall_score(tb, pb, pos_label=1),
                                 normal_recall=recall_score(tb, pb, pos_label=0), normal_recall_recorded=nrec(src == "recorded"), normal_recall_calm=nrec(src == "calm"), n_test=len(yte), n_test_normal=int((yte == nid).sum()),
                                 n_train=len(ytr), n_aug=int(is_aug.sum())))
                if seed == 0:
                    rep = rep.assign(test_subject=subj, condition=cname); balance_rows.append(rep)
        if verbose:
            print(f"seed {seed} done")
    return pd.DataFrame(rows), pd.concat(balance_rows, ignore_index=True)


def summarise(res):
    per_seed = res.groupby(["condition", "seed"]).macro_f1.mean().reset_index()
    s = per_seed.groupby("condition").macro_f1.agg(["mean", "std"]).rename(columns={"mean": "macroF1_3class", "std": "std_over_seeds"})
    for col in ["binary_macro_f1", "threat_recall", "normal_recall", "normal_recall_recorded", "normal_recall_calm"]:
        s[col] = res.groupby(["condition", "seed"])[col].mean().groupby("condition").mean()
    fold = res.groupby(["condition", "test_subject"]).macro_f1.mean().unstack(0)
    return s.round(3), fold.round(3)


def main(cfg=None):
    cfg = cfg or load_config()
    recs = load_recordings(cfg)
    X, meta = make_windows(cfg, recs)
    res, bal = run(cfg, X, meta, recs)
    out = Path(cfg["paths"]["output_dir"]); out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "baseline_results.csv", index=False); bal.to_csv(out / "balance_report.csv", index=False)
    s, fold = summarise(res)
    print("\nMean over 6 folds (std over seeds for 3-class macro-F1):\n", s.to_string())
    print("\n3-class macro-F1 per fold (fold name = held-out threat subject; mean over seeds):\n", fold.to_string())
    return res, bal


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None)
    main(load_config(ap.parse_args().config))
