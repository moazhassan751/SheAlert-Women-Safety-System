"""Does adding UCI HAR (waist-worn, 30 subjects) as extra NORMAL training data help on OUR held-out data?

UCI HAR is used for training only. Test sets are always our own recordings (paired folds from splits.py).
total_acc (g) is converted to m/s^2; body_gyro is rad/s. Each 128-sample window is cropped to the centre 100 samples.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from .baseline import window_features
from .config import ROOT, load_config
from .splits import grouped_folds
from .windowing import load_recordings, make_windows

G = 9.80665


def load_uci_har(cfg):
    base = ROOT / cfg["external"]["uci_har_dir"]
    a, b = cfg["external"]["crop"]
    Xs, ys, ss = [], [], []
    for split in ("train", "test"):
        sig = base / split / "Inertial Signals"
        chans = [np.loadtxt(sig / f"total_acc_{ax}_{split}.txt") * G for ax in "xyz"] + \
                [np.loadtxt(sig / f"body_gyro_{ax}_{split}.txt") for ax in "xyz"]
        Xs.append(np.stack(chans, axis=2)[:, a:b, :])
        ys.append(np.loadtxt(base / split / f"y_{split}.txt", dtype=int))
        ss.append(np.loadtxt(base / split / f"subject_{split}.txt", dtype=int))
    X, y, s = np.concatenate(Xs).astype(np.float32), np.concatenate(ys), np.concatenate(ss)
    keep = np.isin(y, cfg["external"]["activities"])
    return X[keep], y[keep], np.array([f"H{v:02d}" for v in s[keep]])


def subsample(y, subj, n, seed):
    """Balanced draw over (subject, activity) cells so no person or activity dominates."""
    rng = np.random.default_rng(seed)
    cells = pd.Series(range(len(y))).groupby([subj, y]).apply(list)
    pools = [rng.permutation(c).tolist() for c in cells]
    out = []
    while len(out) < n and any(pools):
        for p in pools:
            if p and len(out) < n:
                out.append(p.pop())
    return np.array(out, dtype=int)


def domain_check(cfg, X, meta, Xh, yh, sh, kind):
    """Can a forest tell UCI HAR windows from OUR recorded Normal windows (subject-grouped CV)? High = strong fingerprint."""
    own = meta[(meta.kept) & (meta.source == "recorded")]
    idx = subsample(yh, sh, 1200, 0)
    F = np.concatenate([window_features(X[own.index], kind=kind), window_features(Xh[idx], kind=kind)])
    y = np.r_[np.zeros(len(own)), np.ones(len(idx))]; g = np.r_[own.subject_id.to_numpy(), sh[idx]]
    acc = []
    for tr, te in GroupKFold(5).split(F, y, g):
        p = RandomForestClassifier(200, random_state=0, class_weight="balanced_subsample", n_jobs=4).fit(F[tr], y[tr]).predict(F[te])
        acc.append(((p[y[te] == 0] == 0).mean() + (p[y[te] == 1] == 1).mean()) / 2)
    return float(np.mean(acc))


def main(cfg=None):
    cfg = cfg or load_config()
    recs = load_recordings(cfg); X, meta = make_windows(cfg, recs)
    Xh, yh, sh = load_uci_har(cfg)
    print(f"UCI HAR: {len(Xh)} windows, {len(set(sh))} subjects, activities {sorted(set(yh))}; accel range {Xh[:, :, :3].min():.1f}..{Xh[:, :, :3].max():.1f} m/s^2")
    nid = cfg["classes"].index("Normal"); rows = []
    for kind in ("full", "dynamic"):
        print(f"[{kind}] dataset-fingerprint check (balanced accuracy telling UCI HAR from our Normal, subject-grouped): {domain_check(cfg, X, meta, Xh, yh, sh, kind):.2f}  (0.5 = indistinguishable)")
        F = window_features(X, kind=kind)
        for n in cfg["external"]["sizes"]:
            ids = subsample(yh, sh, n, 0) if n else np.array([], dtype=int)
            Fh = window_features(Xh[ids], kind=kind) if n else np.zeros((0, F.shape[1]))
            for fold, tr, te in grouped_folds(meta, cfg):
                Ftr = np.concatenate([F[tr], Fh]); ytr = np.r_[meta.loc[tr, "label"].to_numpy(), np.full(len(ids), nid)]
                clf = RandomForestClassifier(random_state=0, **cfg["baseline"]["rf"]).fit(Ftr, ytr)
                p = clf.predict(F[te]); y = meta.loc[te, "label"].to_numpy(); src = meta.loc[te, "source"].to_numpy()
                tb, pb = y != nid, p != nid
                rows.append(dict(features=kind, uci_windows=n, fold=fold["threat_subject"], threat_recall=pb[tb].mean(),
                                 normal_recall=(~pb[~tb]).mean(), binary_macro_f1=f1_score(tb, pb, average="macro"), macro_f1_3class=f1_score(y, p, average="macro")))
            print(f"  done {kind} n={n}", flush=True)
    d = pd.DataFrame(rows); d.to_csv(ROOT / "outputs" / "external_har_experiment.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nMean over 6 folds (our own held-out data only):\n", d.groupby(["features", "uci_windows"]).mean(numeric_only=True).round(3).to_string())
    print("\nPer fold, features=full:\n", d[d.features == "full"].pivot(index="fold", columns="uci_windows", values="threat_recall").round(2).to_string(), "\n(threat recall above; Normal recall below)\n",
          d[d.features == "full"].pivot(index="fold", columns="uci_windows", values="normal_recall").round(2).to_string())


if __name__ == "__main__":
    main()
