"""Is the baseline recognising the PHONE instead of the movement?  Quick controlled experiments (1 seed, no augmentation).

E0  full features,    all Normal (recorded + calm)      = current baseline
E1  full features,    calm-only Normal                  = phone-matched: Normal and threat come from the SAME recordings
E2  dynamic features, all Normal                        = drops gravity/orientation/bias features
E3  dynamic features, calm-only Normal                  = both controls
"""
import copy

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from .baseline import window_features
from .config import load_config
from .splits import grouped_folds
from .windowing import load_recordings, make_windows


def run(cfg, X, meta, kind, seed=0):
    F = window_features(X, kind=kind); nid = cfg["classes"].index("Normal"); rows = []
    for fold, tr, te in grouped_folds(meta, cfg):
        clf = RandomForestClassifier(random_state=seed, class_weight="balanced_subsample", **cfg["baseline"]["rf"]).fit(F[tr], meta.loc[tr, "label"])
        p = clf.predict(F[te]); y = meta.loc[te, "label"].to_numpy(); src = meta.loc[te, "source"].to_numpy()
        tb, pb = (y != nid), (p != nid)
        rows.append(dict(fold=fold["threat_subject"], threat_recall=pb[tb].mean(), normal_recall_calm=(~pb[src == "calm"]).mean(),
                         normal_recall_recorded=(~pb[src == "recorded"]).mean() if (src == "recorded").any() else np.nan,
                         binary_macro_f1=f1_score(tb, pb, average="macro")))
    return pd.DataFrame(rows)


def main():
    cfg = load_config(); recs = load_recordings(cfg); X, meta = make_windows(cfg, recs)
    calm_only = meta.copy(); drop = calm_only.source == "recorded"; calm_only.loc[drop, ["kept", "label"]] = [False, -1]
    out = []
    for name, m, kind in [("E0 full feats, all Normal", meta, "full"), ("E1 full feats, calm-only Normal", calm_only, "full"),
                          ("E2 dynamic feats, all Normal", meta, "dynamic"), ("E3 dynamic feats, calm-only Normal", calm_only, "dynamic")]:
        r = run(cfg, X, m, kind); r.insert(0, "experiment", name); out.append(r)
    d = pd.concat(out); pd.set_option("display.width", 220)
    print(d.round(2).to_string(index=False))
    print("\nMean over folds:\n", d.groupby("experiment").mean(numeric_only=True).round(3).to_string())
    d.to_csv("outputs/phone_check.csv", index=False)


if __name__ == "__main__":
    main()
