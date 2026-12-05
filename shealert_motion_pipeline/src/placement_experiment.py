"""Experiment: can we reduce the kameez-pocket (Normal) vs trouser-pocket (threat) mismatch without re-recording?

Background: our own Normal recordings were made with the phone in a loose shalwar-kameez pocket; Struggle/Forced
were recorded in the right front trouser pocket. In the loose pocket the phone spins, mostly visible in the gyro
(running/stairs: mean |gyro| ~12-15 rad/s vs ~1.5-3 in MobiAct, which is trouser pocket).

All setups: 4 classes (Struggle, Forced, Normal, Fall), invariant features, random forest (baseline settings),
1000 MobiAct everyday-activity windows added to training as Normal (trouser pocket, from training people only),
same folds as src/fall_experiment.py (own people paired-LOSO + MobiAct people in 6 groups), 3 seeds.
The TEST set is identical in every setup.

  A  current: own Normal (all) + MobiAct everyday activity; accel + gyro features
  B  same training data; ACCELEROMETER-ONLY features (gyro channels removed)
  C  own Normal windows where the phone spins (mean |gyro| > SPIN_RAD_S) removed from TRAINING; accel + gyro
  D  A + random forest class_weight="balanced" (each class weighs the same in training)
  E  A + class_weight="balanced_subsample" (the same, recomputed inside each tree's bootstrap sample)

Writes outputs/placement_experiment_{results,adl_check}.csv and outputs/placement_experiment_log.txt.
Run: python -m src.placement_experiment                      (A, B, C)
     python -m src.placement_experiment --setups A D E --tag _classweight
"""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score

from .baseline import window_features
from .config import load_config
from .fall_experiment import Tee, folds, load_adl_windows, load_fall_recs, sample_adl
from .windowing import load_recordings, make_windows

N_ADL = 1000
SPIN_RAD_S = 5.0
# _invariant_features column layout: 10 stats per invariant channel (0 acc_vertical, 1 acc_horizontal, 2 gyro_about_g,
# 3 gyro_across_g, 4 |acc|, 5 |gyro|) -> cols 0-59; then 4 spectral bands of |acc| (60-63) and of |gyro| (64-67).
ACC_COLS = np.r_[0:20, 40:50, 60:64]
SETUPS = {"A_accel+gyro": dict(cols=None, drop_spin=False),
          "B_accel_only": dict(cols=ACC_COLS, drop_spin=False),
          "C_drop_spinning": dict(cols=None, drop_spin=True),
          "D_balanced": dict(cols=None, drop_spin=False, class_weight="balanced"),
          "E_balanced_subsample": dict(cols=None, drop_spin=False, class_weight="balanced_subsample")}


def main(cfg=None, setups=("A", "B", "C"), tag=""):
    cfg = cfg or load_config()
    out = Path(cfg["paths"]["output_dir"])
    sys.stdout = Tee(out / f"placement_experiment{tag}_log.txt")
    run = {k: v for k, v in SETUPS.items() if k.split("_")[0] in setups}
    cfg4 = copy.deepcopy(cfg); cfg4["classes"] = list(cfg["classes"]) + ["Fall"]
    names = cfg4["classes"]; fid, nid = names.index("Fall"), names.index("Normal")

    recs = load_recordings(cfg4); frecs, _ = load_fall_recs(cfg4); recs.update(frecs)
    X, meta = make_windows(cfg4, recs)
    Xadl, madl = load_adl_windows(cfg4)
    F, Fadl = window_features(X, kind="invariant"), window_features(Xadl, kind="invariant")
    assert F.shape[1] == 68, F.shape

    gyro_mean = np.linalg.norm(X[:, :, 3:], axis=2).mean(1)
    own_normal = (meta.label_name == "Normal").to_numpy() & ~meta.subject_id.str.startswith("M").to_numpy()
    spinning = own_normal & (gyro_mean > SPIN_RAD_S) & meta.kept.to_numpy()
    sp = meta[spinning].assign(act=lambda d: d.scenario.str.split("_").str[0])
    print(f"Own Normal windows: {int((own_normal & meta.kept).sum())};  spinning (mean |gyro| > {SPIN_RAD_S} rad/s): {int(spinning.sum())}")
    print("  spinning windows by person x activity:\n", sp.pivot_table(index="subject_id", columns="act", values="rec_id", aggfunc="count", fill_value=0).to_string())

    rows, adl_rows = [], []
    for name, s in run.items():
        cols = s["cols"] if s["cols"] is not None else slice(None)
        for seed in range(cfg["baseline"]["n_seeds"]):
            for subj, group, tr, te in folds(meta, cfg4):
                tr_use = tr[~spinning[tr]] if s["drop_spin"] else tr
                ia = sample_adl(madl, set(meta.loc[tr, "subject_id"]) - group, N_ADL, np.random.default_rng(1000 * seed + int(subj[1:])))
                Ftr = np.concatenate([F[tr_use], Fadl[ia]])[:, cols]
                ytr = np.concatenate([meta.loc[tr_use, "label"].to_numpy(), np.full(len(ia), nid)])
                clf = RandomForestClassifier(random_state=seed, class_weight=s.get("class_weight"), **cfg["baseline"]["rf"]).fit(Ftr, ytr)
                y, p = meta.loc[te, "label"].to_numpy(), clf.predict(F[te][:, cols])
                own = ~meta.loc[te, "subject_id"].str.startswith("M").to_numpy()
                spin_te = spinning[te]
                rec = recall_score(y, p, labels=range(4), average=None, zero_division=0)
                nrec = lambda m: float((p[m] == nid).mean()) if m.any() else np.nan
                rows.append(dict(setup=name, seed=seed, test_subject=subj, n_train_own_normal_dropped=int(len(tr) - len(tr_use)),
                                 macro_f1_4class=f1_score(y, p, average="macro"),
                                 macro_f1_own3=f1_score(y[own], p[own], labels=[0, 1, 2], average="macro", zero_division=0),
                                 binary_macro_f1=f1_score(y != nid, p != nid, average="macro"),
                                 **{f"recall_{n}": r for n, r in zip(names, rec)},
                                 normal_recall_calm=nrec((y == nid) & own & ~spin_te), normal_recall_spinning=nrec((y == nid) & own & spin_te),
                                 own_threat_to_fall=float((p[own & (y != nid)] == fid).mean())))
                m = madl.subject_id.isin(group).to_numpy()
                pa = clf.predict(Fadl[m][:, cols])
                for act, g in madl[m].assign(pred=pa).groupby("activity"):
                    adl_rows.append(dict(setup=name, seed=seed, test_subject=subj, activity=act, n=len(g),
                                         pred_Normal=float((g.pred == nid).mean()), pred_Fall=float((g.pred == fid).mean()),
                                         pred_threat=float(g.pred.isin([0, 1]).mean())))
            print(f"  {name} seed {seed} done")

    res, adl = pd.DataFrame(rows), pd.DataFrame(adl_rows)
    res.to_csv(out / f"placement_experiment{tag}_results.csv", index=False); adl.to_csv(out / f"placement_experiment{tag}_adl_check.csv", index=False)
    pd.set_option("display.width", 220)
    cols = ["macro_f1_4class", "macro_f1_own3", "binary_macro_f1"] + [f"recall_{n}" for n in names] + \
           ["normal_recall_calm", "normal_recall_spinning", "own_threat_to_fall"]
    print("\n=== Mean over 6 folds x 3 seeds (test set identical for every setup) ===")
    print(res.groupby("setup")[cols].mean().round(3).T.to_string())
    print("\nStd over seeds of 4-class macro-F1:", res.groupby(["setup", "seed"]).macro_f1_4class.mean().groupby("setup").std().round(3).to_dict())
    print("\n4-class macro-F1 per fold:")
    print(res.groupby(["test_subject", "setup"]).macro_f1_4class.mean().unstack().round(3).to_string())
    print("\nOwn 3-class macro-F1 per fold:")
    print(res.groupby(["test_subject", "setup"]).macro_f1_own3.mean().unstack().round(3).to_string())
    w = adl.assign(wn=adl.n * adl.pred_Normal, wf=adl.n * adl.pred_Fall, wt=adl.n * adl.pred_threat)
    print("\n=== MobiAct everyday activities of held-out people (false alarms) ===")
    tot = w.groupby("setup")[["n", "wn", "wf", "wt"]].sum()
    print(pd.DataFrame({"pred_Normal": tot.wn / tot.n, "pred_Fall": tot.wf / tot.n, "pred_threat": tot.wt / tot.n}).round(3).to_string())
    print("\nPer activity, share predicted Fall:")
    print(adl.groupby(["activity", "setup"]).pred_Fall.mean().unstack().round(3).to_string())
    print("\nPer activity, share predicted Struggle/Forced:")
    print(adl.groupby(["activity", "setup"]).pred_threat.mean().unstack().round(3).to_string())
    sys.stdout = sys.stdout.o
    return res, adl


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--setups", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    main(setups=a.setups, tag=a.tag)
