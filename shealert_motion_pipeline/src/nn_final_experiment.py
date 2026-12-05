"""CNN and LSTM under the chosen setup "D", for comparison with the random forest (and for a TFLite-ready model).

Same data, folds and test windows as src/placement_experiment.py setup D:
  4 classes; own data + MobiAct falls + 1000 MobiAct everyday-activity windows as Normal (training people only);
  paired LOSO over own people + MobiAct people in 6 groups; balanced class weights.
Input: the 6 rotation-invariant channels per sample (baseline.invariant_channels: acc along / across gravity,
gyro about / across gravity, |acc|, |gyro|), 100 x 6, standardised with training-fold statistics only.
Fixed epochs, nothing tuned on held-out people. At the end one LSTM is converted to TFLite as a feasibility check.

Writes outputs/nn_final_{results,adl_check}.csv and outputs/nn_final_log.txt.
Run: python -m src.nn_final_experiment
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

from .baseline import invariant_channels
from .config import load_config
from .fall_experiment import Tee, folds, load_adl_windows, load_fall_recs, sample_adl
from .nn_baseline import build_model
from .windowing import load_recordings, make_windows

N_ADL = 1000
MODELS = ["cnn", "lstm"]
N_SEEDS = 3


def main(cfg=None):
    import tensorflow as tf
    cfg = cfg or load_config(); nc = cfg["nn"]
    out = Path(cfg["paths"]["output_dir"])
    sys.stdout = Tee(out / "nn_final_log.txt")
    cfg4 = copy.deepcopy(cfg); cfg4["classes"] = list(cfg["final_model"]["classes"])
    names = cfg4["classes"]; fid, nid = names.index("Fall"), names.index("Normal")

    recs = load_recordings(cfg4); frecs, _ = load_fall_recs(cfg4); recs.update(frecs)
    X, meta = make_windows(cfg4, recs)
    Xadl, madl = load_adl_windows(cfg4)
    C, Cadl = invariant_channels(X), invariant_channels(Xadl)
    print(f"windows: {int(meta.kept.sum())} kept + {len(madl)} MobiAct everyday;  epochs {nc['epochs']}, batch {nc['batch_size']}, seeds {N_SEEDS}", flush=True)

    rows, adl_rows, last = [], [], None
    for seed in range(N_SEEDS):
        for subj, group, tr, te in folds(meta, cfg4):
            ia = sample_adl(madl, set(meta.loc[tr, "subject_id"]) - group, N_ADL, np.random.default_rng(1000 * seed + int(subj[1:])))
            Ctr = np.concatenate([C[tr], Cadl[ia]])
            ytr = np.concatenate([meta.loc[tr, "label"].to_numpy(), np.full(len(ia), nid)])
            mu, sd = Ctr.reshape(-1, 6).mean(0), Ctr.reshape(-1, 6).std(0) + 1e-6
            cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(4), y=ytr)))
            y = meta.loc[te, "label"].to_numpy(); own = ~meta.loc[te, "subject_id"].str.startswith("M").to_numpy()
            m_adl = madl.subject_id.isin(group).to_numpy()
            for kind in MODELS:
                m = build_model(kind, 4, seed)
                m.fit((Ctr - mu) / sd, ytr, epochs=nc["epochs"], batch_size=nc["batch_size"], class_weight=cw, verbose=0)
                p = m.predict((C[te] - mu) / sd, verbose=0, batch_size=512).argmax(1)
                rec = recall_score(y, p, labels=range(4), average=None, zero_division=0)
                rows.append(dict(model=kind, seed=seed, test_subject=subj, macro_f1_4class=f1_score(y, p, average="macro"),
                                 macro_f1_own3=f1_score(y[own], p[own], labels=[0, 1, 2], average="macro", zero_division=0),
                                 binary_macro_f1=f1_score(y != nid, p != nid, average="macro"),
                                 **{f"recall_{n}": r for n, r in zip(names, rec)}))
                pa = m.predict((Cadl[m_adl] - mu) / sd, verbose=0, batch_size=512).argmax(1)
                for act, g in madl[m_adl].assign(pred=pa).groupby("activity"):
                    adl_rows.append(dict(model=kind, seed=seed, test_subject=subj, activity=act, n=len(g),
                                         pred_Normal=float((g.pred == nid).mean()), pred_Fall=float((g.pred == fid).mean()),
                                         pred_threat=float(g.pred.isin([0, 1]).mean())))
                print(f"seed {seed} fold {subj} {kind}: 4-class F1 {rows[-1]['macro_f1_4class']:.3f}  own3 {rows[-1]['macro_f1_own3']:.3f}", flush=True)
                if kind == "lstm":
                    last = m
            pd.DataFrame(rows).to_csv(out / "nn_final_results.csv", index=False)
            pd.DataFrame(adl_rows).to_csv(out / "nn_final_adl_check.csv", index=False)

    res, adl = pd.DataFrame(rows), pd.DataFrame(adl_rows)
    pd.set_option("display.width", 220)
    cols = ["macro_f1_4class", "macro_f1_own3", "binary_macro_f1"] + [f"recall_{n}" for n in names]
    print("\n=== Mean over 6 folds x 3 seeds (same test windows as the random forest setup D) ===")
    print(res.groupby("model")[cols].mean().round(3).T.to_string())
    print("\nStd over seeds of 4-class macro-F1:", res.groupby(["model", "seed"]).macro_f1_4class.mean().groupby("model").std().round(3).to_dict())
    print("\n4-class macro-F1 per fold:\n", res.groupby(["test_subject", "model"]).macro_f1_4class.mean().unstack().round(3).to_string())
    print("\nOwn 3-class macro-F1 per fold:\n", res.groupby(["test_subject", "model"]).macro_f1_own3.mean().unstack().round(3).to_string())
    w = adl.assign(wn=adl.n * adl.pred_Normal, wf=adl.n * adl.pred_Fall, wt=adl.n * adl.pred_threat).groupby("model")[["n", "wn", "wf", "wt"]].sum()
    print("\n=== MobiAct everyday activities of held-out people ===")
    print(pd.DataFrame({"pred_Normal": w.wn / w.n, "pred_Fall": w.wf / w.n, "pred_threat": w.wt / w.n}).round(3).to_string())
    print("\nWalking predicted Struggle/Forced:", adl[adl.activity == "WAL"].groupby("model").pred_threat.mean().round(3).to_dict())
    print("Sitting down (SCH) predicted Fall:", adl[adl.activity == "SCH"].groupby("model").pred_Fall.mean().round(3).to_dict())

    try:   # feasibility only: can the LSTM become a TFLite model?
        conv = tf.lite.TFLiteConverter.from_keras_model(last)
        tfl = conv.convert()
        print(f"\nTFLite conversion of an LSTM: OK ({len(tfl) / 1e3:.0f} kB)")
    except Exception as e:
        print(f"\nTFLite conversion of an LSTM FAILED: {type(e).__name__}: {str(e)[:300]}")
    sys.stdout = sys.stdout.o
    return res, adl


if __name__ == "__main__":
    main()
