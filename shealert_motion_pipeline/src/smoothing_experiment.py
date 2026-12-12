"""Does averaging the model's output over the last k windows (what the app can do) improve results?

Same setup "D", folds, data and LSTM as src/nn_final_experiment.py (LSTM only, 3 seeds, fixed epochs, nothing tuned on
held-out people). The only new thing: the per-window probabilities of every test window are SAVED, then evaluated
with a causal moving average over the previous k windows of the same recording (k = 1 is the unsmoothed model).
Windows count as consecutive only if their start samples differ by exactly the stride (50); a gap restarts the average.

Writes outputs/smoothing_probs.csv (per-window probabilities, reusable for calibration), outputs/smoothing_results.csv
and outputs/smoothing_log.txt.   Run: python -m src.smoothing_experiment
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

N_ADL, N_SEEDS = 1000, 3
KS = [1, 2, 3, 5, 8]
PC = ["p0", "p1", "p2", "p3"]


def smooth(df, k):
    """Causal mean of the probabilities over the previous k consecutive windows of the same recording."""
    df = df.sort_values(["key", "start"]).copy()
    chain = ((df.key != df.key.shift()) | (df.start.diff() != 50)).cumsum()
    sm = df.groupby(chain)[PC].rolling(k, min_periods=1).mean().reset_index(level=0, drop=True)
    df[PC] = sm.loc[df.index].to_numpy()
    return df


def evaluate(probs, names):
    rows, nid, fid = [], names.index("Normal"), names.index("Fall")
    for k in KS:
        for (seed, fold), g in probs.groupby(["seed", "fold"]):
            own = smooth(g[g.kind == "own"], k); adl = smooth(g[g.kind == "adl"], k)
            y, p = own.label.to_numpy(), own[PC].to_numpy().argmax(1)
            isown = ~own.subject_id.str.startswith("M").to_numpy()
            rec = recall_score(y, p, labels=range(4), average=None, zero_division=0)
            pa = adl[PC].to_numpy().argmax(1)
            rows.append(dict(k=k, seed=seed, fold=fold, macro_f1_4class=f1_score(y, p, average="macro"),
                             macro_f1_own3=f1_score(y[isown], p[isown], labels=[0, 1, 2], average="macro", zero_division=0),
                             binary_macro_f1=f1_score(y != nid, p != nid, average="macro"),
                             **{f"recall_{n}": r for n, r in zip(names, rec)},
                             adl_threat=float(np.isin(pa, [0, 1]).mean()),
                             walking_threat=float(np.isin(pa[(adl.activity == "WAL").to_numpy()], [0, 1]).mean()),
                             sitting_fall=float((pa[(adl.activity == "SCH").to_numpy()] == fid).mean())))
    return pd.DataFrame(rows)


def main(cfg=None):
    cfg = cfg or load_config(); nc = cfg["nn"]
    out = Path(cfg["paths"]["output_dir"])
    sys.stdout = Tee(out / "smoothing_log.txt")
    cfg4 = copy.deepcopy(cfg); cfg4["classes"] = list(cfg["final_model"]["classes"])
    names = cfg4["classes"]; nid = names.index("Normal")

    recs = load_recordings(cfg4); frecs, _ = load_fall_recs(cfg4); recs.update(frecs)
    X, meta = make_windows(cfg4, recs)
    Xadl, madl = load_adl_windows(cfg4)
    C, Cadl = invariant_channels(X), invariant_channels(Xadl)
    print(f"windows: {int(meta.kept.sum())} kept + {len(madl)} MobiAct everyday; epochs {nc['epochs']}, seeds {N_SEEDS}", flush=True)

    out_rows = []
    for seed in range(N_SEEDS):
        for subj, group, tr, te in folds(meta, cfg4):
            ia = sample_adl(madl, set(meta.loc[tr, "subject_id"]) - group, N_ADL, np.random.default_rng(1000 * seed + int(subj[1:])))
            Ctr = np.concatenate([C[tr], Cadl[ia]])
            ytr = np.concatenate([meta.loc[tr, "label"].to_numpy(), np.full(len(ia), nid)])
            mu, sd = Ctr.reshape(-1, 6).mean(0), Ctr.reshape(-1, 6).std(0) + 1e-6
            cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(4), y=ytr)))
            m = build_model("lstm", 4, seed)
            m.fit((Ctr - mu) / sd, ytr, epochs=nc["epochs"], batch_size=nc["batch_size"], class_weight=cw, verbose=0)
            mt = madl[madl.subject_id.isin(group)]
            for kind, Cx, mm in [("own", C[te], meta.loc[te]), ("adl", Cadl[mt.index.to_numpy()], mt)]:
                P = m.predict((Cx - mu) / sd, verbose=0, batch_size=512)
                d = pd.DataFrame(P, columns=PC, index=mm.index)
                d["kind"], d["seed"], d["fold"], d["subject_id"], d["start"] = kind, seed, subj, mm.subject_id.to_numpy(), mm.start.to_numpy()
                d["key"] = (mm.rec_id if kind == "own" else mm.subject_id + "_" + mm.activity + "_" + mm.trial.astype(str)).to_numpy()
                d["label"] = mm.label.to_numpy() if kind == "own" else -1
                d["activity"] = mm.activity.to_numpy() if kind == "adl" else ""
                out_rows.append(d.reset_index(drop=True))
            print(f"seed {seed} fold {subj} trained", flush=True)
    probs = pd.concat(out_rows, ignore_index=True)
    probs.to_csv(out / "smoothing_probs.csv", index=False)

    res = evaluate(probs, names); res.to_csv(out / "smoothing_results.csv", index=False)
    pd.set_option("display.width", 220)
    cols = ["macro_f1_4class", "macro_f1_own3", "binary_macro_f1"] + [f"recall_{n}" for n in names] + ["adl_threat", "walking_threat", "sitting_fall"]
    print("\n=== Mean over 6 folds x 3 seeds; k = windows averaged (k=1: no smoothing, 1 window = 1 s step) ===")
    print(res.groupby("k")[cols].mean().round(3).T.to_string())
    print("\nStd over seeds of 4-class macro-F1:", res.groupby(["k", "seed"]).macro_f1_4class.mean().groupby("k").std().round(3).to_dict())
    print("\n4-class macro-F1 per fold:\n", res.groupby(["fold", "k"]).macro_f1_4class.mean().unstack().round(3).to_string())
    sys.stdout = sys.stdout.o
    return res


if __name__ == "__main__":
    main()
