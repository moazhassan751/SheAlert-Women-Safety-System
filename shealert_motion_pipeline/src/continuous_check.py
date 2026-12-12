"""False alarms on CONTINUOUS everyday activity, with and without smoothing.

src/smoothing_experiment.py tested smoothing on MobiAct everyday windows that had been thinned to <= 40 per recording,
so for long activities (walking) the windows were not consecutive and could not be smoothed. Here the held-out people's
everyday recordings are windowed WITHOUT the cap (every 1 s step), while training is exactly as before (capped, 1000
windows, same seeds/folds/model as nn_final_experiment / smoothing_experiment). LSTM only, 3 seeds.

Reports, per activity and k (windows averaged; k=1 = no smoothing):
  - share of windows whose top class is Struggle/Forced ("threat") and Fall;
  - alert rate: an ALERT starts when the top class is threat (or Fall) for >= R consecutive windows; shown as alerts / hour.
Writes outputs/continuous_probs.csv, outputs/continuous_results.csv, outputs/continuous_log.txt.
Run: python -m src.continuous_check
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from .baseline import invariant_channels
from .config import load_config
from .fall_experiment import Tee, folds, load_adl_windows, load_fall_recs, sample_adl
from .nn_baseline import build_model
from .smoothing_experiment import N_ADL, N_SEEDS, PC, smooth
from .windowing import load_recordings, make_windows

KS = [1, 3, 5]
R = 3          # consecutive windows needed to start an alert


def count_alerts(df, flag):
    """Alert onsets: runs of >= R consecutive windows (stride 50) of the same recording with flag True."""
    df = df.sort_values(["key", "start"])
    f = flag.loc[df.index].to_numpy()
    brk = ((df.key != df.key.shift()) | (df.start.diff() != 50)).to_numpy()
    n, run = 0, 0
    for fl, b in zip(f, brk):
        run = (run + 1 if fl else 0) if not b else (1 if fl else 0)
        n += run == R
    return n


def main(cfg=None):
    cfg = cfg or load_config(); nc = cfg["nn"]
    out = Path(cfg["paths"]["output_dir"])
    sys.stdout = Tee(out / "continuous_log.txt")
    cfg4 = copy.deepcopy(cfg); cfg4["classes"] = list(cfg["final_model"]["classes"])
    names = cfg4["classes"]; nid = names.index("Normal")
    cfg_full = copy.deepcopy(cfg4); cfg_full["windowing"]["max_windows_per_recording"] = 10 ** 6

    recs = load_recordings(cfg4); frecs, _ = load_fall_recs(cfg4); recs.update(frecs)
    X, meta = make_windows(cfg4, recs)
    Xadl, madl = load_adl_windows(cfg4)                  # capped: used for TRAINING, as before
    Xfull, mfull = load_adl_windows(cfg_full)            # uncapped: used for TESTING here
    C, Cadl, Cfull = invariant_channels(X), invariant_channels(Xadl), invariant_channels(Xfull)
    mfull["key"] = mfull.subject_id + "_" + mfull.activity + "_" + mfull.trial.astype(str)
    print(f"capped ADL windows {len(madl)}, uncapped {len(mfull)}  (hours of data: {len(mfull) / 3600:.2f})", flush=True)

    rows = []
    for seed in range(N_SEEDS):
        for subj, group, tr, te in folds(meta, cfg4):
            ia = sample_adl(madl, set(meta.loc[tr, "subject_id"]) - group, N_ADL, np.random.default_rng(1000 * seed + int(subj[1:])))
            Ctr = np.concatenate([C[tr], Cadl[ia]])
            ytr = np.concatenate([meta.loc[tr, "label"].to_numpy(), np.full(len(ia), nid)])
            mu, sd = Ctr.reshape(-1, 6).mean(0), Ctr.reshape(-1, 6).std(0) + 1e-6
            cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(4), y=ytr)))
            m = build_model("lstm", 4, seed)
            m.fit((Ctr - mu) / sd, ytr, epochs=nc["epochs"], batch_size=nc["batch_size"], class_weight=cw, verbose=0)
            mt = mfull[mfull.subject_id.isin(group)]
            d = pd.DataFrame(m.predict((Cfull[mt.index.to_numpy()] - mu) / sd, verbose=0, batch_size=512), columns=PC, index=mt.index)
            d["seed"], d["fold"], d["activity"], d["key"], d["start"] = seed, subj, mt.activity.to_numpy(), mt.key.to_numpy(), mt.start.to_numpy()
            rows.append(d.reset_index(drop=True))
            print(f"seed {seed} fold {subj} done ({len(mt)} test windows)", flush=True)
    probs = pd.concat(rows, ignore_index=True)
    probs.to_csv(out / "continuous_probs.csv", index=False)

    res = []
    for k in KS:
        for (seed, fold), g in probs.groupby(["seed", "fold"]):
            s = smooth(g, k); top = s[PC].to_numpy().argmax(1)
            s = s.assign(threat=np.isin(top, [0, 1]), fall=top == 3)
            for act, a in list(s.groupby("activity")) + [("ALL", s)]:
                hrs = len(a) / 3600
                res.append(dict(k=k, seed=seed, fold=fold, activity=act, n=len(a), threat_share=a.threat.mean(), fall_share=a.fall.mean(),
                                threat_alerts=count_alerts(s, s.threat & s.index.isin(a.index)), fall_alerts=count_alerts(s, s.fall & s.index.isin(a.index)),
                                hours=hrs))
    res = pd.DataFrame(res); res.to_csv(out / "continuous_results.csv", index=False)

    pd.set_option("display.width", 220)
    t = res.groupby(["activity", "k"])[["n", "threat_alerts", "fall_alerts", "hours"]].sum()
    sh = res.assign(wt=res.n * res.threat_share, wf=res.n * res.fall_share).groupby(["activity", "k"])[["wt", "wf"]].sum()
    tab = pd.DataFrame({"windows": t.n // 3, "threat_share": sh.wt / t.n, "fall_share": sh.wf / t.n,
                        "threat_alerts_per_h": t.threat_alerts / t.hours, "fall_alerts_per_h": t.fall_alerts / t.hours}).round(3)
    print(f"\n=== Continuous everyday activity of held-out people (3 seeds pooled); alert = top class threat/Fall for >= {R} windows in a row ===")
    print("(windows column = distinct windows per seed)")
    print(tab.unstack("k").to_string())
    sys.stdout = sys.stdout.o


if __name__ == "__main__":
    main()
