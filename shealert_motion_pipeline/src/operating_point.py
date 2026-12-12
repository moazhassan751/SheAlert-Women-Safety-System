"""Trade-off between catching threats and false alerts, with the alert threshold chosen WITHOUT looking at the test person.

Uses the saved probabilities of the final LSTM (setup D, 3 seeds, 6 folds; identical models in
outputs/smoothing_probs.csv [own recordings] and outputs/continuous_probs.csv [continuous MobiAct everyday activity]).

Alert rule: threat score = P(Struggle) + P(Forced), averaged causally over the last k windows (1 window = 1 s step);
an ALERT starts when the smoothed score is >= theta (consecutive windows count as one alert).
  detection rate  = share of own Struggle/Forced recordings in which at least one alert starts (event-level);
  false alerts/h  = alert starts per hour of MobiAct everyday activity of held-out people (trouser pocket);
  also reported   = alerts/h on own Normal windows (kameez pocket) and on walking only.
Threshold choice: for held-out fold f, theta = the lowest value whose false alerts/h on the OTHER folds' held-out
everyday windows is <= a target; it is then applied to fold f. Labels of fold f's people are never used to choose theta.

Writes outputs/operating_point_{curve,selected}.csv and outputs/operating_point_log.txt.
Run: python -m src.operating_point
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .fall_experiment import Tee
from .smoothing_experiment import PC, smooth

KS = [1, 3, 5]
THETAS = np.round(np.linspace(0.30, 0.99, 70), 3)
TARGETS = [20, 10, 5, 2, 1]          # false alerts per hour of everyday activity


def prep(g, k):
    """Sorted frame with smoothed threat score and chain-start flags."""
    s = smooth(g, k)
    s["score"] = s.p0 + s.p1
    s["new"] = ((s.key != s.key.shift()) | (s.start.diff() != 50)).to_numpy()
    return s


def onsets(s, th):
    flag = (s.score >= th).to_numpy()
    prev = np.r_[False, flag[:-1]] & ~s.new.to_numpy()
    return int((flag & ~prev).sum())


def main(cfg=None):
    cfg = cfg or load_config(); out = Path(cfg["paths"]["output_dir"])
    sys.stdout = Tee(out / "operating_point_log.txt")
    own = pd.read_csv(out / "smoothing_probs.csv"); own = own[own.kind == "own"]
    adl = pd.read_csv(out / "continuous_probs.csv")
    thr = own[own.label.isin([0, 1])].assign(cls=lambda d: d.label.map({0: "Struggle", 1: "Forced"}))
    nor = own[(own.label == 2) & ~own.subject_id.str.startswith("M")]

    rows = []
    for k in KS:
        for (seed, fold), a in adl.groupby(["seed", "fold"]):
            t = prep(thr[(thr.seed == seed) & (thr.fold == fold)], k)
            n = prep(nor[(nor.seed == seed) & (nor.fold == fold)], k)
            e = prep(a, k); w = e[e.activity == "WAL"]
            tm = t.groupby("key").agg(mx=("score", "max"), cls=("cls", "first"))
            for th in THETAS:
                rows.append(dict(k=k, seed=seed, fold=fold, theta=th,
                                 rec_total=len(tm), rec_detected=int((tm.mx >= th).sum()),
                                 struggle_total=int((tm.cls == "Struggle").sum()), struggle_detected=int(((tm.mx >= th) & (tm.cls == "Struggle")).sum()),
                                 forced_total=int((tm.cls == "Forced").sum()), forced_detected=int(((tm.mx >= th) & (tm.cls == "Forced")).sum()),
                                 adl_alerts=onsets(e, th), adl_hours=len(e) / 3600,
                                 walk_alerts=onsets(w, th), walk_hours=len(w) / 3600,
                                 own_normal_alerts=onsets(n, th) if len(n) else 0, own_normal_hours=len(n) / 3600))
        print(f"k={k} done", flush=True)
    cur = pd.DataFrame(rows); cur.to_csv(out / "operating_point_curve.csv", index=False)

    pd.set_option("display.width", 220)
    sel = []
    for k in KS:
        for seed in range(3):
            c = cur[(cur.k == k) & (cur.seed == seed)]
            for target in TARGETS:
                for fold in sorted(c.fold.unique()):
                    o = c[c.fold != fold].groupby("theta")[["adl_alerts", "adl_hours"]].sum()
                    ok = o[o.adl_alerts / o.adl_hours <= target]
                    th = ok.index.min() if len(ok) else THETAS.max()
                    r = c[(c.fold == fold) & (c.theta == th)].iloc[0].to_dict()
                    sel.append(dict(r, target=target, chosen_theta=th))
    sel = pd.DataFrame(sel); sel.to_csv(out / "operating_point_selected.csv", index=False)

    g = sel.groupby(["k", "target"])
    tab = pd.DataFrame({
        "theta(mean)": g.chosen_theta.mean(),
        "detect_all": g.rec_detected.sum() / g.rec_total.sum(),
        "detect_Struggle": g.struggle_detected.sum() / g.struggle_total.sum(),
        "detect_Forced": g.forced_detected.sum() / g.forced_total.sum(),
        "false/h everyday": g.adl_alerts.sum() / g.adl_hours.sum(),
        "false/h walking": g.walk_alerts.sum() / g.walk_hours.sum(),
        "false/h own Normal": g.own_normal_alerts.sum() / g.own_normal_hours.sum()}).round(3)
    print("\n=== Threshold chosen on the other folds, applied to the held-out fold; pooled over 6 folds x 3 seeds ===")
    print("(target = wanted false alerts per hour of everyday activity; detect = share of own threat recordings with >= 1 alert)")
    print(tab.to_string())
    print("\nRecordings per seed:", int(cur[(cur.k == 1) & (cur.theta == THETAS[0]) & (cur.seed == 0)].rec_total.sum()),
          "| everyday hours per seed: %.1f" % cur[(cur.k == 1) & (cur.theta == THETAS[0]) & (cur.seed == 0)].adl_hours.sum())
    sd = sel.groupby(["k", "target", "seed"]).apply(lambda d: d.rec_detected.sum() / d.rec_total.sum(), include_groups=False).groupby(["k", "target"]).std().round(3)
    print("\nStd over seeds of detect_all:\n", sd.unstack("target").to_string())
    sys.stdout = sys.stdout.o


if __name__ == "__main__":
    main()
