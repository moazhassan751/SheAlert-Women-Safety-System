"""Experiment: add Fall (MobiAct) as a 4th class and check whether the model learns the fall or a shortcut.

Does NOT change the 3-class pipeline or its results. Writes only new files:
  outputs/fall_experiment_results.csv     per fold / seed / feature kind
  outputs/fall_experiment_confusion.csv   summed confusion matrices (rows = true, cols = predicted)
  outputs/fall_experiment_adl_check.csv   MobiAct everyday activities of held-out people: share predicted Fall
  outputs/fall_experiment_log.txt         printed summary

Folds: the same 6 paired leave-one-subject-out folds as the baseline (own S01-S08 people), and in addition the
64 MobiAct people are split into 6 fixed groups (sorted id, i % 6); fold k also holds out MobiAct group k.
Nobody in a test set is in the training set. Random forest, same settings as the baseline, no augmentation
(augmentation gave no measurable gain in the 3-class baseline).

Shortcut checks
  1. Orientation: Fall recall split by phone orientation (gravity +y vs other) of the held-out fall recordings.
  2. Gravity-only probe: a forest that sees ONLY the mean accelerometer vector (phone orientation) tries to
     separate Fall from the rest. High score = orientation alone gives Fall away in this data.
  3. Dataset: everyday activities (walking, jumping, sitting down, ...) recorded in MobiAct by the held-out
     people. If the model learned "MobiAct phone = Fall", many of these would be predicted Fall.

Option --adl-sizes N ...: add N MobiAct everyday-activity windows (spread evenly over activities, only from
people who are in that fold's training set) to training as Normal. Outputs then get the suffix "_adl".

Run: python -m src.fall_experiment                                   (Fall only, first experiment)
     python -m src.fall_experiment --adl-sizes 0 1000 3000 --features invariant
"""
import argparse
import copy
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score

from .baseline import window_features
from .config import ROOT, load_config
from .ingest_mobiact import label_span, load_annotated, parse_name
from .splits import grouped_folds
from .windowing import event_fraction, load_recordings, make_windows

ADL_CODES = ["WAL", "STD", "JOG", "JUM", "STU", "STN", "SCH", "SIT", "CHU", "CSI", "CSO"]
ADL_TRIALS_PER_PERSON = 6        # all trials (MobiAct has at most 6); long activities are capped at max_windows_per_recording
FEATURE_KINDS = ["invariant", "full"]


class Tee:
    def __init__(self, path):
        self.f = open(path, "w"); self.o = sys.stdout

    def write(self, s):
        self.o.write(s); self.f.write(s)

    def flush(self):
        self.o.flush(); self.f.flush()


def load_fall_recs(cfg):
    qc = pd.read_csv(ROOT / cfg["mobiact"]["qc_table"])
    d = ROOT / cfg["mobiact"]["processed_dir"]
    recs = {r["rec_id"]: dict(x=np.load(d / f"{r['rec_id']}.npy"), t0=float(r["t0"]), ev_start=float(r["fall_start_s"]),
                              ev_end=float(r["fall_end_s"]), subject_id=r["subject_id"], cls="Fall", scenario=r["fall_type"],
                              trial=int(r["trial"])) for r in qc.to_dict("records")}
    return recs, qc.set_index("rec_id")


def _adl_windows(args):
    cfg, path = args
    code, sid, _, trial = parse_name(path, cfg["mobiact"]["subject_prefix"])
    x, t0, _, d, _ = load_annotated(path, cfg["preprocess"])
    es, ee, _ = label_span(d, code)
    if np.isnan(es):
        return [], []
    w, hz = cfg["windowing"], cfg["preprocess"]["target_hz"]
    starts = [s for s in range(0, len(x) - w["size"] + 1, w["stride"])
              if event_fraction(t0, s, w["size"], hz, es, ee) >= w["min_event_fraction"]]
    cap = w["max_windows_per_recording"]
    if len(starts) > cap:
        starts = [starts[i] for i in np.linspace(0, len(starts) - 1, cap).round().astype(int)]
    return [x[s:s + w["size"]] for s in starts], [dict(subject_id=sid, activity=code, trial=trial, start=s) for s in starts]


def load_adl_windows(cfg):
    base = ROOT / cfg["mobiact"]["annotated_dir"]
    jobs = []
    for code in ADL_CODES:
        for f in sorted((base / code).glob(f"{code}_*_annotated.csv")):
            if parse_name(f, "M")[3] <= ADL_TRIALS_PER_PERSON:
                jobs.append((cfg, f))
    W, M = [], []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for w_, m_ in ex.map(_adl_windows, jobs, chunksize=8):
            W += w_; M += m_
    return np.stack(W).astype(np.float32), pd.DataFrame(M)


def folds(meta, cfg):
    own = meta[~meta.subject_id.str.startswith(cfg["mobiact"]["subject_prefix"])]
    mob = meta[meta.kept & meta.subject_id.str.startswith(cfg["mobiact"]["subject_prefix"])]
    msubj = sorted(mob.subject_id.unique())
    for k, (fold, tr, te) in enumerate(grouped_folds(own, cfg)):
        group = set(msubj[k::6])
        mte = mob.index[mob.subject_id.isin(group)].to_numpy()
        mtr = mob.index[~mob.subject_id.isin(group)].to_numpy()
        held = set(fold["held_out"]) | group
        tr, te = np.concatenate([tr, mtr]), np.concatenate([te, mte])
        assert set(meta.loc[tr, "subject_id"]).isdisjoint(held)
        yield fold["threat_subject"], group, tr, te


def sample_adl(madl, allowed, size, rng):
    """Indices of up to `size` ADL windows from people in `allowed`, spread evenly over activities
    (an activity with too few windows gives all it has; the rest of the budget goes to the others)."""
    pool = madl[madl.subject_id.isin(allowed)]
    if size <= 0 or pool.empty:
        return np.array([], int)
    groups = {a: rng.permutation(g.index.to_numpy()) for a, g in pool.groupby("activity")}
    take, left = {a: 0 for a in groups}, size
    while left > 0:
        open_ = [a for a in groups if take[a] < len(groups[a])]
        if not open_:
            break
        q = max(1, left // len(open_))
        for a in open_:
            k = min(q, len(groups[a]) - take[a], left); take[a] += k; left -= k
    return np.concatenate([groups[a][:take[a]] for a in groups])


def main(cfg=None, adl_sizes=(0,), kinds=FEATURE_KINDS):
    cfg = cfg or load_config()
    out = Path(cfg["paths"]["output_dir"])
    tag = "" if tuple(adl_sizes) == (0,) else "_adl"
    sys.stdout = Tee(out / f"fall_experiment{tag}_log.txt")
    cfg4 = copy.deepcopy(cfg); cfg4["classes"] = list(cfg["classes"]) + ["Fall"]
    names = cfg4["classes"]; fid, nid = names.index("Fall"), names.index("Normal")

    recs = load_recordings(cfg4)
    frecs, fqc = load_fall_recs(cfg4)
    recs.update(frecs)
    X, meta = make_windows(cfg4, recs)
    kept = meta[meta.kept]
    print("Kept windows per class:", kept.label_name.value_counts().reindex(names).to_dict(),
          f"  (own people: {kept[~kept.subject_id.str.startswith('M')].subject_id.nunique()}, MobiAct people: {kept[kept.subject_id.str.startswith('M')].subject_id.nunique()})")
    upright = meta.rec_id.map(lambda r: fqc.gravity_axis.get(r, "") == "+y")

    print("Loading MobiAct everyday activities for the dataset check ...")
    Xadl, madl = load_adl_windows(cfg4)
    print(f"  {len(madl)} ADL windows from {madl.subject_id.nunique()} MobiAct people")

    b = cfg["baseline"]
    print("  ADL windows per activity:", madl.activity.value_counts().to_dict())
    rows, adl_rows, conf = [], [], {(k, n): np.zeros((4, 4), int) for k in kinds for n in adl_sizes}
    for kind in kinds:
        F, Fadl = window_features(X, kind=kind), window_features(Xadl, kind=kind)
        for n_adl, seed in [(n, s) for n in adl_sizes for s in range(b["n_seeds"])]:
            for subj, group, tr, te in folds(meta, cfg4):
                train_people = set(meta.loc[tr, "subject_id"])
                ia = sample_adl(madl, train_people - group, n_adl, np.random.default_rng(1000 * seed + int(subj[1:])))
                assert set(madl.loc[ia, "subject_id"]).isdisjoint(group)
                Ftr = np.concatenate([F[tr], Fadl[ia]])
                ytr = np.concatenate([meta.loc[tr, "label"].to_numpy(), np.full(len(ia), nid)])
                clf = RandomForestClassifier(random_state=seed, **b["rf"]).fit(Ftr, ytr)
                y, p = meta.loc[te, "label"].to_numpy(), clf.predict(F[te])
                if seed == 0:
                    conf[(kind, n_adl)] += confusion_matrix(y, p, labels=range(4))
                own = ~meta.loc[te, "subject_id"].str.startswith("M").to_numpy()
                isf = y == fid; up = upright.loc[te].to_numpy()
                rec = recall_score(y, p, labels=range(4), average=None, zero_division=0)
                rate = lambda m, c: float((p[m] == c).mean()) if m.any() else np.nan
                rows.append(dict(features=kind, adl_train=n_adl, n_adl_used=len(ia), seed=seed, test_subject=subj, macro_f1_4class=f1_score(y, p, average="macro"),
                                 macro_f1_own3=f1_score(y[own], p[own], labels=[0, 1, 2], average="macro", zero_division=0),
                                 binary_macro_f1=f1_score(y != nid, p != nid, average="macro"),
                                 **{f"recall_{n}": r for n, r in zip(names, rec)},
                                 fall_recall_plus_y=rate(isf & up, fid), fall_recall_other=rate(isf & ~up, fid),
                                 normal_to_fall=rate(y == nid, fid), struggle_to_fall=rate(y == 0, fid), forced_to_fall=rate(y == 1, fid),
                                 own_threat_to_fall=rate(own & (y != nid), fid)))
                m = madl.subject_id.isin(group).to_numpy()
                pa = clf.predict(Fadl[m])
                for act, g in madl[m].assign(pred=pa).groupby("activity"):
                    adl_rows.append(dict(features=kind, adl_train=n_adl, seed=seed, test_subject=subj, activity=act, n=len(g),
                                         **{f"pred_{n}": float((g.pred == i).mean()) for i, n in enumerate(names)}))
            print(f"  {kind} adl_train={n_adl} seed {seed} done")

    # gravity-only probe: Fall vs rest from the mean accelerometer vector alone
    G = X[:, :, :3].mean(1)
    probe = []
    for subj, group, tr, te in folds(meta, cfg4):
        clf = RandomForestClassifier(random_state=0, **b["rf"]).fit(G[tr], meta.loc[tr, "label"].to_numpy() == fid)
        probe.append(balanced_accuracy_score(meta.loc[te, "label"].to_numpy() == fid, clf.predict(G[te])))

    res, adl = pd.DataFrame(rows), pd.DataFrame(adl_rows)
    res.to_csv(out / f"fall_experiment{tag}_results.csv", index=False); adl.to_csv(out / f"fall_experiment{tag}_adl_check.csv", index=False)
    pd.concat({k: pd.DataFrame(v, index=[f"true_{n}" for n in names], columns=[f"pred_{n}" for n in names]) for k, v in conf.items()},
              names=["features", "adl_train"]).to_csv(out / f"fall_experiment{tag}_confusion.csv")
    g = ["features", "adl_train"]

    pd.set_option("display.width", 220)
    print("\n=== Mean over 6 folds x 3 seeds ===")
    cols = ["macro_f1_4class", "macro_f1_own3", "binary_macro_f1"] + [f"recall_{n}" for n in names]
    print(res.groupby(g)[cols].mean().round(3).T.to_string())
    print("\n4-class macro-F1 per fold (mean over seeds):")
    print(res.groupby(["test_subject"] + g).macro_f1_4class.mean().unstack(g).round(3).to_string())
    print("\n=== Shortcut check 1: orientation ===")
    print(res.groupby(g)[["fall_recall_plus_y", "fall_recall_other", "normal_to_fall", "struggle_to_fall", "forced_to_fall"]].mean().round(3).to_string())
    print(f"\n=== Shortcut check 2: gravity-only probe (Fall vs rest, balanced accuracy, 0.5 = chance) ===\n  mean {np.mean(probe):.3f}  per fold {np.round(probe, 3).tolist()}")
    print("\n=== Shortcut check 3: MobiAct everyday activities of held-out people (share predicted as each class) ===")
    print(adl.groupby(g + ["activity"])[[f"pred_{n}" for n in names]].mean().round(3).to_string())
    print("\nMobiAct everyday activities, all together (share predicted Normal / Fall):")
    print(adl.assign(wn=adl.n * adl.pred_Normal, wf=adl.n * adl.pred_Fall).groupby(g)[["n", "wn", "wf"]].sum().pipe(lambda d: pd.DataFrame({"pred_Normal": d.wn / d.n, "pred_Fall": d.wf / d.n})).round(3).to_string())
    print("\nConfusion matrices (seed 0, summed over folds; rows = true):")
    for k, v in conf.items():
        print(f"[features={k[0]}, adl_train={k[1]}]\n", pd.DataFrame(v, index=names, columns=names).to_string())
    sys.stdout = sys.stdout.o
    return res, adl


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None)
    ap.add_argument("--adl-sizes", type=int, nargs="+", default=[0], help="MobiAct everyday-activity windows added as Normal to each training fold")
    ap.add_argument("--features", nargs="+", default=FEATURE_KINDS)
    a = ap.parse_args()
    main(load_config(a.config), adl_sizes=a.adl_sizes, kinds=a.features)
