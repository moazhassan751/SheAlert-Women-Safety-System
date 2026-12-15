"""Motion: does data augmentation raise the honest stream-level result? (2026-12-14)

Question: section 22 of outputs/findings.md gives 69.4 % threats and 96.1 % falls caught at the 6 false alarms per hour
budget (nested selection, best of RF/CNN/LSTM). Does training on augmented copies of the windows raise this?

Everything is IDENTICAL to src/motion_stream_experiment.py (setup D data, folds, seeds, the 1000 MobiAct everyday
training windows, the stream replay, the alarm rules and the NESTED selection) except one thing: each fold's TRAINING
windows get `copies` augmented copies made with the transforms of src/augment.py. Copies are made from training windows
only; the held-out people are never augmented and are replayed exactly as in section 22 (the stream table is checked
row by row against the saved one, and the saved section 22 predictions are reused, not retrained).

Candidates, fixed BEFORE the run (nothing is re-tuned on the held-out folds afterwards):
  rf_aug        random forest, 2 copies of every training window, the config.yaml augment settings
  rf_augstrong  random forest, 2 copies, stronger settings (STRONG below)
  lstm_aug      LSTM, 2 copies, the config.yaml augment settings (the same copies as rf_aug)
  rf_rep        random forest WITHOUT augmentation: only checks that this script reproduces the saved section 22 forest;
                it is never a candidate
The models read rotation-invariant inputs, so the rotation transform changes nothing; jitter, scaling, magnitude warp,
time warp, time shift and (STRONG only) window slice do.

Reported (nested = setting chosen on the other folds, scored on the held-out fold, pooled): the section 22 pool (must
reproduce 69.4 % / 96.1 %), the section 22 pool + augmented models, and the augmented models alone.

Run from shealert_motion_pipeline/ (needs the same data as section 22):
  python -m src.motion_aug_experiment --models rf_rep rf_aug rf_augstrong     # forests, about 20-30 min
  python -m src.motion_aug_experiment --models lstm_aug --add                  # LSTM, about 1.5-2 h on a laptop CPU
  python -m src.motion_aug_experiment --from-oof                               # analysis only, from saved predictions
Writes outputs/motion_aug/: motion_aug_log.txt, motion_aug_oof.npz (held-out predictions of the new models),
motion_aug_pools.csv (nested results per candidate pool), motion_aug_checks.json and the motion_stream_*.csv/json
tables of src.motion_stream_experiment.analyse for the merged pool.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import motion_stream_experiment as mse
from .augment import Augmenter, jitter, magnitude_warp, rotation, scaling, time_warp, window_slice

STRONG = dict(p_each=0.7,
              jitter=dict(enabled=True, sigma_frac=0.10),
              scaling=dict(enabled=True, low=0.8, high=1.2, around_mean=True),
              rotation=dict(enabled=True, max_deg=15.0),
              time_warp=dict(enabled=True, sigma=0.25, knots=4),
              magnitude_warp=dict(enabled=True, sigma=0.25, knots=4, around_mean=True),
              time_shift=dict(enabled=True, max_samples=25),
              window_slice=dict(enabled=True, min_ratio=0.8))
SPECS = {                      # name -> (model kind, augment settings, copies per training window)
    "rf_rep": ("rf", None, 0),
    "rf_aug": ("rf", "config", 2),
    "rf_augstrong": ("rf", "strong", 2),
    "lstm_aug": ("lstm", "config", 2),
}
CHECK_ONLY = {"rf_rep"}
AUG_OOF = "motion_aug_oof.npz"
POOL_BUDGETS = [6.0, 20.0]


# ----------------------------------------------------------------------------------------------- augmentation
def augment_copy(aug, x=None, rec_id=None, start=None):
    """One augmented copy of a 100 x 6 window, with the transforms and order of Augmenter.make.
    Own and MobiAct-fall windows (rec_id given) may be re-cropped from their parent recording (time shift);
    MobiAct everyday windows have no parent recording here (pass x), so they get every transform except the time shift."""
    if rec_id is not None:
        return aug.make(rec_id, int(start))[0]
    c, rng, p = aug.cfg, aug.rng, aug.cfg["p_each"]
    x, applied = np.asarray(x, np.float64), []

    def use(k):
        return bool(c[k]["enabled"]) and bool(rng.random() < p)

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
    if c["jitter"]["enabled"] and (use("jitter") or not applied):
        x = jitter(x, rng, c["jitter"]["sigma_frac"], aug.ch_std)
    return x.astype(np.float32)


def make_copies(aug, meta, tr, Xadl, ia, copies):
    """`copies` augmented copies of every training window, in the order [own + fall windows (meta rows tr), MobiAct
    everyday windows (Xadl rows ia)] repeated `copies` times, so the labels are the original labels tiled."""
    if copies <= 0:
        return np.zeros((0,) + Xadl.shape[1:], np.float32)
    rows = list(meta.loc[tr, ["rec_id", "start"]].itertuples(index=False, name=None))
    out = []
    for _ in range(copies):
        out += [augment_copy(aug, rec_id=r, start=s) for r, s in rows]
        out += [augment_copy(aug, x=Xadl[j]) for j in ia]
    return np.stack(out).astype(np.float32)


def augment_cfgs(cfg):
    strong = copy.deepcopy(cfg); strong["augment"] = {**cfg["augment"], **copy.deepcopy(STRONG)}
    return {"config": cfg, "strong": strong}


# ----------------------------------------------------------------------------------------------- data + training
def load_data_with_recs(cfg4):
    """mse.load_data plus the parent recordings (needed for the time-shift transform)."""
    from .fall_experiment import load_adl_windows, load_fall_recs
    from .windowing import load_recordings, make_windows
    recs = load_recordings(cfg4); frecs, _ = load_fall_recs(cfg4); recs.update(frecs)
    X, meta = make_windows(cfg4, recs)
    Xadl, madl = load_adl_windows(cfg4)
    Xs, ms = mse.load_adl_streams(cfg4)
    return dict(recs=recs, X=X, meta=meta, Xadl=Xadl, madl=madl, Xs=Xs, ms=ms)


def run_training(cfg, cfg4, data, names, n_seeds=3, epochs=None, log=print):
    """Setup D training per fold/seed with augmented copies added to the TRAINING side; returns (table, probs) of the
    held-out stream windows, in the same row order as mse.run_training."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.utils.class_weight import compute_class_weight
    from .baseline import invariant_channels, window_features
    from .fall_experiment import folds, sample_adl
    classes = cfg4["classes"]; nid = classes.index("Normal"); nc = cfg["nn"]
    epochs = epochs or nc["epochs"]
    recs, X, meta, Xadl, madl, Xs, ms = (data[k] for k in ["recs", "X", "meta", "Xadl", "madl", "Xs", "ms"])
    meta = meta.reset_index(drop=True); ms = ms.reset_index(drop=True)
    widx = meta.groupby("rec_id").start.rank(method="first").astype(int) - 1
    kinds = {SPECS[n][0] for n in names}
    if "rf" in kinds:
        F, Fadl, Fs = (window_features(a, kind="invariant") for a in (X, Xadl, Xs))
    if "lstm" in kinds:
        from .nn_baseline import build_model
        C, Cadl, Cs = (invariant_channels(a) for a in (X, Xadl, Xs))
    acfg = augment_cfgs(cfg)
    tables, probs = [], {(n, s): [] for n in names for s in range(n_seeds)}
    for subj, group, tr, te in folds(meta, cfg4):
        recs_te = set(meta.loc[te, "rec_id"])
        held = set(meta.loc[te, "subject_id"])
        s_idx = meta.index[meta.rec_id.isin(recs_te)].to_numpy()
        a_idx = ms.index[ms.subject_id.isin(group)].to_numpy()
        own = meta.loc[s_idx]
        tables.append(pd.concat([
            pd.DataFrame(dict(fold=subj, rec_id=own.rec_id.to_numpy(), subject_id=own.subject_id.to_numpy(), kind=own.cls.map(mse.KIND).to_numpy(),
                              scenario=own.scenario.to_numpy(), widx=widx.loc[s_idx].to_numpy(), label=own.label.to_numpy(),
                              in_te=np.isin(s_idx, te))),
            pd.DataFrame(dict(fold=subj, rec_id=ms.loc[a_idx, "rec_id"].to_numpy(), subject_id=ms.loc[a_idx, "subject_id"].to_numpy(), kind="adl",
                              scenario=ms.loc[a_idx, "scenario"].to_numpy(), widx=ms.loc[a_idx, "widx"].to_numpy(), label=nid, in_te=False))],
            ignore_index=True))
        for seed in range(n_seeds):
            ia = sample_adl(madl, set(meta.loc[tr, "subject_id"]) - group, mse.N_ADL, np.random.default_rng(1000 * seed + int(subj[1:])))
            assert set(madl.loc[ia, "subject_id"]).isdisjoint(group)
            # copies come only from these training people: never from anyone held out in this fold
            assert set(meta.loc[tr, "subject_id"]).isdisjoint(held | group)
            y0 = np.concatenate([meta.loc[tr, "label"].to_numpy(), np.full(len(ia), nid)])
            cache = {}
            for name in names:
                kind, akey, ncopy = SPECS[name]
                if ncopy and (akey, ncopy) not in cache:
                    X0 = np.concatenate([X[tr], Xadl[ia]])
                    aug = Augmenter(acfg[akey], recs, X0.reshape(-1, X0.shape[2]).std(0),
                                    seed=cfg["augment"]["seed"] + 1000 * seed + int(subj[1:]) + (500 if akey == "strong" else 0))
                    cache[(akey, ncopy)] = make_copies(aug, meta, tr, Xadl, ia, ncopy)
                Xa = cache[(akey, ncopy)] if ncopy else None
                ytr = np.concatenate([y0] * (1 + ncopy))
                if kind == "rf":
                    Ftr = np.concatenate([F[tr], Fadl[ia]] + ([window_features(Xa, kind="invariant")] if ncopy else []))
                    clf = RandomForestClassifier(random_state=seed, class_weight="balanced", **cfg["baseline"]["rf"])
                    clf.fit(Ftr, ytr)
                    P = np.zeros((len(s_idx) + len(a_idx), len(classes)))
                    P[:, clf.classes_] = clf.predict_proba(np.concatenate([F[s_idx], Fs[a_idx]]))
                else:
                    Ctr = np.concatenate([C[tr], Cadl[ia]] + ([invariant_channels(Xa)] if ncopy else []))
                    mu, sd = Ctr.reshape(-1, 6).mean(0), Ctr.reshape(-1, 6).std(0) + 1e-6
                    present = np.unique(ytr)
                    cw = dict(zip(present, compute_class_weight("balanced", classes=present, y=ytr)))
                    mdl = build_model(kind, len(classes), seed)
                    mdl.fit((Ctr - mu) / sd, ytr, epochs=epochs, batch_size=nc["batch_size"], class_weight=cw, verbose=0)
                    P = mdl.predict((np.concatenate([C[s_idx], Cs[a_idx]]) - mu) / sd, verbose=0, batch_size=512)
                probs[(name, seed)].append(P.astype(np.float32))
            log(f"fold {subj} seed {seed}: trained {', '.join(names)} on {len(y0)} windows + augmented copies; "
                f"{len(s_idx)} own/fall + {len(a_idx)} everyday stream windows predicted")
    return pd.concat(tables, ignore_index=True), {k: np.concatenate(v) for k, v in probs.items()}


# ----------------------------------------------------------------------------------------------- saving + analysis
def save_aug(out, probs):
    np.savez_compressed(out / AUG_OOF, **{f"{m}__s{s}": P.astype(np.float16) for (m, s), P in probs.items()})
    return round((out / AUG_OOF).stat().st_size / 1e6, 2)


def load_aug(out):
    if not (out / AUG_OOF).exists():
        return {}
    z = np.load(out / AUG_OOF)
    return {(k.split("__s")[0], int(k.split("__s")[1])): z[k].astype(np.float32) for k in z.files}


def same_stream_table(a, b):
    cols = ["fold", "rec_id", "widx", "kind"]
    return len(a) == len(b) and bool((a[cols].astype(str).to_numpy() == b[cols].astype(str).to_numpy()).all())


def pools_of(models):
    """Candidate pools (only models that exist); empty pools are left out."""
    models = set(models)
    is_aug = lambda m: "_aug" in m
    pools = {
        "A. section 22 pool (no augmentation)": [m for m in models if not is_aug(m)],
        "B. section 22 pool + augmented models": sorted(models),
        "C. augmented models only": [m for m in models if is_aug(m)],
        "D. forest, no augmentation": ["rf", "rf_x3seeds"],
        "E. forest, augmented": [m for m in models if m.startswith("rf_aug")],
        "F. LSTM, no augmentation": ["lstm", "lstm_x3seeds"],
        "G. LSTM, augmented": [m for m in models if m.startswith("lstm_aug")],
    }
    return {k: sorted(m for m in v if m in models) for k, v in pools.items() if any(m in models for m in v)}


PAIRS = [("A", "B"), ("D", "E"), ("F", "G")]          # without -> with augmentation


def pool_summary(agg, budgets=POOL_BUDGETS):
    """Nested (held-out) results when the selection may only choose from a given pool of models."""
    rows = []
    for name, pool in pools_of(agg.model.unique()).items():
        picks, nested = mse.nested_select(agg[agg.model.isin(pool)], budgets=list(budgets))
        for r in nested.to_dict("records"):
            chosen = picks[picks.budget == r["budget"]].model.value_counts().to_dict()
            rows.append(dict(pool=name, **r, chosen_models=json.dumps(chosen)))
    return pd.DataFrame(rows)


def per_recording(table, probs, nid, choices, stride_s=1.0, refractory_s=mse.REFRACTORY_S):
    """Outcome of every replayed recording under the setting chosen for its fold.
    choices: {fold: (model, smooth, k, m, thr)}. det = share of seeds with >= 1 alarm (a seed ensemble counts once),
    alarms = mean alarm count over seeds; so the pooled means equal the nested pooled rates of mse.nested_select."""
    seeds = sorted({s for _, s in probs})
    want = {c[0] for c in choices.values()}
    P_by = {}
    for m, s, P in mse.model_probs(probs, seeds):
        if m in want:
            P_by.setdefault(m, []).append(P)
    refr = max(1, int(round(refractory_s / stride_s)))
    t = table.reset_index(drop=True)
    rows = []
    for fold, kind, idx in mse.stream_groups(t):
        model, n, k, m, thr = choices[fold]
        dets, als = [], []
        for P in P_by[model]:
            al = mse.alarm_times(mse.alert_hits(mse.trailing_mean(P[idx], n), nid, thr), k, m, refr)
            dets.append(len(al) > 0); als.append(len(al))
        rows.append(dict(fold=fold, kind=kind, rec_id=t.rec_id.iat[idx[0]], det=float(np.mean(dets)),
                         alarms=float(np.mean(als)), hours=len(idx) * stride_s / 3600))
    return pd.DataFrame(rows)


def paired_difference(table, probs, nid, agg, pool_a, pool_b, budget, stride_s=1.0, n_boot=10000, seed=0):
    """Pool B minus pool A on the SAME held-out recordings (nested choice per fold for each pool).
    95 % intervals: paired bootstrap over recordings (threats, falls) and over everyday recordings (false alarms/h);
    plus the per-person threat differences, because recordings of one person are not independent."""
    out = {}
    for name, pool in (("a", pool_a), ("b", pool_b)):
        picks, _ = mse.nested_select(agg[agg.model.isin(pool)], budgets=[budget])
        out[name] = per_recording(table, probs, nid, {r["held_out_fold"]: tuple(r[c] for c in mse.KEY) for r in picks.to_dict("records")}, stride_s)
    a, b = out["a"], out["b"]
    assert (a.rec_id.to_numpy() == b.rec_id.to_numpy()).all()
    rng = np.random.default_rng(seed)
    res = dict(budget=budget)
    for kind in ("threat", "fall"):
        m = (a.kind == kind).to_numpy()
        d = b.det.to_numpy()[m] - a.det.to_numpy()[m]
        boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
        res.update({f"{kind}_a": a.det[m].mean(), f"{kind}_b": b.det[m].mean(), f"{kind}_diff": d.mean(),
                    f"{kind}_diff_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                    f"{kind}_recs": int(m.sum())})
    m = a.kind.isin(["normal_own", "adl"]).to_numpy()
    ha, aa, ab = a.hours.to_numpy()[m], a.alarms.to_numpy()[m], b.alarms.to_numpy()[m]
    ii = rng.integers(0, m.sum(), (n_boot, m.sum()))
    boot = (ab[ii].sum(1) - aa[ii].sum(1)) / ha[ii].sum(1)
    res.update(fa_per_h_a=aa.sum() / ha.sum(), fa_per_h_b=ab.sum() / ha.sum(), fa_per_h_diff=(ab.sum() - aa.sum()) / ha.sum(),
               fa_per_h_diff_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])
    th = (a.kind == "threat").to_numpy()
    per = pd.DataFrame(dict(fold=a.fold[th], a=a.det[th], b=b.det[th])).groupby("fold").mean()
    res["threat_by_person"] = {f: dict(a=round(float(r.a), 3), b=round(float(r.b), 3)) for f, r in per.iterrows()}
    res["persons_better_same_worse"] = [int((per.b > per.a + 1e-9).sum()), int((abs(per.b - per.a) <= 1e-9).sum()), int((per.b < per.a - 1e-9).sum())]
    return res


class AppendTee:
    def __init__(self, path):
        self.f = open(path, "a"); self.o = sys.stdout

    def write(self, s):
        self.o.write(s); self.f.write(s); self.f.flush()        # long runs: the log file shows progress as it happens

    def flush(self):
        self.o.flush(); self.f.flush()


def main(argv=None):
    from .config import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["rf_rep", "rf_aug", "rf_augstrong"], choices=list(SPECS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--add", action="store_true", help="keep the augmented predictions saved by an earlier run and add these")
    ap.add_argument("--from-oof", action="store_true", help="skip training; analyse the saved predictions")
    a = ap.parse_args(argv)
    cfg = load_config()
    cfg4 = copy.deepcopy(cfg); cfg4["classes"] = list(cfg["final_model"]["classes"])
    base_out = Path(cfg["paths"]["output_dir"]); out = base_out / "motion_aug"; out.mkdir(exist_ok=True)
    stride_s = cfg["windowing"]["stride"] / cfg["preprocess"]["target_hz"]
    sys.stdout = AppendTee(out / "motion_aug_log.txt")
    try:
        print(f"\n######## run: {' '.join(argv if argv is not None else sys.argv[1:]) or '(defaults)'}")
        table, old = mse.load_oof(base_out)
        print(f"section 22 predictions loaded: {len(table)} stream windows, models/seeds {sorted(old)}")
        checks_path = out / "motion_aug_checks.json"
        checks = json.loads(checks_path.read_text()) if checks_path.exists() else {}
        if a.from_oof:
            new = load_aug(out)
        else:
            data = load_data_with_recs(cfg4)
            t_new, trained = run_training(cfg, cfg4, data, a.models, a.seeds)
            ok = same_stream_table(t_new, table)
            checks["stream_table_identical_to_section22"] = ok
            assert ok, "the held-out stream windows differ from section 22: results would not be comparable"
            for s in range(a.seeds):
                if ("rf_rep", s) in trained:
                    d = float(np.abs(trained[("rf_rep", s)] - old[("rf", s)]).max())
                    checks[f"rf_rep_seed{s}_max_abs_diff_vs_saved_rf"] = d
                    print(f"check: forest without augmentation, seed {s}: max |p - saved section 22 p| = {d:.4f} (float16 rounding ~1e-3)")
            new = load_aug(out) if a.add else {}
            new.update(trained)
            print(f"saved augmented-model predictions: {save_aug(out, new)} MB")
        checks_path.write_text(json.dumps(checks, indent=1))
        probs = dict(old); probs.update({k: v for k, v in new.items() if k[0] not in CHECK_ONLY})
        print(f"analysing models/seeds {sorted(probs)}")
        wres, agg, picks, nested, rec = mse.analyse(table, probs, cfg4["classes"], stride_s, out)
        pools = pool_summary(agg)
        pools.to_csv(out / "motion_aug_pools.csv", index=False)
        pd.set_option("display.width", 240)
        print("\n=== 6. Does augmentation help? Nested (held-out) result when the selection may only use each pool ===")
        print(pools[["pool", "budget", "threat_recall", "fall_recall", "fa_per_h_everyday", "fa_per_h_mobiact", "fa_per_h_own_normal", "chosen_models"]]
              .round(3).to_string(index=False))
        named = pools_of(agg.model.unique()); by_letter = {k.split(".")[0]: k for k in named}
        paired = []
        print("\n=== 7. Paired check on the SAME held-out recordings: with minus without augmentation (95 % bootstrap intervals) ===")
        for la, lb in PAIRS:
            if la not in by_letter or lb not in by_letter:
                continue
            for b in POOL_BUDGETS:
                r = paired_difference(table, probs, cfg4["classes"].index("Normal"), agg, named[by_letter[la]], named[by_letter[lb]], b, stride_s)
                r = dict(without=by_letter[la], with_=by_letter[lb], **r); paired.append(r)
                ci = lambda k: f"[{100 * r[k][0]:+.1f}, {100 * r[k][1]:+.1f}]"
                print(f"{la} -> {lb}, budget {b:g}/h: threats {100 * r['threat_a']:.1f} -> {100 * r['threat_b']:.1f} % "
                      f"(diff {100 * r['threat_diff']:+.1f}, CI {ci('threat_diff_ci95')}); falls {100 * r['fall_a']:.1f} -> {100 * r['fall_b']:.1f} % "
                      f"(diff {100 * r['fall_diff']:+.1f}, CI {ci('fall_diff_ci95')}); everyday false alarms/h {r['fa_per_h_a']:.1f} -> {r['fa_per_h_b']:.1f} "
                      f"(CI [{r['fa_per_h_diff_ci95'][0]:+.1f}, {r['fa_per_h_diff_ci95'][1]:+.1f}]); people better/same/worse on threats {r['persons_better_same_worse']}")
        (out / "motion_aug_paired.json").write_text(json.dumps(paired, indent=1, default=float))
    finally:
        sys.stdout.f.close(); sys.stdout = sys.stdout.o


if __name__ == "__main__":
    main()
