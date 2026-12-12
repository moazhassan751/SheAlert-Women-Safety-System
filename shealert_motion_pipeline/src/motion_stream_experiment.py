"""Motion: better alerting WITHOUT new recordings - stream replay, smoothing, k-of-m alarm rules and model ensembles.

Why: the window-level score (LSTM Normal-vs-threat macro-F1 0.808, setup D) is not what the app experiences. The app
sees one window per second and raises an alarm. Two cheap levers were never measured: (1) an alarm RULE over several
windows (trailing mean of probabilities, "k of the last m windows", a threshold on p(not Normal), a 10 s refractory
period, as in the audio demo), and (2) averaging the RF, CNN and LSTM that already exist.

Training is IDENTICAL to setup D (src/placement_experiment.py D_balanced for the RF, src/nn_final_experiment.py for
the CNN/LSTM): 4 classes, own data + MobiAct falls + 1000 MobiAct everyday windows as Normal (training people only),
same folds, same seeds, same sample_adl RNG. The window-level table must reproduce the known numbers (sanity check).

New evaluation: every held-out RECORDING is replayed as a stream of ALL its windows (stride 1 s; the calm edges and
the windows dropped by the per-recording cap included; MobiAct falls include standing before and lying after the
fall; MobiAct everyday activities are replayed in full, not only the labelled span):
  threat recall      share of held-out own Struggle/Forced recordings with >= 1 alarm
  fall recall        share of held-out MobiAct fall recordings with >= 1 alarm
  false alarms / h   alarms on held-out everyday motion: own Normal recordings + MobiAct everyday recordings
An alarm = any non-Normal class (what the fusion module consumes). Motion never sends an SOS alone.

Selection is NESTED over the 6 folds: for each fold the alarm setting is chosen on the other 5 folds only (best mean
of threat and fall recall with everyday false alarms <= a budget), then scored once on the held-out fold. The pooled
held-out result is the honest estimate; the setting chosen on all folds is the one to deploy.

Per-window held-out probabilities are saved (outputs/motion_stream_oof.npz + motion_stream_oof_table.csv.gz), so the
analysis can be re-run on a machine without the motion data:  python -m src.motion_stream_experiment --from-oof

Run (needs data/processed/... and the MobiAct annotated CSVs; about 1-2 h on a laptop CPU with 3 seeds):
  python -m src.motion_stream_experiment                 # train + evaluate, 3 seeds, rf cnn lstm
  python -m src.motion_stream_experiment --seeds 1       # quicker
  python -m src.motion_stream_experiment --from-oof      # analysis only, from the saved predictions
Writes outputs/motion_stream_{log.txt, window_results.csv, event_counts.csv, selection.csv, recommendation.json}.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import argparse
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

BASE_MODELS = ["rf", "cnn", "lstm"]
ALL_MODELS = BASE_MODELS + ["ae"]          # ae = LSTM autoencoder trained on Normal only (anomaly detector)
ENSEMBLES = {"cnn+lstm": ["cnn", "lstm"], "rf+cnn+lstm": ["rf", "cnn", "lstm"]}
SMOOTH = [1, 3]                                   # trailing mean of class probabilities over n windows
RULES = [(1, 1), (2, 3), (3, 3)]                  # alarm when k of the last m windows pass
THRESHOLDS = ["argmax", "0.5", "0.6", "0.7", "0.8", "0.9", "0.95", "0.99"]   # "argmax" = top class is not Normal (current behaviour)
REFRACTORY_S = 10.0
BUDGETS = [60.0, 20.0, 6.0]                       # everyday false alarms per hour allowed during selection
BASELINE = dict(model="lstm", smooth=1, k=1, m=1, thr="argmax")   # what the app does today: every non-Normal window
KEY = ["model", "smooth", "k", "m", "thr"]
COUNTS = ["threat_n", "threat_det", "fall_n", "fall_det", "normal_h", "normal_alarms", "adl_h", "adl_alarms",
          "lat_sum", "lat_n"]
N_ADL = 1000
OOF_PROBS, OOF_TABLE = "motion_stream_oof.npz", "motion_stream_oof_table.csv.gz"


# ----------------------------------------------------------------------------------------------- pure alarm logic
def trailing_mean(P, n):
    """Mean of the last n rows (fewer at the start), row by row. P: (T, C)."""
    if n <= 1 or len(P) == 0:
        return P
    c = np.vstack([np.zeros((1, P.shape[1])), np.cumsum(P, 0)])
    t = np.arange(1, len(P) + 1)
    lo = np.maximum(0, t - n)
    return (c[t] - c[lo]) / (t - lo)[:, None]


def alarm_times(hit, k, m, refractory):
    """Indices where >= k of the last m entries of `hit` are True, at least `refractory` steps after the previous alarm."""
    hit = np.asarray(hit, bool)
    if not hit.any():
        return np.array([], int)
    c = np.r_[0, np.cumsum(hit)]
    t = np.arange(1, len(hit) + 1)
    cand = np.flatnonzero(c[t] - c[np.maximum(0, t - m)] >= k)
    out, i = [], 0
    while i < len(cand):
        out.append(cand[i])
        i = np.searchsorted(cand, cand[i] + refractory)
    return np.array(out, int)


def alert_hits(Ps, nid, thr):
    """Per-window 'alert' flag from (smoothed) probabilities: top class not Normal, or p(not Normal) >= thr."""
    if thr == "argmax":
        return Ps.argmax(1) != nid
    return (1.0 - Ps[:, nid]) >= float(thr)


def stream_groups(table):
    """(fold, kind, row indices in time order) for every replayed recording."""
    t = table.reset_index(drop=True)
    order = t.sort_values(["fold", "rec_id", "widx"], kind="stable").index.to_numpy()
    st = t.loc[order]
    return [(f, g.kind.iat[0], g.index.to_numpy()) for (f, _), g in st.groupby(["fold", "rec_id"], sort=False)]


def event_counts(groups, P, nid, stride_s=1.0, refractory_s=REFRACTORY_S, smooths=SMOOTH, rules=RULES, thresholds=THRESHOLDS):
    """Counts per (fold, smooth, k, m, thr) for one probability matrix P (rows aligned with the table)."""
    refr = max(1, int(round(refractory_s / stride_s)))
    acc = {}
    for fold, kind, idx in groups:
        for n in smooths:
            Ps = trailing_mean(P[idx], n)
            for thr in thresholds:
                hit = alert_hits(Ps, nid, thr)
                for k, m in rules:
                    al = alarm_times(hit, k, m, refr)
                    a = acc.setdefault((fold, n, k, m, thr), dict.fromkeys(COUNTS, 0.0))
                    if kind == "threat":
                        a["threat_n"] += 1; a["threat_det"] += len(al) > 0
                        if len(al):
                            a["lat_sum"] += al[0] * stride_s; a["lat_n"] += 1
                    elif kind == "fall":
                        a["fall_n"] += 1; a["fall_det"] += len(al) > 0
                    elif kind == "normal_own":
                        a["normal_h"] += len(idx) * stride_s / 3600; a["normal_alarms"] += len(al)
                    elif kind == "adl":
                        a["adl_h"] += len(idx) * stride_s / 3600; a["adl_alarms"] += len(al)
    return pd.DataFrame([dict(fold=f, smooth=n, k=k, m=m, thr=thr, **v) for (f, n, k, m, thr), v in acc.items()])


def pooled(df):
    """Pooled metrics from summed counts."""
    s = df[COUNTS].sum()
    div = lambda a, b: float(a / b) if b > 0 else float("nan")
    return dict(threat_recall=div(s.threat_det, s.threat_n), threat_recs=int(s.threat_n),
                fall_recall=div(s.fall_det, s.fall_n), fall_recs=int(s.fall_n),
                fa_per_h_everyday=div(s.normal_alarms + s.adl_alarms, s.normal_h + s.adl_h),
                fa_per_h_own_normal=div(s.normal_alarms, s.normal_h), fa_per_h_mobiact=div(s.adl_alarms, s.adl_h),
                everyday_hours=float(s.normal_h + s.adl_h), threat_first_alarm_s=div(s.lat_sum, s.lat_n))


def _score(p):
    return np.nanmean([p["threat_recall"], p["fall_recall"]])


def choose(agg, budget):
    """Best setting in `agg` (rows = settings x folds, counts) under the false-alarm budget; key tuple + its pooled metrics."""
    best = None
    for key, g in agg.groupby(KEY, sort=False):
        p = pooled(g)
        ok = p["fa_per_h_everyday"] <= budget
        # feasible settings: best score, then fewer false alarms; if NOTHING meets the budget: fewest false alarms
        cand = (ok, _score(p) if ok else -p["fa_per_h_everyday"], -p["fa_per_h_everyday"])
        if best is None or cand > best[0]:
            best = (cand, key, p)
    return best[1], best[2]


def nested_select(agg, budgets=BUDGETS):
    """For each fold choose on the other folds, score on that fold. Returns (per-fold choices, pooled held-out rows)."""
    folds_ = sorted(agg.fold.unique())
    picks, summary = [], []
    for b in budgets:
        held = []
        for f in folds_:
            key, ptr = choose(agg[agg.fold != f], b)
            sel = agg[(agg.fold == f) & np.logical_and.reduce([agg[c] == v for c, v in zip(KEY, key)])]
            held.append(sel)
            picks.append(dict(budget=b, held_out_fold=f, **dict(zip(KEY, key)), train_fa_per_h=ptr["fa_per_h_everyday"],
                              train_score=_score(ptr), **{f"heldout_{k}": v for k, v in pooled(sel).items()}))
        summary.append(dict(budget=b, **pooled(pd.concat(held))))
    return pd.DataFrame(picks), pd.DataFrame(summary)


def window_metrics(table, P, names):
    """Window-level scores on the SAME test windows as setup D (rows with in_te)."""
    nid = names.index("Normal")
    rows = []
    for f, g in table[table.in_te].groupby("fold"):
        y, p = g.label.to_numpy(int), P[g.index.to_numpy()].argmax(1)
        own = ~g.subject_id.str.startswith("M").to_numpy()
        rec = recall_score(y, p, labels=range(len(names)), average=None, zero_division=0)
        rows.append(dict(fold=f, macro_f1_4class=f1_score(y, p, average="macro"),
                         macro_f1_own3=f1_score(y[own], p[own], labels=[0, 1, 2], average="macro", zero_division=0),
                         binary_macro_f1=f1_score(y != nid, p != nid, average="macro"),
                         **{f"recall_{n}": r for n, r in zip(names, rec)}))
    return rows


def model_probs(probs, seeds):
    """Yield (model name, seed, P) for base models and ensembles (mean of member probabilities, same seed)."""
    have = sorted({m for m, _ in probs})
    for s in seeds:
        for m in have:
            yield m, s, probs[(m, s)]
        for e, members in ENSEMBLES.items():
            if all((x, s) in probs for x in members):
                yield e, s, np.mean([probs[(x, s)] for x in members], 0)
    if len(seeds) > 1:            # seed ensembles: the same model trained with every seed, averaged (one evaluation, seed -1)
        for m in have:
            yield f"{m}_x{len(seeds)}seeds", -1, np.mean([probs[(m, s)] for s in seeds], 0)
        if {"cnn", "lstm"} <= set(have):
            yield f"cnn+lstm_x{len(seeds)}seeds", -1, np.mean([probs[(x, s)] for x in ("cnn", "lstm") for s in seeds], 0)


def analyse(table, probs, names, stride_s, out, log=print):
    """All evaluation from held-out probabilities. table: one row per replayed window; probs: {(model, seed): (N, C)}."""
    nid = names.index("Normal")
    table = table.reset_index(drop=True)
    seeds = sorted({s for _, s in probs})
    groups = stream_groups(table)
    wrows, crows = [], []
    for m, s, P in model_probs(probs, seeds):
        wrows += [dict(model=m, seed=s, **r) for r in window_metrics(table, P, names)]
        crows.append(event_counts(groups, P, nid, stride_s).assign(model=m, seed=s))
        log(f"  analysed {m} seed {s}")
    wres, counts = pd.DataFrame(wrows), pd.concat(crows, ignore_index=True)
    # a seed ensemble is evaluated once (seed -1), a per-seed model once per seed: weight the ensemble by the number of
    # seeds so every setting carries the same weight per fold when folds are pooled
    counts.loc[counts.seed == -1, COUNTS] *= len(seeds)
    agg = counts.groupby(["fold"] + KEY, as_index=False)[COUNTS].sum()          # seeds summed = averaged rates
    picks, nested = nested_select(agg)

    pd.set_option("display.width", 240)
    cols = ["macro_f1_4class", "macro_f1_own3", "binary_macro_f1"] + [f"recall_{n}" for n in names]
    log("\n=== 1. Window level, same test windows as setup D (mean over folds x seeds) ===")
    log("Sanity check: rf should be close to 0.678 / 0.587 / 0.792 and lstm to 0.687 / 0.615 / 0.808 (findings.md 14, 16).")
    log(wres.groupby("model")[cols].mean().round(3).T.to_string())

    base = agg[np.logical_and.reduce([agg[c] == v for c, v in BASELINE.items()])]
    log("\n=== 2. Stream replay, today's behaviour (LSTM, alarm on every non-Normal window, 10 s refractory) ===")
    log(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in pooled(base).items()}, indent=1))

    log("\n=== 3. HONEST estimate: setting chosen on the other folds, scored on the held-out fold (pooled) ===")
    log(nested.round(3).to_string(index=False))
    log("\nSetting chosen per held-out fold (stable choices = trustworthy rule):")
    log(picks[["budget", "held_out_fold"] + KEY + ["heldout_threat_recall", "heldout_fall_recall", "heldout_fa_per_h_everyday"]].round(3).to_string(index=False))

    rec = dict(note="Deploy the setting chosen on ALL folds; quote the nested (held-out) numbers, not the all-fold ones.",
               baseline=dict(setting=BASELINE, pooled=pooled(base)), budgets=[])
    log("\n=== 4. Setting to deploy per budget (chosen on all folds) and the honest held-out estimate ===")
    for b in BUDGETS:
        key, p_all = choose(agg, b)
        hn = nested[nested.budget == b].iloc[0].to_dict()
        rec["budgets"].append(dict(budget_fa_per_h=b, setting=dict(zip(KEY, [int(v) if isinstance(v, (np.integer,)) else v for v in key])),
                                   all_fold_metrics=p_all, heldout_estimate=hn))
        log(f"budget {b:>4} FA/h: {dict(zip(KEY, key))}  held-out threat {hn['threat_recall']:.3f}  fall {hn['fall_recall']:.3f}  "
            f"everyday FA/h {hn['fa_per_h_everyday']:.1f}")

    front = pd.DataFrame([dict(zip(KEY, key), **pooled(g)) for key, g in agg.groupby(KEY)])   # works on any pandas 2.x
    log("\n=== 5. All settings, pooled over folds (NOT an honest estimate: for reading the trade-off only) ===")
    log(front.sort_values("fa_per_h_everyday")[KEY + ["threat_recall", "fall_recall", "fa_per_h_everyday", "fa_per_h_own_normal", "fa_per_h_mobiact"]]
        .round(3).to_string(index=False))

    out = Path(out)
    wres.to_csv(out / "motion_stream_window_results.csv", index=False)
    counts.to_csv(out / "motion_stream_event_counts.csv", index=False)
    picks.to_csv(out / "motion_stream_selection.csv", index=False)
    (out / "motion_stream_recommendation.json").write_text(json.dumps(rec, indent=1, default=float))
    return wres, agg, picks, nested, rec


# ----------------------------------------------------------------------------------------------- data + training
def build_autoencoder(seed, latent=32):
    """LSTM autoencoder (the originally proposed anomaly detector): encode a 100 x 6 window, rebuild it."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    L = tf.keras.layers
    m = tf.keras.Sequential([L.Input((100, 6)), L.LSTM(64), L.Dense(latent, activation="relu"), L.RepeatVector(100),
                             L.LSTM(64, return_sequences=True), L.TimeDistributed(L.Dense(6))])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return m


def ae_scores_to_probs(err, err_train_normal, n_classes, nid):
    """Anomaly score -> pseudo class probabilities so the same alarm rules apply.
    s = share of the TRAINING Normal windows whose error is <= this error (0.99 = rarer than 99 % of normal training windows).
    P(Normal) = 1 - s; the remaining mass is spread evenly over the other classes (an autoencoder cannot tell them apart)."""
    ref = np.sort(np.asarray(err_train_normal))
    s = np.searchsorted(ref, err, side="right") / len(ref)
    P = np.repeat((s / (n_classes - 1))[:, None], n_classes, 1)
    P[:, nid] = 1.0 - s
    return P


def _adl_stream(args):
    """ALL windows of one MobiAct everyday-activity recording (not only the labelled span, no cap)."""
    from .ingest_mobiact import load_annotated, parse_name
    cfg, path = args
    code, sid, _, trial = parse_name(path, cfg["mobiact"]["subject_prefix"])
    x, *_ = load_annotated(path, cfg["preprocess"])
    w = cfg["windowing"]
    starts = list(range(0, len(x) - w["size"] + 1, w["stride"]))
    rid = f"ADL_{code}_{sid}_{trial}"
    return [x[s:s + w["size"]] for s in starts], [dict(rec_id=rid, subject_id=sid, scenario=code, widx=i) for i in range(len(starts))]


def load_adl_streams(cfg):
    from .config import ROOT
    from .fall_experiment import ADL_CODES, ADL_TRIALS_PER_PERSON
    from .ingest_mobiact import parse_name
    base = ROOT / cfg["mobiact"]["annotated_dir"]
    jobs = [(cfg, f) for code in ADL_CODES for f in sorted((base / code).glob(f"{code}_*_annotated.csv"))
            if parse_name(f, "M")[3] <= ADL_TRIALS_PER_PERSON]
    W, M = [], []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for w_, m_ in ex.map(_adl_stream, jobs, chunksize=8):
            W += w_; M += m_
    return np.stack(W).astype(np.float32), pd.DataFrame(M)


def load_data(cfg4):
    from .fall_experiment import load_adl_windows, load_fall_recs
    from .windowing import load_recordings, make_windows
    recs = load_recordings(cfg4); frecs, _ = load_fall_recs(cfg4); recs.update(frecs)
    X, meta = make_windows(cfg4, recs)
    Xadl, madl = load_adl_windows(cfg4)          # training pool (labelled span, capped) - as in setup D
    Xs, ms = load_adl_streams(cfg4)              # full recordings, for the false-alarm replay only
    return dict(X=X, meta=meta, Xadl=Xadl, madl=madl, Xs=Xs, ms=ms)


KIND = {"Struggle": "threat", "Forced": "threat", "Normal": "normal_own", "Fall": "fall"}


def run_training(cfg, cfg4, data, models=BASE_MODELS, n_seeds=3, epochs=None, log=print):
    """Train setup D models per fold/seed; return (table, probs) of held-out stream windows."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.utils.class_weight import compute_class_weight
    from .baseline import invariant_channels, window_features
    from .fall_experiment import folds, sample_adl
    names = cfg4["classes"]; nid = names.index("Normal"); nc = cfg["nn"]
    epochs = epochs or nc["epochs"]
    X, meta, Xadl, madl, Xs, ms = (data[k] for k in ["X", "meta", "Xadl", "madl", "Xs", "ms"])
    meta = meta.reset_index(drop=True); ms = ms.reset_index(drop=True)
    widx = meta.groupby("rec_id").start.rank(method="first").astype(int) - 1
    if "rf" in models:
        F, Fadl, Fs = (window_features(a, kind="invariant") for a in (X, Xadl, Xs))
    if {"cnn", "lstm", "ae"} & set(models):
        import tensorflow as tf  # noqa: F401  (build_model imports it too)
        from .nn_baseline import build_model
        C, Cadl, Cs = (invariant_channels(a) for a in (X, Xadl, Xs))
    tables, probs = [], {(m, s): [] for m in models for s in range(n_seeds)}
    for subj, group, tr, te in folds(meta, cfg4):
        recs_te = set(meta.loc[te, "rec_id"])
        s_idx = meta.index[meta.rec_id.isin(recs_te)].to_numpy()
        a_idx = ms.index[ms.subject_id.isin(group)].to_numpy()
        own = meta.loc[s_idx]
        tables.append(pd.concat([
            pd.DataFrame(dict(fold=subj, rec_id=own.rec_id.to_numpy(), subject_id=own.subject_id.to_numpy(), kind=own.cls.map(KIND).to_numpy(),
                              scenario=own.scenario.to_numpy(), widx=widx.loc[s_idx].to_numpy(), label=own.label.to_numpy(),
                              in_te=np.isin(s_idx, te))),
            pd.DataFrame(dict(fold=subj, rec_id=ms.loc[a_idx, "rec_id"].to_numpy(), subject_id=ms.loc[a_idx, "subject_id"].to_numpy(), kind="adl",
                              scenario=ms.loc[a_idx, "scenario"].to_numpy(), widx=ms.loc[a_idx, "widx"].to_numpy(), label=nid, in_te=False))],
            ignore_index=True))
        for seed in range(n_seeds):
            ia = sample_adl(madl, set(meta.loc[tr, "subject_id"]) - group, N_ADL, np.random.default_rng(1000 * seed + int(subj[1:])))
            assert set(madl.loc[ia, "subject_id"]).isdisjoint(group)
            ytr = np.concatenate([meta.loc[tr, "label"].to_numpy(), np.full(len(ia), nid)])
            for kind in models:
                if kind == "rf":
                    clf = RandomForestClassifier(random_state=seed, class_weight="balanced", **cfg["baseline"]["rf"])
                    clf.fit(np.concatenate([F[tr], Fadl[ia]]), ytr)
                    P = np.zeros((len(s_idx) + len(a_idx), len(names)))
                    P[:, clf.classes_] = clf.predict_proba(np.concatenate([F[s_idx], Fs[a_idx]]))
                elif kind == "ae":           # trained on the fold's NORMAL training windows only
                    Ctr = np.concatenate([C[tr], Cadl[ia]])
                    mu, sd = Ctr.reshape(-1, 6).mean(0), Ctr.reshape(-1, 6).std(0) + 1e-6
                    Zn = (Ctr[ytr == nid] - mu) / sd
                    mdl = build_autoencoder(seed)
                    mdl.fit(Zn, Zn, epochs=epochs, batch_size=nc["batch_size"], verbose=0)
                    err_tr = ((mdl.predict(Zn, verbose=0, batch_size=512) - Zn) ** 2).mean((1, 2))
                    Zt = (np.concatenate([C[s_idx], Cs[a_idx]]) - mu) / sd
                    err = ((mdl.predict(Zt, verbose=0, batch_size=512) - Zt) ** 2).mean((1, 2))
                    P = ae_scores_to_probs(err, err_tr, len(names), nid)
                else:
                    Ctr = np.concatenate([C[tr], Cadl[ia]])
                    mu, sd = Ctr.reshape(-1, 6).mean(0), Ctr.reshape(-1, 6).std(0) + 1e-6
                    present = np.unique(ytr)
                    cw = dict(zip(present, compute_class_weight("balanced", classes=present, y=ytr)))
                    mdl = build_model(kind, len(names), seed)
                    mdl.fit((Ctr - mu) / sd, ytr, epochs=epochs, batch_size=nc["batch_size"], class_weight=cw, verbose=0)
                    P = mdl.predict((np.concatenate([C[s_idx], Cs[a_idx]]) - mu) / sd, verbose=0, batch_size=512)
                probs[(kind, seed)].append(P.astype(np.float32))
            log(f"fold {subj} seed {seed}: {len(s_idx)} own/fall + {len(a_idx)} everyday stream windows predicted ({', '.join(models)})")
    return pd.concat(tables, ignore_index=True), {k: np.concatenate(v) for k, v in probs.items()}


def save_oof(out, table, probs):
    np.savez_compressed(out / OOF_PROBS, **{f"{m}__s{s}": P.astype(np.float16) for (m, s), P in probs.items()})
    table.to_csv(out / OOF_TABLE, index=False)
    return {f: round((out / f).stat().st_size / 1e6, 2) for f in (OOF_PROBS, OOF_TABLE)}


def load_oof(out):
    z = np.load(out / OOF_PROBS)
    probs = {(k.split("__s")[0], int(k.split("__s")[1])): z[k].astype(np.float32) for k in z.files}
    return pd.read_csv(out / OOF_TABLE), probs


def main(argv=None):
    from .config import load_config
    from .fall_experiment import Tee
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--models", nargs="+", default=BASE_MODELS, choices=ALL_MODELS)
    ap.add_argument("--add-to-oof", action="store_true", help="train only --models and ADD their predictions to the saved ones")
    ap.add_argument("--from-oof", action="store_true", help="skip training; analyse the saved held-out predictions")
    a = ap.parse_args(argv)
    cfg = load_config()
    cfg4 = copy.deepcopy(cfg); cfg4["classes"] = list(cfg["final_model"]["classes"])
    out = Path(cfg["paths"]["output_dir"])
    stride_s = cfg["windowing"]["stride"] / cfg["preprocess"]["target_hz"]
    sys.stdout = Tee(out / "motion_stream_log.txt")
    try:
        if a.from_oof:
            table, probs = load_oof(out)
            print(f"Loaded held-out predictions: {len(table)} stream windows, models/seeds {sorted(probs)}")
        else:
            data = load_data(cfg4)
            m = data["meta"]
            print(f"windows: {int(m.kept.sum())} kept of {len(m)} own+fall stream windows; {len(data['madl'])} MobiAct everyday training-pool windows; "
                  f"{len(data['ms'])} everyday stream windows from {data['ms'].rec_id.nunique()} recordings", flush=True)
            table, probs = run_training(cfg, cfg4, data, a.models, a.seeds)
            if a.add_to_oof:          # merge with the saved predictions; the stream table must be identical row by row
                old_table, old_probs = load_oof(out)
                cols = ["fold", "rec_id", "widx", "kind"]
                assert len(old_table) == len(table) and (old_table[cols].astype(str).to_numpy() == table[cols].astype(str).to_numpy()).all(), \
                    "stream table differs from the saved one: cannot merge"
                old_probs.update(probs); probs = old_probs; table = old_table
                print(f"Merged with saved predictions: models/seeds {sorted(probs)}")
            sizes = save_oof(out, table, probs)
            print(f"Saved held-out predictions {sizes} MB" + ("  (over 10 MB: do NOT commit, see CLAUDE.md)" if sum(sizes.values()) > 10 else ""))
        analyse(table, probs, cfg4["classes"], stride_s, out)
    finally:
        sys.stdout = sys.stdout.o


if __name__ == "__main__":
    main()
