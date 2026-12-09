"""Experiment 3: a two-stage detector on simulated streams (stage 1 flags a window, stage 2 confirms Distress).

Why: notebook 05's stream-trained head separates Distress from background noise (AUC 0.87) but cannot tell Normal
speech from Aggression (clip F1 33.4 %). The clip heads tell the speech classes apart but fire on noise inside a
stream (notebooks 03/04). Each stage covers the other's weakness. Whisper (task 2a) costs about 15x YAMNet per
window, so on a phone it can only run as a confirming stage.

Design, declared before any result was seen (3-label set unchanged, Tier 2 off, temperature 1.0 everywhere):
  * Streams: the notebook 04/05 builder, seeds and lengths. Validation: fold-4 clips + val noise, beds -45/-30 dBFS,
    40 min mixed + 80 min normal-only per bed. Test: fold-0 clips + test noise, 20 + 60 min per bed. 3 s windows,
    hop 0.5 s; only windows Tier 1 passes are ever scored (as on the phone).
  * Stage 1: notebook 05's chosen head ('stream', alpha 1000), refitted from the saved training-stream windows
    (folds 1-3 for validation, 1-4 for test).
  * Stage 2 (confirmer): 'clip_yamnet' = the 63.1 % custom-only Ridge (level 1.0, balanced, alpha 1000), or
    'clip_concat' = the YAMNet + Whisper-tiny Ridge chosen in task 2a (level 1.0, no class weights, alpha 1000);
    trained on folds 1-3 for validation and 1-4 for test.
  * Per window: pass = Tier 1 and p1 >= g and p2 >= t. Alert when k of the last n windows pass (10 s refractory).
    g lets a fixed share of the validation Tier-1 windows reach stage 2: {2, 5, 10, 20, 30} %; clip_yamnet also runs
    with no gate (the clip model alone, notebook 04's reference). (t, k, n) per false-alarm budget are fitted on
    validation streams with the stream_sim.fit_operating_point rule (dense threshold grid).
  * Selection on validation only: mean Distress event recall at {1, 2, 5, 10} FA/h (notebook 05's score). Within
    1 point of the best, the cheaper candidate wins: stage 1 alone < clip_yamnet < clip_concat, then the lower share.
  * Frozen test streams, scored once (only with --score-test, after the choice is saved): the chosen candidate and
    two references (stage 1 alone = notebook 05's model; the best clip_yamnet candidate). Event recall with a
    Clopper-Pearson 95 % CI, false alarms per hour with a Poisson 95 % CI, and the stage-2 load (windows per hour).
  * Check first: stage 1 alone on the rebuilt validation streams with the old threshold grid must reproduce
    notebook 05's saved validation recalls (the local streams are Kaggle's streams).
SIMULATED streams; not a live-device test.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

import custom.augment_v2 as A  # noqa: E402
from custom.custom_data import TEST_FOLD, load_custom_splits  # noqa: E402
from custom.hard_negatives import BUDGETS, HEAD, pooled, separation, stream_features, window_content  # noqa: E402
from custom.noise_pool import load_pool  # noqa: E402
from custom.preprocessing import make_window  # noqa: E402
from custom.stream_sim import SR, alerts_from, build_stream, evaluate_alerts  # noqa: E402
from custom.stream_training import SELECTION_BUDGETS, fit_candidate  # noqa: E402

REPO = PIPELINE_ROOT.parent
HOP_S, WIN_S = 0.5, 3.0
BEDS = (-45.0, -30.0)
MINUTES = {"val": (40.0, 80.0), "test": (20.0, 60.0)}  # (mixed, normal-only) minutes per bed, as notebooks 04/05
STREAM_FOLD = {"val": 4, "test": TEST_FOLD}
STAGE1 = {"regime": "stream", "alpha": 1000.0}  # notebook 05's chosen head
CONCAT = {"level": 1.0, "cw": "none", "hp": 1000.0}  # task 2a's chosen YAMNet + Whisper head
SHARES = (0.02, 0.05, 0.10, 0.20, 0.30)
ORDER = {"stage1_only": 0, "clip_yamnet": 1, "clip_concat": 2}  # cheaper first
LABEL = "SIMULATED streams; two-stage experiment; not a live-device test; Tier 2 off; temperature 1.0"


# ----------------------------------------------------------------------------- small pieces (unit-tested)
def clopper_pearson(k: int, n: int) -> List[Optional[float]]:
    """Exact 95 % CI for k hits out of n, in percent."""
    from scipy.stats import beta

    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [round(100 * lo, 1), round(100 * hi, 1)]


def gate_for(p1_tier1: np.ndarray, share: float) -> float:
    """Stage-1 threshold that lets `share` of the (validation) Tier-1 windows through to stage 2."""
    return float(np.quantile(p1_tier1, 1.0 - share))


def combined_frame(frame: pd.DataFrame, p1: np.ndarray, p2: Optional[np.ndarray], gate: Optional[float]) -> pd.DataFrame:
    """Window table for stream_sim.alerts_from. p_distress is stage 2's p(Distress) where Tier 1 and stage 1 pass and
    NaN elsewhere (never classified). p1 and p2 are indexed by frame.feat_idx. p2=None: stage 1 alone; gate=None: no gate."""
    idx = frame["feat_idx"].to_numpy()
    use = idx >= 0
    if gate is not None:
        use[use] = p1[idx[use]] >= gate
    vals = (p1 if p2 is None else p2)[idx[use]]
    if np.isnan(vals).any():
        raise ValueError("stage 2 was not computed for a window that passed stage 1")
    p = np.full(len(frame), np.nan)
    p[use] = vals
    out = frame[["t_s", "end_s"]].copy()
    out["p_distress"] = p
    return out


def fit_operating_points(scored: List[tuple], budgets, dense_top: bool = True) -> Dict[float, Dict]:
    """stream_sim.fit_operating_point for several budgets in one pass over the same grid. The choices are identical
    (tests/test_two_stage.py compares them); it only avoids re-running the grid once per budget."""
    all_p = np.concatenate([s["p_distress"].dropna().to_numpy() for s, _, _ in scored])
    qs = np.linspace(0.5, 0.999, 60)
    if dense_top:
        qs = np.concatenate([qs, 1.0 - np.logspace(-2, -5, 120)])
    cands = np.unique(np.quantile(all_p, qs)) if len(all_p) else np.array([0.5])
    best: Dict[float, Optional[Dict]] = {b: None for b in budgets}
    for n in (1, 2, 3, 4):
        for k in range(1, n + 1):
            for th in cands:
                fa = recall_hits = n_dist = 0
                hours = 0.0
                for scores, events, h in scored:
                    r = evaluate_alerts(alerts_from(scores, th, k, n), events, h)
                    fa += r["false_alarms"]; hours += h
                    if r["distress_events"]:
                        recall_hits += r["distress_event_recall_pct"] / 100 * r["distress_events"]; n_dist += r["distress_events"]
                fah, rec = fa / hours, recall_hits / max(n_dist, 1)
                for b in budgets:
                    cur = best[b]
                    if fah <= b and (cur is None or rec > cur["val_recall"] or (rec == cur["val_recall"] and fah < cur["val_fa_per_hour"])):
                        best[b] = {"threshold": float(th), "k": k, "n": n, "val_recall": rec, "val_fa_per_hour": fah}
    unreachable = {"threshold": 1.01, "k": 1, "n": 1, "val_recall": 0.0, "val_fa_per_hour": 0.0, "note": "budget unreachable"}
    return {b: best[b] or dict(unreachable) for b in budgets}


def choose(rows: List[Dict], tol: float = 1.0) -> Dict:
    """Best validation score; within `tol` points of it the cheaper candidate wins."""
    best = max(r["val_selection_score"] for r in rows)
    near = [r for r in rows if r["val_selection_score"] >= best - tol]
    return sorted(near, key=lambda r: (ORDER[r["confirmer"]], r["declared_share"]))[0]


def pooled_ci(op: Dict, scored: List[tuple]) -> Dict:
    """hard_negatives.pooled plus a Clopper-Pearson CI on Distress event recall."""
    r = pooled(op, scored)
    r["event_recall_ci95"] = clopper_pearson(r["distress_hits"], r["distress_events"])
    r["val_fa_per_hour"] = round(op["val_fa_per_hour"], 2)
    return r


# ----------------------------------------------------------------------------- streams and features
def split_audio(split: str, clips: pd.DataFrame, pool, minutes=None) -> Iterator[tuple]:
    """(bed, kind, audio, events) in the notebook 04/05 order: one generator per bed, the mixed stream first."""
    mm, mn = minutes or MINUTES[split]
    for bed in BEDS:
        rng = np.random.default_rng(A.stable_seed(f"{split}|{bed}", "stream"))
        for kind, mins, classes in (("mixed", mm, (0, 1, 2)), ("normal_only", mn, (2,))):
            audio, events = build_stream(clips, pool, mins, rng, bed, classes=classes)
            yield bed, kind, audio, events


def build_streams(split: str, df: pd.DataFrame, noise_dir: Path, yamnet, tier1, work: Path) -> List[Dict]:
    """YAMNet features of every Tier-1 window of the split's streams (cached in `work`)."""
    path = work / f"streams_{split}.pkl"
    spec = {"split": split, "minutes": MINUTES[split], "beds": BEDS, "hop_s": HOP_S, "fold": STREAM_FOLD[split]}
    if path.exists():
        cached = pickle.loads(path.read_bytes())
        if cached["spec"] == spec:
            return cached["streams"]
    clips, t0, streams = df[df["fold"] == STREAM_FOLD[split]], time.time(), []
    for bed, kind, audio, events in split_audio(split, clips, load_pool(noise_dir, split)):
        frame, feats = stream_features(audio, yamnet, tier1, HOP_S)
        streams.append({"bed": bed, "kind": kind, "events": events, "hours": len(audio) / SR / 3600, "frame": frame,
                        "feats": feats, "content": window_content(frame, events)})
        print(f"{split} stream {kind} {bed:g} dBFS: {len(frame)} windows, {len(feats)} pass Tier 1 ({time.time() - t0:.0f}s)", flush=True)
    path.write_bytes(pickle.dumps({"spec": spec, "streams": streams}))
    return streams


def whisper_features(split: str, df: pd.DataFrame, noise_dir: Path, streams: List[Dict], need: List[np.ndarray], model,
                     work: Path, batch: int = 16) -> tuple[List[np.ndarray], Dict]:
    """Whisper features (task 2a recipe: make_window -> 30 s pad -> encoder -> first 150 frames -> mean+max) for the
    Tier-1 windows flagged in `need` (per stream, indexed by feat_idx); NaN rows elsewhere. The streams are rebuilt
    from their seeds, and the rebuilt events must equal the cached ones. Resumable: computed rows are kept in `work`."""
    from custom.whisper_extract import encode

    dim = 2 * model.dims.n_audio_state
    path = work / f"whisper_{split}.npz"
    feats = [np.full((len(s["feats"]), dim), np.nan, np.float32) for s in streams]
    if path.exists():
        d = np.load(path)
        for i in range(len(streams)):
            if f"w{i}" in d.files and d[f"w{i}"].shape == feats[i].shape:
                feats[i] = d[f"w{i}"]
    todo = [np.flatnonzero(need[i] & np.isnan(feats[i][:, 0])) for i in range(len(streams))]
    stats = {"windows": 0, "seconds": 0.0}
    if not sum(len(t) for t in todo):
        return feats, stats
    clips, win = df[df["fold"] == STREAM_FOLD[split]], int(WIN_S * SR)
    for i, (_, kind, audio, events) in enumerate(split_audio(split, clips, load_pool(noise_dir, split))):
        if events != streams[i]["events"]:
            raise RuntimeError(f"{split} stream {i}: the rebuilt events differ from the cached ones")
        if not len(todo[i]):
            continue
        fr = streams[i]["frame"]
        m = (fr["feat_idx"] >= 0).to_numpy()
        starts = np.empty(len(feats[i]), np.int64)
        starts[fr["feat_idx"].to_numpy()[m]] = np.round(fr["t_s"].to_numpy()[m] * SR).astype(np.int64)
        t0 = time.time()
        for j in range(0, len(todo[i]), batch):
            rows = todo[i][j:j + batch]
            feats[i][rows] = encode(model, [make_window(audio[s:s + win], pad="zero") for s in starts[rows]])
            if (j // batch) % 50 == 0:
                print(f"  whisper {split} {kind}: {j + len(rows)}/{len(todo[i])} ({time.time() - t0:.0f}s)", flush=True)
        stats["windows"] += len(todo[i]); stats["seconds"] += time.time() - t0
        np.savez(path, **{f"w{k}": f for k, f in enumerate(feats)})
    return feats, stats


def concat_p(model, yfeats: np.ndarray, wfeats: np.ndarray) -> np.ndarray:
    """p(Distress) of the YAMNet + Whisper head where Whisper features exist, NaN elsewhere."""
    p = np.full(len(yfeats), np.nan)
    ok = ~np.isnan(wfeats[:, 0])
    if ok.any():
        p[ok] = model.predict_proba(np.hstack([yfeats[ok], wfeats[ok]]))[:, 0]
    return p


def confirmers(data_y, data_c, folds) -> Dict:
    from custom.heads import FastRidgePath
    from custom.whisper_compare import train_rows

    return {"clip_yamnet": FastRidgePath(*data_y.train_set(folds, HEAD["level"], HEAD["regime"], HEAD["cw"], 1.0)).model(HEAD["hp"]),
            "clip_concat": FastRidgePath(*train_rows(data_c, folds, CONCAT["level"], CONCAT["cw"])).model(CONCAT["hp"])}


def max_abs_diff(model, npz_path: Path) -> Optional[float]:
    """Largest difference between a refitted head and a saved one (provenance check); None if the file is missing."""
    if not npz_path.exists():
        return None
    d = np.load(npz_path, allow_pickle=True)
    w, b = model.folded_dense()
    return float(max(np.max(np.abs(w - d["kernel"])), np.max(np.abs(b - d["bias"]))))


# ----------------------------------------------------------------------------- candidates
def candidate_list(shares) -> List[Dict]:
    out = [{"confirmer": "stage1_only", "share": None}]
    out += [{"confirmer": "clip_yamnet", "share": s} for s in (None, *shares)]
    out += [{"confirmer": "clip_concat", "share": s} for s in shares]
    return out


def key_of(c: Dict) -> str:
    if c["confirmer"] == "stage1_only":
        return "stage1_only"
    return f"{c['confirmer']}|" + ("no_gate" if c["share"] is None else f"share_{100 * c['share']:g}pct")


def scored_for(c: Dict, streams: List[Dict], p1: List[np.ndarray], p2: Dict[str, List[np.ndarray]], gates: Dict) -> List[tuple]:
    alone = c["confirmer"] == "stage1_only"
    gate = None if alone or c["share"] is None else gates[c["share"]]
    return [(combined_frame(s["frame"], p1[i], None if alone else p2[c["confirmer"]][i], gate), s["events"], s["hours"])
            for i, s in enumerate(streams)]


def stage2_load(c: Dict, streams: List[Dict], p1: List[np.ndarray], gates: Dict) -> Dict:
    """How many windows reach stage 2 (share of Tier-1 windows, and per hour of audio)."""
    tier1 = sum(len(p) for p in p1)
    hours = sum(s["hours"] for s in streams)
    if c["confirmer"] == "stage1_only":
        n = 0
    elif c["share"] is None:
        n = tier1
    else:
        n = int(sum(int((p >= gates[c["share"]]).sum()) for p in p1))
    return {"stage2_share_of_tier1_pct": round(100 * n / max(tier1, 1), 2), "stage2_windows_per_hour": round(n / hours, 1)}


def raw_frame(frame: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    """Frame with p_raw (0 outside Tier 1) for hard_negatives.separation."""
    s = frame.copy()
    m = (s["feat_idx"] >= 0).to_numpy()
    v = np.zeros(len(s)); v[m] = p[s["feat_idx"].to_numpy()[m]]
    s["p_raw"] = v
    return s


# ----------------------------------------------------------------------------- main
def main() -> int:
    pipe = PIPELINE_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, default=REPO / "audio data set fyp" / "custom dataset" / "dataset_fyp")
    ap.add_argument("--noise-dir", type=Path, default=REPO / "kaggle_custom" / "package" / "noise_pool")
    ap.add_argument("--yamnet-cache", type=Path, default=pipe / "output" / "cached_embeddings" / "custom_local_v1")
    ap.add_argument("--concat-cache", type=Path, default=pipe / "output" / "cached_embeddings" / "custom_local_v1_concat_tiny")
    ap.add_argument("--nb05-dir", type=Path, default=REPO / "kaggle_custom" / "results_stream_training",
                    help="notebook 05 results: saved training-stream windows, val_candidates.csv, stage-1 weights")
    ap.add_argument("--task2a-models", type=Path, default=pipe / "output" / "whisper_compare_tiny" / "models")
    ap.add_argument("--work-dir", type=Path, default=pipe / "output" / "cached_embeddings" / "two_stage_streams")
    ap.add_argument("--out-dir", type=Path, default=pipe / "output" / "two_stage")
    ap.add_argument("--whisper-model", default="tiny")
    ap.add_argument("--yamnet-path", default=None)
    ap.add_argument("--shares", nargs="+", type=float, default=list(SHARES))
    ap.add_argument("--score-test", action="store_true", help="score the frozen test streams once (after the saved choice)")
    args = ap.parse_args()
    out, work = args.out_dir, args.work_dir
    out.mkdir(parents=True, exist_ok=True); work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    import whisper
    from cascade.tier1_vad import Tier1VAD  # required: notebook 05 used webrtcvad, no silent fallback here
    from custom.experiments import Data
    from models.yamnet_classifier import load_yamnet_backbone
    from provenance import run_identity

    tier1 = Tier1VAD()
    yamnet = load_yamnet_backbone(args.yamnet_path)
    wmodel = whisper.load_model(args.whisper_model, device="cpu")
    df = load_custom_splits(args.custom_root)
    data_y, data_c = Data(args.yamnet_cache, "zero"), Data(args.concat_cache, "zero")
    stream_win = {}
    for f in (1, 2, 3, 4):  # the saved notebook 05 training windows (dev folds only; fold 0 never built)
        d = np.load(args.nb05_dir / f"train_stream_windows_fold{f}.npz")
        stream_win[f] = {"x": d["x"], "y": d["y"]}

    # ---------------- validation: fold-4 streams, every head trained on folds 1-3
    val = build_streams("val", df, args.noise_dir, yamnet, tier1, work)
    s1 = fit_candidate(None, stream_win, [1, 2, 3], STAGE1["regime"], STAGE1["alpha"])
    conf = confirmers(data_y, data_c, [1, 2, 3])
    p1 = [s1.predict_proba(s["feats"])[:, 0] for s in val]
    gates = {sh: gate_for(np.concatenate(p1), sh) for sh in args.shares}
    print(f"validation streams ready: {sum(len(p) for p in p1)} Tier-1 windows, {sum(s['hours'] for s in val):.2f} h; "
          f"stage-1 gates {{share: p1}} = { {k: round(v, 4) for k, v in gates.items()} } ({time.time() - t0:.0f}s)", flush=True)

    # check: stage 1 alone with the old grid must reproduce notebook 05's saved validation recalls
    nb05 = pd.read_csv(args.nb05_dir / "val_candidates.csv").set_index("key").loc[f"{STAGE1['regime']}|a{STAGE1['alpha']:g}"]
    alone = scored_for({"confirmer": "stage1_only", "share": None}, val, p1, {}, gates)
    old = fit_operating_points(alone, BUDGETS, dense_top=False)
    sep = separation([(raw_frame(s["frame"], p), s["content"]) for s, p in zip(val, p1)])
    repro = {"val_recall_pct_notebook05": {f"{b:g}": float(nb05[f"val_recall_at_{b:g}_fa_per_h"]) for b in BUDGETS},
             "val_recall_pct_local": {f"{b:g}": round(100 * old[b]["val_recall"], 1) for b in BUDGETS},
             "auc_notebook05": float(nb05["auc_distress_vs_noise"]), "auc_local": sep.get("auc_distress_vs_noise"),
             "n_distress_windows": [int(nb05["n_distress_windows"]), sep.get("n_distress_windows")],
             "n_noise_windows": [int(nb05["n_noise_windows"]), sep.get("n_noise_windows")]}
    repro["match"] = bool(repro["val_recall_pct_notebook05"] == repro["val_recall_pct_local"])
    print(f"reproduction check (stage 1 alone, old grid): {json.dumps(repro)}", flush=True)

    wf, wstats = whisper_features("val", df, args.noise_dir, val, [p >= min(gates.values()) for p in p1], wmodel, work)
    p2 = {"clip_yamnet": [conf["clip_yamnet"].predict_proba(s["feats"])[:, 0] for s in val],
          "clip_concat": [concat_p(conf["clip_concat"], s["feats"], w) for s, w in zip(val, wf)]}
    print(f"validation Whisper features ready ({wstats}; {time.time() - t0:.0f}s)", flush=True)

    rows, ops = [], {}
    for c in candidate_list(args.shares):
        key = key_of(c)
        ops[key] = fit_operating_points(scored_for(c, val, p1, p2, gates), BUDGETS)
        row = {"key": key, "confirmer": c["confirmer"], "declared_share": 0.0 if c["confirmer"] == "stage1_only" else (c["share"] or 1.0),
               "gate_p1": None if c["confirmer"] == "stage1_only" or c["share"] is None else round(gates[c["share"]], 4),
               **stage2_load(c, val, p1, gates),
               **{f"val_recall_at_{b:g}_fa_per_h": round(100 * ops[key][b]["val_recall"], 1) for b in BUDGETS},
               **{f"val_fa_per_h_at_{b:g}": round(ops[key][b]["val_fa_per_hour"], 2) for b in BUDGETS}}
        row["val_selection_score"] = round(float(np.mean([row[f"val_recall_at_{b:g}_fa_per_h"] for b in SELECTION_BUDGETS])), 2)
        rows.append(row)
        print(f"val {key}: score {row['val_selection_score']} | recall@0.5/1/2/5/10/30 FA/h "
              f"{[row[f'val_recall_at_{b:g}_fa_per_h'] for b in BUDGETS]} | stage-2 {row['stage2_share_of_tier1_pct']} % "
              f"({time.time() - t0:.0f}s)", flush=True)
    chosen = choose(rows)
    best_yamnet = choose([r for r in rows if r["confirmer"] == "clip_yamnet"])
    pd.DataFrame(rows).to_csv(out / "val_candidates.csv", index=False)
    identity = run_identity(splits_file=args.custom_root / "dataset_splits.csv", cache_dir=args.yamnet_cache, cache_hash=data_y.chash,
                            extra={"concat_cache_hash": data_c.chash, "tier1": "webrtcvad Tier1VAD", "whisper_model": args.whisper_model,
                                   "stage1": STAGE1, "clip_yamnet": HEAD, "clip_concat": CONCAT, "shares": args.shares,
                                   "minutes": MINUTES, "beds": BEDS, "hop_s": HOP_S,
                                   "selection_score": f"mean val Distress event recall at {SELECTION_BUDGETS} FA/h"})
    validation = {"label": LABEL, "identity": identity, "reproduction_check": repro, "gates": {f"{k:g}": v for k, v in gates.items()},
                  "whisper_val": {**wstats, "ms_per_window": round(1000 * wstats["seconds"] / max(wstats["windows"], 1), 1)},
                  "chosen_on_validation": chosen["key"], "best_clip_yamnet": best_yamnet["key"], "validation_table": rows,
                  "candidates": {key_of(c): c for c in candidate_list(args.shares)},  # read by demo/live_listen.py
                  "operating_points": {k: {f"{b:g}": op for b, op in o.items()} for k, o in ops.items()}}
    (out / "two_stage_validation.json").write_text(json.dumps(validation, indent=2, default=float))
    print(f"chosen on validation: {chosen['key']} (score {chosen['val_selection_score']}); best clip_yamnet: {best_yamnet['key']}", flush=True)
    if not args.score_test:
        print(f"validation only; frozen test not touched ({time.time() - t0:.0f}s)")
        return 0

    # ---------------- frozen test streams: heads trained on folds 1-4, gates and operating points from validation
    test = build_streams("test", df, args.noise_dir, yamnet, tier1, work)
    s1t = fit_candidate(None, stream_win, [1, 2, 3, 4], STAGE1["regime"], STAGE1["alpha"])
    conf_t = confirmers(data_y, data_c, [1, 2, 3, 4])
    provenance = {"stage1_vs_notebook05_weights": max_abs_diff(s1t, args.nb05_dir / "stream_trained_ridge_dense.npz"),
                  "clip_yamnet_vs_task2a_weights": max_abs_diff(conf_t["clip_yamnet"], args.task2a_models / "yamnet_ridge_dense.npz"),
                  "clip_concat_vs_task2a_weights": max_abs_diff(conf_t["clip_concat"], args.task2a_models / "concat_ridge_dense.npz")}
    p1t = [s1t.predict_proba(s["feats"])[:, 0] for s in test]
    by_key = {r["key"]: r for r in rows}
    to_score = list(dict.fromkeys([chosen["key"], "stage1_only", best_yamnet["key"]]))
    cands = {key_of(c): c for c in candidate_list(args.shares)}
    p2t = {"clip_yamnet": [conf_t["clip_yamnet"].predict_proba(s["feats"])[:, 0] for s in test]}
    wstats_t = {"windows": 0, "seconds": 0.0}
    concat_shares = [cands[k]["share"] for k in to_score if cands[k]["confirmer"] == "clip_concat"]
    if concat_shares:
        g = min(gates[sh] for sh in concat_shares)
        wft, wstats_t = whisper_features("test", df, args.noise_dir, test, [p >= g for p in p1t], wmodel, work)
        p2t["clip_concat"] = [concat_p(conf_t["clip_concat"], s["feats"], w) for s, w in zip(test, wft)]
    curve, load = [], {}
    for key in to_score:
        c = cands[key]
        sc = scored_for(c, test, p1t, p2t, gates)
        load[key] = {"validation": {k: by_key[key][k] for k in ("stage2_share_of_tier1_pct", "stage2_windows_per_hour")},
                     "test": stage2_load(c, test, p1t, gates)}
        for b in BUDGETS:
            curve.append({"candidate": key, "budget_fa_per_h": b, **pooled_ci(ops[key][b], sc)})
        print(f"test {key} done ({time.time() - t0:.0f}s)", flush=True)
    report = {**validation, "test_scored_once_for": to_score, "provenance_max_abs_weight_diff": provenance,
              "stage2_load": load, "whisper_test": {**wstats_t, "ms_per_window": round(1000 * wstats_t["seconds"] / max(wstats_t["windows"], 1), 1)},
              "test_hours": round(sum(s["hours"] for s in test), 2), "test_curve": curve}
    (out / "two_stage_results.json").write_text(json.dumps(report, indent=2, default=float))
    table = pd.DataFrame(curve)
    table.to_csv(out / "test_recall_vs_false_alarms.csv", index=False)
    pd.set_option("display.width", 250)
    print(table[["candidate", "budget_fa_per_h", "k_of_n", "val_recall_pct", "distress_hits", "distress_events", "event_recall_pct",
                 "event_recall_ci95", "false_alarms", "fa_per_hour", "fa_per_hour_ci95"]].to_string(index=False))
    print(json.dumps({"provenance": provenance, "stage2_load": load}, indent=1))
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
