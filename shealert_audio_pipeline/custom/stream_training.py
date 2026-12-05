"""Experiment 2 (Phase 5.6): stream-style training.

Why: notebooks 03/04 showed the clip model (trained on neat, centred 3 s clips with silence padding) cannot find
distress inside continuous audio: in a stream a phrase sits at a random position, over real background noise,
next to other speech. Hard negatives fixed the noise confusion but not the train/use mismatch.

What this does (3-label set UNCHANGED):
  1. Build TRAINING streams per dev fold (1-4) with the SAME builder as the evaluation streams (random clip order,
     level, 30 % reverb, phone band-limit) but with TRAIN noise only and a random bed level per stream.
  2. Cut 3 s windows (hop 1 s), keep those Tier 1 lets through (only those are ever classified on the phone), label:
       - an event covers the window (overlap >= 1.5 s or >= 80 % of the event) -> that event's class;
       - no overlap with any event (background only)                          -> Normal;
       - a partial overlap (ambiguous)                                          -> dropped.
  3. Candidates: 'clips' (the current chosen model, reference), 'stream' (stream windows only) and
     'clips+stream', with Ridge alpha in {100, 1000, 10000}. Class-balanced weights over the training set.
  4. Selection on VALIDATION only (val streams: fold 4 + val noise; head trained on folds 1-3), with a score
     declared in advance: mean Distress event recall over budgets {1, 2, 5, 10} FA/hour. Ties (within 1 point):
     the simpler candidate (clips < stream < clips+stream, then larger alpha).
  5. Frozen test (fold 0 + test noise; heads trained on folds 1-4): every candidate's test streams are scored and
     reported (nothing is picked from test). The chosen candidate and the reference are also scored once on the
     frozen test CLIPS (clean / noisy / RealWorld-Urdu) so the clip/stream trade-off is visible.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

import custom.augment_v2 as A  # noqa: E402
from custom.custom_data import TEST_FOLD, load_custom_splits  # noqa: E402
from custom.hard_negatives import BUDGETS, pooled, score_frame, separation, stream_features, window_content  # noqa: E402
from custom.noise_pool import load_pool  # noqa: E402
from custom.stream_sim import SR, build_stream, fit_operating_point, gated  # noqa: E402

REGIMES = ("clips", "stream", "clips+stream")
ALPHAS = (100.0, 1000.0, 10000.0)
REFERENCE = {"regime": "clips", "alpha": 1000.0}  # notebook 02's chosen model
SELECTION_BUDGETS = (1.0, 2.0, 5.0, 10.0)
TRAIN_BED_DBFS = (-50.0, -25.0)
COVER_S, COVER_FRAC = 1.5, 0.8


def train_window_labels(frame: pd.DataFrame, events: List[Dict]) -> np.ndarray:
    """Label per window: event class if covered, 2 (Normal) if background only, -1 if ambiguous (dropped)."""
    out = np.full(len(frame), 2, dtype=int)
    for i, (t, e_) in enumerate(zip(frame["t_s"].to_numpy(), frame["end_s"].to_numpy())):
        best_ov, best = 0.0, None
        for ev in events:
            ov = max(0.0, min(e_, ev["end_s"]) - max(t, ev["start_s"]))
            if ov > best_ov:
                best_ov, best = ov, ev
        if best is None:
            continue
        dur = best["end_s"] - best["start_s"]
        out[i] = int(best["label"]) if (best_ov >= COVER_S or best_ov >= COVER_FRAC * dur) else -1
    return out


def build_train_windows(clips: pd.DataFrame, pool, minutes: float, n_streams: int, seed_key: str, yamnet, tier1) -> Dict:
    """Training windows (features, labels) from n_streams streams totalling `minutes` of one fold's clips."""
    assert not (clips["fold"] == TEST_FOLD).any(), "test-fold clips must never enter training streams"
    feats, labels = [], []
    rng = np.random.default_rng(A.stable_seed(seed_key, "stream-train"))
    for _ in range(n_streams):
        bed = float(rng.uniform(*TRAIN_BED_DBFS))
        audio, events = build_stream(clips, pool, minutes / n_streams, rng, bed)
        frame, f = stream_features(audio, yamnet, tier1, 1.0)
        lab = train_window_labels(frame, events)
        keep = (frame["feat_idx"] >= 0).to_numpy() & (lab >= 0)
        feats.append(f[frame.loc[keep, "feat_idx"].to_numpy()]); labels.append(lab[keep])
    return {"x": np.concatenate(feats).astype(np.float32), "y": np.concatenate(labels).astype(int)}


def fit_candidate(data, stream_win: Dict[int, Dict], folds, regime: str, alpha: float):
    from custom.heads import FastRidgePath, class_balanced_weights

    xs, ys = [], []
    if regime in ("clips", "clips+stream"):
        x, y, _ = data.train_set(folds, 1.0, "custom_only", "none", 1.0)
        xs.append(x); ys.append(y)
    if regime in ("stream", "clips+stream"):
        for f in folds:
            xs.append(stream_win[f]["x"]); ys.append(stream_win[f]["y"])
    x, y = np.concatenate(xs), np.concatenate(ys).astype(int)
    return FastRidgePath(x, y, class_balanced_weights(y)).model(alpha)


def selection_order(row: Dict) -> tuple:
    """Simpler first: clips < stream < clips+stream, then larger alpha (stronger regularisation)."""
    return (REGIMES.index(row["regime"]), -row["alpha"])


def choose(rows: List[Dict], tol: float = 1.0) -> Dict:
    best = max(r["val_selection_score"] for r in rows)
    return sorted([r for r in rows if r["val_selection_score"] >= best - tol], key=selection_order)[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, required=True)
    ap.add_argument("--noise-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--yamnet-path", default=None)
    ap.add_argument("--train-minutes-per-fold", type=float, default=120.0)
    ap.add_argument("--train-streams-per-fold", type=int, default=6)
    ap.add_argument("--val-minutes-mixed", type=float, default=40.0)
    ap.add_argument("--val-minutes-normal", type=float, default=80.0)
    ap.add_argument("--test-minutes-mixed", type=float, default=20.0)
    ap.add_argument("--test-minutes-normal", type=float, default=60.0)
    ap.add_argument("--bed-levels", nargs="+", type=float, default=[-45.0, -30.0])
    ap.add_argument("--regimes", nargs="+", default=list(REGIMES))
    ap.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    args = ap.parse_args()
    out = args.out_dir; out.mkdir(parents=True, exist_ok=True)
    hop = 0.5

    from custom.experiments import Data, full_metrics, load_bank, macro_f1
    from models.yamnet_classifier import load_yamnet_backbone
    from provenance import run_identity

    try:
        from cascade.tier1_vad import Tier1VAD
        tier1, tier1_name = Tier1VAD(), "webrtcvad Tier1VAD"
    except Exception as exc:  # reported, never silent
        tier1 = lambda w: float(np.sqrt(np.mean(w ** 2))) >= 0.005  # noqa: E731
        tier1_name = f"energy floor only (webrtcvad unavailable: {exc})"

    yamnet = load_yamnet_backbone(args.yamnet_path)
    data = Data(args.cache_dir, "zero", None)
    df = load_custom_splits(args.custom_root)
    t0 = time.time()

    # 1. training stream windows per dev fold (TRAIN noise only), cached for resume
    train_pool = load_pool(args.noise_dir, "train")
    stream_win, win_counts = {}, {}
    for f in (1, 2, 3, 4):
        cache = out / f"train_stream_windows_fold{f}.npz"
        if cache.exists():
            d = np.load(cache); stream_win[f] = {"x": d["x"], "y": d["y"]}
        else:
            stream_win[f] = build_train_windows(df[df["fold"] == f], train_pool, args.train_minutes_per_fold, args.train_streams_per_fold,
                                                f"train|fold{f}", yamnet, tier1)
            np.savez(cache, **stream_win[f])
        win_counts[f] = {c: int((stream_win[f]["y"] == i).sum()) for i, c in enumerate(("Distress", "Aggression", "Normal"))}
        print(f"training windows fold {f}: {win_counts[f]} ({time.time() - t0:.0f}s)", flush=True)

    # 2. evaluation streams (same builder and seeds as notebook 04)
    def make_streams(split, clips, pool, mm, mn):
        res = []
        for bed in args.bed_levels:
            rng = np.random.default_rng(A.stable_seed(f"{split}|{bed}", "stream"))
            for kind, minutes, classes in (("mixed", mm, (0, 1, 2)), ("normal_only", mn, (2,))):
                audio, events = build_stream(clips, pool, minutes, rng, bed, classes=classes)
                frame, feats = stream_features(audio, yamnet, tier1, hop)
                res.append({"kind": kind, "bed": bed, "events": events, "hours": len(audio) / SR / 3600, "frame": frame,
                            "feats": feats, "content": window_content(frame, events)})
        return res

    def scored_streams(model, streams):
        return [(gated(score_frame(s["frame"], s["feats"], model.predict_proba), hop, hop, False), s["events"], s["hours"]) for s in streams]

    val_streams = make_streams("val", df[df["fold"] == 4], load_pool(args.noise_dir, "val"), args.val_minutes_mixed, args.val_minutes_normal)
    print(f"validation streams ready ({time.time() - t0:.0f}s)", flush=True)

    # 3. validation: every candidate, operating point per budget
    cands = [{"regime": r, "alpha": a} for r in args.regimes for a in (args.alphas if r != "clips" else [REFERENCE["alpha"]])]
    rows, fits, models_val = [], {}, {}
    for c in cands:
        key = f"{c['regime']}|a{c['alpha']:g}"
        model = fit_candidate(data, stream_win, [1, 2, 3], c["regime"], c["alpha"])
        models_val[key] = model
        sc = scored_streams(model, val_streams)
        fits[key] = {b: fit_operating_point(sc, b) for b in BUDGETS}
        clip = {k: round(100 * macro_f1(m["label"].to_numpy(), model.predict_proba(x).argmax(1)), 2) for k, (x, m) in data.eval_sets([4]).items()}
        sep = separation([(score_frame(s["frame"], s["feats"], model.predict_proba), s["content"]) for s in val_streams])
        row = {"key": key, **c, **{f"val_clip_f1_{k}": v for k, v in clip.items()}, **sep,
               **{f"val_recall_at_{b:g}_fa_per_h": round(100 * fits[key][b]["val_recall"], 1) for b in BUDGETS}}
        row["val_selection_score"] = round(float(np.mean([row[f"val_recall_at_{b:g}_fa_per_h"] for b in SELECTION_BUDGETS])), 2)
        rows.append(row)
        print(f"val {key}: score {row['val_selection_score']} | recall@1/2/5/10 FA/h "
              f"{[row[f'val_recall_at_{b:g}_fa_per_h'] for b in SELECTION_BUDGETS]} | clip F1 {clip} | AUC {sep.get('auc_distress_vs_noise')}", flush=True)
    val = pd.DataFrame(rows); val.to_csv(out / "val_candidates.csv", index=False)
    chosen = choose(rows)
    ref_key = f"clips|a{REFERENCE['alpha']:g}"
    print(f"chosen on validation: {chosen['key']} (score {chosen['val_selection_score']}; reference {ref_key})", flush=True)

    # 4. frozen test streams: every candidate scored and reported
    test_streams = make_streams("test", df[df["fold"] == TEST_FOLD], load_pool(args.noise_dir, "test"), args.test_minutes_mixed, args.test_minutes_normal)
    report = {"identity": run_identity(splits_file=args.custom_root / "dataset_splits.csv", cache_dir=args.cache_dir, cache_hash=data.chash,
                                       extra={"tier1": tier1_name, "train_minutes_per_fold": args.train_minutes_per_fold,
                                              "train_streams_per_fold": args.train_streams_per_fold, "train_bed_dbfs": TRAIN_BED_DBFS,
                                              "val_minutes": [args.val_minutes_mixed, args.val_minutes_normal],
                                              "test_minutes": [args.test_minutes_mixed, args.test_minutes_normal],
                                              "selection_score": f"mean val Distress event recall at {SELECTION_BUDGETS} FA/h (hop {hop})",
                                              "budgets": BUDGETS, "train_window_counts": win_counts}),
              "label": "SIMULATED streams; stream-style training experiment; not a live-device test; Tier 2 off; temperature 1.0",
              "chosen_on_validation": chosen["key"], "reference": ref_key, "validation_table": rows, "test_curve": [], "test_separation": {},
              "test_clips": {}}
    for c in cands:
        key = f"{c['regime']}|a{c['alpha']:g}"
        model = fit_candidate(data, stream_win, [1, 2, 3, 4], c["regime"], c["alpha"])
        sc = scored_streams(model, test_streams)
        for b in BUDGETS:
            report["test_curve"].append({"candidate": key, "budget_fa_per_h": b, **pooled(fits[key][b], sc)})
        report["test_separation"][key] = separation([(score_frame(s["frame"], s["feats"], model.predict_proba), s["content"]) for s in test_streams])
        if key in (chosen["key"], ref_key):  # frozen test CLIPS: only the chosen candidate and the reference
            for kind, name in (("clean", "clean_test"), ("noisytest_moderate", "noisy_test_moderate"), ("noisytest_hard", "noisy_test_hard"), ("ood", "realworld_urdu_ood")):
                bank = load_bank(args.cache_dir, kind, "zero", data.chash)
                keep = (bank.meta["fold"] == TEST_FOLD).to_numpy() if kind == "clean" else np.ones(len(bank.meta), bool)
                x, meta = bank.x[keep], bank.meta[keep].reset_index(drop=True)
                clusters = meta["filename"].to_numpy() if kind == "ood" else meta["speaker_id"].to_numpy()
                m = full_metrics(meta["label"].to_numpy().astype(int), model.predict_proba(x), clusters)
                report["test_clips"].setdefault(key, {})[name] = {k: m[k] for k in ("n", "macro_f1", "macro_f1_ci95", "recall_distress", "recall_aggression",
                                                                                   "recall_normal", "normal_predicted_distress_pct")}
            if key == chosen["key"]:
                w, b_ = model.folded_dense()
                np.savez(out / "stream_trained_ridge_dense.npz", kernel=w.astype(np.float32), bias=b_.astype(np.float32),
                         note=np.array(f"{key}; logits = x @ kernel + bias; probs = softmax(logits), T=1.0; trained on folds 1-4"))
        print(f"test {key} done ({time.time() - t0:.0f}s)", flush=True)
    (out / "stream_training_results.json").write_text(json.dumps(report, indent=2, default=float))
    curve = pd.DataFrame(report["test_curve"]); curve.to_csv(out / "test_recall_vs_false_alarms.csv", index=False)
    pd.set_option("display.width", 250)
    print(curve.to_string(index=False))
    print(json.dumps(report["test_clips"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
