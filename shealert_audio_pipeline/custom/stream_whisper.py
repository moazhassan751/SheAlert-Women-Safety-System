"""Experiment 4: one stream-trained YAMNet + Whisper model on EVERY Tier-1 window (short-window Whisper encoder).

Why (from experiment 3, custom/two_stage.py):
  * Whisper features are what find Distress inside a stream (two-stage test recall about 3x stage 1 alone).
  * The stage-1 gate loses most events: the validation score was still rising at the largest declared share (30 %),
    and in the laptop demo most misses never reached Whisper.
  * The Whisper confirmer was trained on neat centred clips, not on stream windows (notebook 05 showed that
    stream-style training is what helps in streams).
Whisper tiny's encoder can run on the 3 s window alone instead of the window plus 27 s of zero padding (positional
embeddings 0-149 only). Measured on the laptop CPU (scratch benchmark, 32 dataset clips): 330 -> 25 ms per window,
features cosine 0.97-0.98 to the padded task 2a recipe. That is cheap enough to score every window and to train on
stream windows.

Design, declared before any result was seen (3-label set unchanged, Tier 2 off, temperature 1.0):
  * Features per window: YAMNet mean+max (2048-d, unchanged) + Whisper-tiny encoder on the 3 s window only, mean+max
    over its 150 frames (768-d) = 2816-d. Same make_window (zero pad) as everywhere.
  * Training windows: notebook 05's training streams rebuilt locally with the same builder and seeds (dev folds 1-4,
    120 min per fold in 6 streams, TRAIN noise, hop 1 s, Tier-1 windows, notebook 05 labels and dropped ambiguous
    windows). Check first: rebuilt window counts per label vs the saved notebook 05 windows.
    'nb05+extra' adds 120 more minutes per fold from new seeds (seed key 'extra|fold{f}'), same builder.
  * Candidates: data {nb05, nb05+extra} x Ridge alpha {100, 1000, 10000}; class-balanced weights.
  * Validation: the experiment 3 validation streams (fold 4 + val noise; 4.0 h), every Tier-1 window scored; heads
    trained on folds 1-3. (threshold, k, n) per budget with two_stage.fit_operating_points (dense grid).
    Score = mean val Distress event recall at {1, 2, 5, 10} FA/h (notebook 05 / experiment 3 score).
    Within 1 point of the best: less data first, then larger alpha.
  * Adopt only if the chosen candidate's score beats experiment 3's chosen detector (clip_concat|share_30pct, read
    from output/two_stage/two_stage_validation.json) by more than 1 point. Otherwise experiment 3 stays and the frozen
    test is not used.
  * Frozen test streams (experiment 3's test streams), scored ONCE, only if adopted and only with --score-test: the
    chosen candidate, heads trained on folds 1-4, operating points from validation. Clopper-Pearson CI for event
    recall, Poisson CI for FA/h, pooled and per bed level. Experiment 3's test results are read from its saved file
    (not re-scored).
SIMULATED streams; not a live-device test.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

import custom.augment_v2 as A  # noqa: E402
from custom.custom_data import TEST_FOLD, load_custom_splits  # noqa: E402
from custom.hard_negatives import BUDGETS, separation, stream_features  # noqa: E402
from custom.noise_pool import load_pool  # noqa: E402
from custom.preprocessing import make_window  # noqa: E402
from custom.stream_sim import SR, build_stream  # noqa: E402
from custom.stream_training import SELECTION_BUDGETS, TRAIN_BED_DBFS, train_window_labels  # noqa: E402
from custom.two_stage import (STREAM_FOLD, build_streams, combined_frame, fit_operating_points, pooled_ci,  # noqa: E402
                              raw_frame, split_audio)
from custom.whisper_extract import pool_frames  # noqa: E402

REPO = PIPELINE_ROOT.parent
WIN = int(3.0 * SR)
DATA = ("nb05", "nb05+extra")  # less data first
ALPHAS = (100.0, 1000.0, 10000.0)
TRAIN_MINUTES, TRAIN_STREAMS = 120.0, 6  # notebook 05's defaults
SEED_KEYS = {"nb05": "train|fold{f}", "extra": "extra|fold{f}"}
EXP3_KEY = "clip_concat|share_30pct"
ADOPT_MARGIN = 1.0
LABEL = ("SIMULATED streams; experiment 4 (stream-trained YAMNet + short-window Whisper on every Tier-1 window); "
         "not a live-device test; Tier 2 off; temperature 1.0")


# ----------------------------------------------------------------------------- short-window Whisper (unit-tested)
def encoder_forward(enc, mel):
    """openai-whisper AudioEncoder.forward without the fixed 30 s length: positional embeddings 0..T-1 only.
    Identical to enc(mel) when mel is the full 3000 frames (tests/test_stream_whisper.py checks it)."""
    import torch.nn.functional as F

    x = F.gelu(enc.conv1(mel))
    x = F.gelu(enc.conv2(x))
    x = x.permute(0, 2, 1)
    if x.shape[1] > enc.positional_embedding.shape[0]:
        raise ValueError("input longer than Whisper's 30 s context")
    x = (x + enc.positional_embedding[: x.shape[1]]).to(x.dtype)
    for block in enc.blocks:
        x = block(x)
    return enc.ln_post(x)


def encode_short(model, windows: List[np.ndarray]) -> np.ndarray:
    """3 s windows -> (n, 2 x d_model): log-mel of the window alone (300 frames) -> encoder (150 frames) -> mean+max."""
    import torch
    import whisper

    mels = torch.stack([whisper.log_mel_spectrogram(torch.from_numpy(np.ascontiguousarray(w, np.float32)), n_mels=model.dims.n_mels)
                        for w in windows])
    with torch.no_grad():
        return pool_frames(encoder_forward(model.encoder, mels).numpy())


def encode_starts(model, audio: np.ndarray, starts: np.ndarray, batch: int = 32, log: Optional[str] = None) -> np.ndarray:
    """Short-window Whisper features of the 3 s windows of `audio` starting at `starts` (samples).
    With `log`, prints a progress line every 40 batches."""
    out = np.empty((len(starts), 2 * model.dims.n_audio_state), np.float32)
    n_batches = (len(starts) + batch - 1) // batch
    for j in range(0, len(starts), batch):
        out[j:j + batch] = encode_short(model, [make_window(audio[s:s + WIN], pad="zero") for s in starts[j:j + batch]])
        if log and ((j // batch + 1) % 40 == 0 or j // batch + 1 == n_batches):
            print(f"    {log}: Whisper batch {j // batch + 1}/{n_batches} ({min(j + batch, len(starts))} windows)", flush=True)
    return out


# ----------------------------------------------------------------------------- data
def train_windows(clips: pd.DataFrame, pool, seed_key: str, yamnet, tier1, wmodel,
                  minutes: float = TRAIN_MINUTES, n_streams: int = TRAIN_STREAMS,
                  builder: Callable = build_stream, bed_range=TRAIN_BED_DBFS, log: Optional[str] = None) -> Dict[str, np.ndarray]:
    """stream_training.build_train_windows (same builder, seeds, hop 1 s, labels) plus short-window Whisper features.
    `builder` and `bed_range` default to notebook 05's; experiment 5 passes a harder builder."""
    assert not (clips["fold"] == TEST_FOLD).any(), "test-fold clips must never enter training streams"
    rng = np.random.default_rng(A.stable_seed(seed_key, "stream-train"))
    xs, ws, ys = [], [], []
    for k in range(n_streams):
        bed = float(rng.uniform(*bed_range))
        audio, events = builder(clips, pool, minutes / n_streams, rng, bed)
        frame, f = stream_features(audio, yamnet, tier1, 1.0)
        lab = train_window_labels(frame, events)
        keep = (frame["feat_idx"] >= 0).to_numpy() & (lab >= 0)
        starts = np.round(frame.loc[keep, "t_s"].to_numpy() * SR).astype(np.int64)
        xs.append(f[frame.loc[keep, "feat_idx"].to_numpy()]); ys.append(lab[keep])
        ws.append(encode_starts(wmodel, audio, starts, log=f"{log} stream {k + 1}/{n_streams} (bed {bed:.1f} dBFS)" if log else None))
    return {"x": np.concatenate(xs).astype(np.float32), "w": np.concatenate(ws), "y": np.concatenate(ys).astype(int)}


def eval_whisper(split: str, df: pd.DataFrame, noise_dir: Path, streams: List[Dict], wmodel, work: Path) -> tuple:
    """Short-window Whisper features for every Tier-1 window of the cached experiment 3 streams (rebuilt from their
    seeds; the rebuilt events must equal the cached ones). Cached in `work`."""
    path = work / f"whisper_short_{split}.npz"
    if path.exists():
        d = np.load(path)
        if all(f"w{i}" in d.files and len(d[f"w{i}"]) == len(s["feats"]) for i, s in enumerate(streams)):
            return [d[f"w{i}"] for i in range(len(streams))], json.loads(str(d["stats"]))
    clips, out, t0, n = df[df["fold"] == STREAM_FOLD[split]], [], time.time(), 0
    for i, (_, kind, audio, events) in enumerate(split_audio(split, clips, load_pool(noise_dir, split))):
        if events != streams[i]["events"]:
            raise RuntimeError(f"{split} stream {i}: the rebuilt events differ from the cached ones")
        fr = streams[i]["frame"]
        m = (fr["feat_idx"] >= 0).to_numpy()  # feat_idx runs in time order
        starts = np.round(fr.loc[m, "t_s"].to_numpy() * SR).astype(np.int64)
        tb = time.time()
        out.append(encode_starts(wmodel, audio, starts))
        n += len(starts)
        print(f"  short Whisper {split} {kind}: {len(starts)} windows ({time.time() - tb:.0f}s)", flush=True)
    stats = {"windows": n, "seconds_total_incl_stream_rebuild": round(time.time() - t0, 1)}
    np.savez(path, stats=np.array(json.dumps(stats)), **{f"w{i}": w for i, w in enumerate(out)})
    return out, stats


def stacked(sets: List[Dict]) -> tuple:
    x = np.concatenate([np.hstack([s["x"], s["w"]]) for s in sets])
    return x, np.concatenate([s["y"] for s in sets]).astype(int)


def ridge_path(sets: List[Dict]):
    """StandardScaler + Ridge path (any alpha) on the stacked windows, class-balanced weights (notebook 05)."""
    from custom.heads import FastRidgePath, class_balanced_weights

    x, y = stacked(sets)
    return FastRidgePath(x, y, class_balanced_weights(y))


def training_sets(win: Dict, folds, data: str) -> List[Dict]:
    return [win[("nb05", f)] for f in folds] + ([win[("extra", f)] for f in folds] if data == "nb05+extra" else [])


def choose(rows: List[Dict], tol: float = 1.0) -> Dict:
    """Best validation score; within `tol` points of it: less data first, then larger alpha."""
    best = max(r["val_selection_score"] for r in rows)
    near = [r for r in rows if r["val_selection_score"] >= best - tol]
    return sorted(near, key=lambda r: (DATA.index(r["data"]), -r["alpha"]))[0]


def score_streams(model, streams: List[Dict], wfeats: List[np.ndarray]) -> tuple:
    p = [model.predict_proba(np.hstack([s["feats"], w]))[:, 0] for s, w in zip(streams, wfeats)]
    scored = [(combined_frame(s["frame"], pi, None, None), s["events"], s["hours"]) for s, pi in zip(streams, p)]
    return p, scored


# ----------------------------------------------------------------------------- main
def main() -> int:
    pipe = PIPELINE_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, default=REPO / "audio data set fyp" / "custom dataset" / "dataset_fyp")
    ap.add_argument("--noise-dir", type=Path, default=REPO / "kaggle_custom" / "package" / "noise_pool")
    ap.add_argument("--nb05-dir", type=Path, default=REPO / "kaggle_custom" / "results_stream_training")
    ap.add_argument("--exp3-dir", type=Path, default=pipe / "output" / "two_stage")
    ap.add_argument("--work-dir", type=Path, default=pipe / "output" / "cached_embeddings" / "two_stage_streams")
    ap.add_argument("--out-dir", type=Path, default=pipe / "output" / "stream_whisper")
    ap.add_argument("--yamnet-path", default=None)
    ap.add_argument("--score-test", action="store_true", help="score the frozen test streams once (only if adopted)")
    args = ap.parse_args()
    out, work = args.out_dir, args.work_dir
    (out / "models").mkdir(parents=True, exist_ok=True); work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    import whisper
    from cascade.tier1_vad import Tier1VAD  # required, as in experiment 3
    from models.yamnet_classifier import load_yamnet_backbone
    from provenance import run_identity

    tier1 = Tier1VAD()
    yamnet = load_yamnet_backbone(args.yamnet_path)
    wmodel = whisper.load_model("tiny", device="cpu")
    df = load_custom_splits(args.custom_root)

    # ---------------- training windows (dev folds only), cached per fold and seed set
    train_pool = load_pool(args.noise_dir, "train")
    win, counts, repro = {}, {}, {}
    for kind in ("nb05", "extra"):
        for f in (1, 2, 3, 4):
            path = work / f"train_{kind}_fold{f}.npz"
            if path.exists():
                d = np.load(path); win[(kind, f)] = {k: d[k] for k in ("x", "w", "y")}
            else:
                win[(kind, f)] = train_windows(df[df["fold"] == f], train_pool, SEED_KEYS[kind].format(f=f), yamnet, tier1, wmodel)
                np.savez(path, **win[(kind, f)])
            y = win[(kind, f)]["y"]
            counts[f"{kind}|fold{f}"] = {c: int((y == i).sum()) for i, c in enumerate(("Distress", "Aggression", "Normal"))}
            if kind == "nb05":  # check: notebook 05's saved windows (Kaggle) vs the local rebuild
                saved = np.load(args.nb05_dir / f"train_stream_windows_fold{f}.npz")
                same = saved["x"].shape == win[(kind, f)]["x"].shape and np.array_equal(saved["y"], y)
                repro[f"fold{f}"] = {"saved_counts": {c: int((saved["y"] == i).sum()) for i, c in enumerate(("Distress", "Aggression", "Normal"))},
                                     "local_counts": counts[f"{kind}|fold{f}"], "same_windows": bool(same),
                                     "max_abs_yamnet_diff": float(np.max(np.abs(saved["x"] - win[(kind, f)]["x"]))) if same else None}
            print(f"training windows {kind} fold {f}: {counts[f'{kind}|fold{f}']} ({time.time() - t0:.0f}s)", flush=True)
    print(f"reproduction check (notebook 05 training windows): {json.dumps(repro)}", flush=True)

    # ---------------- validation: experiment 3's fold-4 streams, every Tier-1 window; heads on folds 1-3
    val = build_streams("val", df, args.noise_dir, yamnet, tier1, work)
    wval, wstats = eval_whisper("val", df, args.noise_dir, val, wmodel, work)
    exp3 = json.loads((args.exp3_dir / "two_stage_validation.json").read_text())
    exp3_row = {r["key"]: r for r in exp3["validation_table"]}[EXP3_KEY]
    rows, ops = [], {}
    for data in DATA:
        path = ridge_path(training_sets(win, [1, 2, 3], data))
        for alpha in ALPHAS:
            key = f"{data}|a{alpha:g}"
            p, scored = score_streams(path.model(alpha), val, wval)
            ops[key] = fit_operating_points(scored, BUDGETS)
            sep = separation([(raw_frame(s["frame"], pi), s["content"]) for s, pi in zip(val, p)])
            row = {"key": key, "data": data, "alpha": alpha, **sep,
                   **{f"val_recall_at_{b:g}_fa_per_h": round(100 * ops[key][b]["val_recall"], 1) for b in BUDGETS},
                   **{f"val_fa_per_h_at_{b:g}": round(ops[key][b]["val_fa_per_hour"], 2) for b in BUDGETS}}
            row["val_selection_score"] = round(float(np.mean([row[f"val_recall_at_{b:g}_fa_per_h"] for b in SELECTION_BUDGETS])), 2)
            rows.append(row)
            print(f"val {key}: score {row['val_selection_score']} | recall@0.5/1/2/5/10/30 FA/h "
                  f"{[row[f'val_recall_at_{b:g}_fa_per_h'] for b in BUDGETS]} | AUC {sep.get('auc_distress_vs_noise')} ({time.time() - t0:.0f}s)", flush=True)
        del path
    chosen = choose(rows)
    adopt = bool(chosen["val_selection_score"] > exp3_row["val_selection_score"] + ADOPT_MARGIN)
    pd.DataFrame(rows).to_csv(out / "val_candidates.csv", index=False)
    identity = run_identity(splits_file=args.custom_root / "dataset_splits.csv",
                            extra={"tier1": "webrtcvad Tier1VAD", "whisper": "openai-whisper tiny, 3 s window only (no 30 s pad)",
                                   "train_minutes_per_fold": TRAIN_MINUTES, "train_streams_per_fold": TRAIN_STREAMS, "seed_keys": SEED_KEYS,
                                   "data": DATA, "alphas": ALPHAS, "selection_score": f"mean val Distress event recall at {SELECTION_BUDGETS} FA/h",
                                   "adopt_rule": f"chosen score > experiment 3 '{EXP3_KEY}' score + {ADOPT_MARGIN}"})
    validation = {"label": LABEL, "identity": identity, "train_window_counts": counts, "reproduction_check": repro,
                  "whisper_val": wstats, "validation_table": rows, "chosen_on_validation": chosen["key"],
                  "experiment3_reference": {k: exp3_row[k] for k in exp3_row if k.startswith("val_") or k == "key"},
                  "adopted": adopt, "operating_points": {k: {f"{b:g}": op for b, op in o.items()} for k, o in ops.items()}}
    (out / "stream_whisper_validation.json").write_text(json.dumps(validation, indent=2, default=float))
    print(f"chosen on validation: {chosen['key']} (score {chosen['val_selection_score']}); experiment 3: "
          f"{exp3_row['val_selection_score']} -> adopted: {adopt} ({time.time() - t0:.0f}s)", flush=True)
    if not (args.score_test and adopt):
        print("frozen test not touched" + ("" if adopt else " (not adopted)"))
        return 0

    # ---------------- frozen test streams, scored once: chosen candidate, heads on folds 1-4
    test = build_streams("test", df, args.noise_dir, yamnet, tier1, work)
    wtest, wstats_t = eval_whisper("test", df, args.noise_dir, test, wmodel, work)
    model = ridge_path(training_sets(win, [1, 2, 3, 4], chosen["data"])).model(chosen["alpha"])
    p, scored = score_streams(model, test, wtest)
    curve, by_bed = [], []
    for b in BUDGETS:
        op = ops[chosen["key"]][b]
        curve.append({"candidate": chosen["key"], "budget_fa_per_h": b, **pooled_ci(op, scored)})
        for bed in sorted({s["bed"] for s in test}):
            sub = [sc for sc, s in zip(scored, test) if s["bed"] == bed]
            by_bed.append({"budget_fa_per_h": b, "bed_dbfs": bed, **pooled_ci(op, sub)})
    exp3_test = [r for r in json.loads((args.exp3_dir / "two_stage_results.json").read_text())["test_curve"] if r["candidate"] == EXP3_KEY]
    w, b_ = model.folded_dense()
    np.savez(out / "models" / "stream_concat_ridge_dense.npz", kernel=w.astype(np.float32), bias=b_.astype(np.float32),
             note=np.array(f"{chosen['key']}; input = YAMNet mean+max (2048) + short-window Whisper-tiny mean+max (768); "
                           "logits = x @ kernel + bias; probs = softmax(logits), T=1.0; trained on folds 1-4 stream windows"))
    report = {**validation, "test_scored_once_for": chosen["key"], "whisper_test": wstats_t,
              "test_hours": round(sum(s["hours"] for s in test), 2),
              "test_separation": separation([(raw_frame(s["frame"], pi), s["content"]) for s, pi in zip(test, p)]),
              "test_curve": curve, "test_curve_by_bed": by_bed, "experiment3_test_curve": exp3_test}
    (out / "stream_whisper_results.json").write_text(json.dumps(report, indent=2, default=float))
    table = pd.DataFrame(curve)
    table.to_csv(out / "test_recall_vs_false_alarms.csv", index=False)
    pd.set_option("display.width", 250)
    print(table[["budget_fa_per_h", "k_of_n", "val_recall_pct", "distress_hits", "distress_events", "event_recall_pct",
                 "event_recall_ci95", "false_alarms", "fa_per_hour", "fa_per_hour_ci95"]].to_string(index=False))
    print(pd.DataFrame(by_bed)[["budget_fa_per_h", "bed_dbfs", "event_recall_pct", "event_recall_ci95", "fa_per_hour"]].to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
