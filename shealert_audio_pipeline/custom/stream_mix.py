"""Experiment 6: more varied training audio, hard-example weighting and a 5-network MLP vote (no new recordings).

Why (experiment 5, custom/stream_boost.py): the 'hard' training audio and the Ridge+MLP ensemble each helped by
about 1 point on validation; the remaining misses are calm phrases and louder backgrounds; the false alarms come from
Normal speech and background. Candidates within 1-2 points of each other differ by about 2-3 validation events, so a
real gain must come from more varied data and steadier judges, not from a finer grid.

Design, declared before any result was seen (3-label set, features, Tier 1, windows and alarm logic unchanged):
  * Data: {base = experiment 5's nb05+extra+hard, base+mix}. 'mix' = 120 more minutes per dev fold (1-4), seed key
    'mix|fold{f}', the experiment 5 builder with wider, two-sided changes applied to EVERY class alike:
      bed uniform -40..-22 dBFS; gaps 2-9 s (denser speech); speech peak -6..-30 dBFS;
      p 0.6 pitch -2..+4 semitones and speed 0.88-1.18x; p 0.25 hard clipping (drive 1.5-4, a shout into a phone mic);
      p 0.2 short dropouts; p 0.4 reverb; phone band limit on everything (as before).
  * Hard-example weights ('hnm'): leave-one-fold-out Ridge (alpha 1000) p(Distress) for every training window
    (speakers never seen by that Ridge). Non-Distress windows in the top 10 % x3; Distress windows in the bottom
    10 % x2; on top of the class-balanced weights; mean weight 1. 'plain' = class-balanced only (experiment 5).
  * Judges: Ridge (alpha 300 / 1000); 'bag' = mean of 5 M0 MLPs (seeds 0-4, same recipe as experiment 5) read at
    epochs 10 / 20 / 30; 'ens' = mean of a Ridge (alpha 300 / 1000) and the bag at the same epochs.
  * Smoothing m = 1 / 2 / 3 (experiment 5's), then (threshold, k, n) per budget (two_stage.fit_operating_points).
  * Selection on the experiment 3/4/5 validation streams only (heads trained on folds 1-3): mean val recall at
    {1, 2, 5, 10} FA/h. Within 1 point of the best: less data, plain < hnm, Ridge < bag < ens, smaller m, then larger
    alpha / fewer epochs. Check: 'base|plain|ridge|a1000|m3' must reproduce experiment 5's 68.9.
  * Adopt only if the chosen candidate beats experiment 5's chosen detector (71.47) by more than 2 points.
  * Frozen test streams scored ONCE, only if adopted and only with --score-test (heads refitted on folds 1-4 with the
    chosen settings, operating points from validation).
SIMULATED streams; not a live-device test.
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
from custom.custom_data import load_custom_splits  # noqa: E402
from custom.hard_negatives import BUDGETS, separation  # noqa: E402
from custom.heads import FastRidgePath, class_balanced_weights  # noqa: E402
from custom.noise_pool import load_pool  # noqa: E402
from custom.preprocessing import load_audio  # noqa: E402
from custom.stream_boost import Mlp, scored  # noqa: E402
from custom.stream_sim import SR, db  # noqa: E402
from custom.stream_training import SELECTION_BUDGETS  # noqa: E402
from custom.stream_whisper import eval_whisper, train_windows  # noqa: E402
from custom.two_stage import build_streams, fit_operating_points, pooled_ci, raw_frame  # noqa: E402

REPO = PIPELINE_ROOT.parent
DATA = ("base", "base+mix")
KINDS = {"base": ("nb05", "extra", "hard"), "base+mix": ("nb05", "extra", "hard", "mix")}
HNM = ("plain", "hnm")
HEADS = ("ridge", "bag", "ens")
ALPHAS = (300.0, 1000.0)
EPOCHS = (10, 20, 30)
SEEDS = (0, 1, 2, 3, 4)
SMOOTH = (1, 2, 3)
MIX_BED_DBFS = (-40.0, -22.0)
MIX_GAP_S, MIX_LEVEL_DB = (2.0, 9.0), (-24.0, 0.0)
MIX_VOICE_P, MIX_SEMITONES, MIX_RATE = 0.6, (-2.0, 4.0), (0.88, 1.18)
MIX_CLIP_P, MIX_DRIVE, MIX_DROP_P, MIX_REVERB_P = 0.25, (1.5, 4.0), 0.2, 0.4
HNM_TOP, HNM_NEG, HNM_POS, HNM_ALPHA = 0.10, 3.0, 2.0, 1000.0
EXP5_KEY, EXP5_SCORE, ADOPT_MARGIN = "nb05+extra+hard|ens|e10|m3", 71.47, 2.0
CHECK_KEY, CHECK_SCORE = "base|plain|ridge|a1000|m3", 68.9
LABEL = "SIMULATED streams; experiment 6 (varied training audio, hard-example weights, 5-network MLP vote); not a live-device test"


# ----------------------------------------------------------------------------- pieces (unit-tested)
def mix_augment(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Two-sided voice change, phone-mic clipping, dropouts and reverb, each with its own probability."""
    import librosa

    y = y.astype(np.float32)
    if rng.random() < MIX_VOICE_P:
        y = librosa.effects.pitch_shift(y=y, sr=SR, n_steps=float(rng.uniform(*MIX_SEMITONES)))
        y = librosa.effects.time_stretch(y=y, rate=float(rng.uniform(*MIX_RATE)))
    if rng.random() < MIX_CLIP_P:
        y = A.hard_clip(y, float(rng.uniform(*MIX_DRIVE)))
    if rng.random() < MIX_DROP_P:
        y, _ = A.drop_segments(y, rng)
    if rng.random() < MIX_REVERB_P:
        y, _ = A.reverb(y, rng)
    return y.astype(np.float32)


def build_mix_stream(clips: pd.DataFrame, noise: List[np.ndarray], minutes: float, rng: np.random.Generator,
                     bed_dbfs: float, classes=(0, 1, 2)) -> tuple:
    """stream_sim.build_stream with mix_augment on every clip of every class, denser gaps and a wider level range."""
    n = int(minutes * 60 * SR)
    bed = np.concatenate([noise[int(rng.integers(len(noise)))] for _ in range(int(minutes * 60 / 3) + 4)])[:n]
    bed = bed / (np.sqrt(np.mean(bed ** 2)) + 1e-12) * db(bed_dbfs)
    out = bed.astype(np.float32).copy()
    pool = clips[clips["label"].isin(classes)]
    t, events = int(rng.uniform(2, 6) * SR), []
    while True:
        row = pool.iloc[int(rng.integers(len(pool)))]
        y = mix_augment(load_audio(row["path"]), rng)
        y = y / (np.max(np.abs(y)) + 1e-9) * db(-6.0 + float(rng.uniform(*MIX_LEVEL_DB)))
        if t + len(y) >= n:
            break
        out[t:t + len(y)] += y
        events.append({"start_s": t / SR, "end_s": (t + len(y)) / SR, "label": int(row["label"]), "filename": row["filename"]})
        t += len(y) + int(rng.uniform(*MIX_GAP_S) * SR)
    out = A.band_limit(np.clip(out, -1, 1))
    return out.astype(np.float32), events


def lean_ridge(x: np.ndarray, y: np.ndarray, w: np.ndarray, n_classes: int = 3, chunk: int = 8192) -> FastRidgePath:
    """heads.FastRidgePath computed chunk by chunk (no full float64 copies of x): same fields, same maths."""
    obj = FastRidgePath.__new__(FastRidgePath)
    n, d = x.shape
    mean = np.zeros(d)
    for i in range(0, n, chunk):
        mean += x[i:i + chunk].astype(np.float64).sum(axis=0)
    mean /= n
    var = np.zeros(d)
    for i in range(0, n, chunk):
        var += ((x[i:i + chunk].astype(np.float64) - mean) ** 2).sum(axis=0)
    sd = np.sqrt(var / n)
    scale = np.where(sd > 0, sd, 1.0)
    w = np.asarray(w, dtype=np.float64)
    sw = w / w.sum()
    t = -np.ones((n, n_classes))
    t[np.arange(n), y] = 1.0
    x_off = np.zeros(d)
    for i in range(0, n, chunk):
        x_off += sw[i:i + chunk] @ ((x[i:i + chunk].astype(np.float64) - mean) / scale)
    y_off = sw @ t
    gram, b = np.zeros((d, d)), np.zeros((d, n_classes))
    for i in range(0, n, chunk):
        xc = (x[i:i + chunk].astype(np.float64) - mean) / scale - x_off
        wc = w[i:i + chunk, None]
        gram += xc.T @ (xc * wc)
        b += xc.T @ ((t[i:i + chunk] - y_off) * wc)
    obj.mean, obj.scale, obj.x_off, obj.y_off, obj.b = mean, scale, x_off, y_off, b
    obj.eigval, obj.eigvec = np.linalg.eigh(gram)
    obj.vtb = obj.eigvec.T @ b
    return obj


def hard_example_weights(y: np.ndarray, p_oof: np.ndarray, base_w: np.ndarray, top: float = HNM_TOP,
                         neg: float = HNM_NEG, pos: float = HNM_POS) -> np.ndarray:
    """Up-weight non-Distress windows the out-of-fold Ridge scores most Distress-like, and Distress windows it scores
    least Distress-like. Mean weight 1."""
    w = np.asarray(base_w, dtype=np.float64).copy()
    is_d = y == 0
    if (~is_d).any():
        w[~is_d & (p_oof >= np.quantile(p_oof[~is_d], 1.0 - top))] *= neg
    if is_d.any():
        w[is_d & (p_oof <= np.quantile(p_oof[is_d], top))] *= pos
    return w / w.mean()


class Bag:
    """Mean of several M0 MLPs (different seeds), each with weight snapshots at the chosen epochs."""

    def __init__(self, x, y, w, epochs=EPOCHS, seeds=SEEDS, name: str = "bag"):
        self.members = [Mlp(x, y, w, epochs=epochs, seed=s, name=f"{name} net {k + 1}/{len(seeds)}")
                        for k, s in enumerate(seeds)]

    def proba(self, x: np.ndarray, epoch: int) -> np.ndarray:
        return np.mean([m.proba(x, epoch) for m in self.members], axis=0)


def order_key(r: Dict) -> tuple:
    """Simpler first: less data, plain < hnm, Ridge < bag < ens, smaller smoothing, larger alpha, fewer epochs."""
    return (DATA.index(r["data"]), HNM.index(r["weights"]), HEADS.index(r["head"]), r["smooth"],
            -(r["alpha"] or 0.0), r["epochs"] or 0)


def choose(rows: List[Dict], tol: float = 1.0) -> Dict:
    best = max(r["val_selection_score"] for r in rows)
    return sorted([r for r in rows if r["val_selection_score"] >= best - tol], key=order_key)[0]


def training(win: Dict, folds, data: str, weights: str, log=print) -> tuple:
    """Stacked windows of `folds` for `data`, with class-balanced (+ optional hard-example) weights."""
    sets = [(f, win[(k, f)]) for k in KINDS[data] for f in folds]
    x = np.concatenate([np.hstack([s["x"], s["w"]]) for _, s in sets]).astype(np.float32)
    y = np.concatenate([s["y"] for _, s in sets]).astype(int)
    fid = np.concatenate([np.full(len(s["y"]), f) for f, s in sets])
    w = class_balanced_weights(y)
    info = {"windows": int(len(y))}
    if weights == "hnm":
        p = np.empty(len(y))
        for f in folds:
            m = fid == f
            path = lean_ridge(x[~m], y[~m], class_balanced_weights(y[~m]))
            p[m] = path.model(HNM_ALPHA).predict_proba(x[m])[:, 0]
            log(f"  hard-example weights: out-of-fold Ridge for fold {f} done ({int(m.sum())} windows)")
        w = hard_example_weights(y, p, w)
        info.update({"hard_negatives": int(((y != 0) & (p >= np.quantile(p[y != 0], 1 - HNM_TOP))).sum()),
                     "hard_positives": int(((y == 0) & (p <= np.quantile(p[y == 0], HNM_TOP))).sum())})
    return x, y, w, info


def key_of(tag: str, head: str, alpha, epochs, m: int) -> str:
    mid = f"a{alpha:g}" if head == "ridge" else f"e{epochs}" if head == "bag" else f"a{alpha:g}|e{epochs}"
    return f"{tag}|{head}|{mid}|m{m}"


# ----------------------------------------------------------------------------- main
def main() -> int:
    pipe = PIPELINE_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, default=REPO / "audio data set fyp" / "custom dataset" / "dataset_fyp")
    ap.add_argument("--noise-dir", type=Path, default=REPO / "kaggle_custom" / "package" / "noise_pool")
    ap.add_argument("--work-dir", type=Path, default=pipe / "output" / "cached_embeddings" / "two_stage_streams")
    ap.add_argument("--out-dir", type=Path, default=pipe / "output" / "stream_mix")
    ap.add_argument("--exp5-dir", type=Path, default=pipe / "output" / "stream_boost")
    ap.add_argument("--yamnet-path", default=None)
    ap.add_argument("--score-test", action="store_true", help="score the frozen test streams once (only if adopted)")
    args = ap.parse_args()
    out, work = args.out_dir, args.work_dir
    (out / "models").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"{msg} ({time.time() - t0:.0f}s)", flush=True)

    import whisper
    from cascade.tier1_vad import Tier1VAD
    from models.yamnet_classifier import load_yamnet_backbone
    from provenance import run_identity

    tier1, yamnet = Tier1VAD(), load_yamnet_backbone(args.yamnet_path)
    wmodel = whisper.load_model("tiny", device="cpu")
    df = load_custom_splits(args.custom_root)

    # ---------------- training windows: experiment 5's cached sets + the new 'mix' set
    win, counts = {}, {}
    train_pool = load_pool(args.noise_dir, "train")
    for kind in ("nb05", "extra", "hard", "mix"):
        for f in (1, 2, 3, 4):
            path = work / f"train_{kind}_fold{f}.npz"
            if path.exists():
                d = np.load(path); win[(kind, f)] = {k: d[k] for k in ("x", "w", "y")}
            else:
                assert kind == "mix", f"{path} missing: run custom/stream_whisper.py and custom/stream_boost.py first"
                print(f"building MIX training audio, fold {f} (6 streams x 20 min) ...", flush=True)
                win[(kind, f)] = train_windows(df[df["fold"] == f], train_pool, f"mix|fold{f}", yamnet, tier1, wmodel,
                                               builder=build_mix_stream, bed_range=MIX_BED_DBFS, log=f"mix fold {f}")
                np.savez(path, **win[(kind, f)])
            y = win[(kind, f)]["y"]
            counts[f"{kind}|fold{f}"] = {c: int((y == i).sum()) for i, c in enumerate(("Distress", "Aggression", "Normal"))}
            log(f"training windows {kind} fold {f}: {counts[f'{kind}|fold{f}']}")

    def judges(folds, data, weights, epochs=EPOCHS, tag=""):
        x, y, w, info = training(win, folds, data, weights, log)
        log(f"training set [{data}|{weights}{tag}]: {info}")
        path = lean_ridge(x, y, w)
        log(f"  Ridge fitted [{data}|{weights}{tag}]")
        bag = Bag(x, y, w, epochs=epochs, name=f"MLP [{data}|{weights}{tag}]")
        return path, bag, info

    # ---------------- validation
    val = build_streams("val", df, args.noise_dir, yamnet, tier1, work)
    wval, _ = eval_whisper("val", df, args.noise_dir, val, wmodel, work)
    feats_val = [np.hstack([s["feats"], w]) for s, w in zip(val, wval)]
    rows, ops, set_info = [], {}, {}
    for data in DATA:
        for weights in HNM:
            tag = f"{data}|{weights}"
            path, bag, set_info[tag] = judges([1, 2, 3], data, weights)
            pr = {a: [path.model(a).predict_proba(fv)[:, 0] for fv in feats_val] for a in ALPHAS}
            pb = {e: [bag.proba(fv, e)[:, 0] for fv in feats_val] for e in EPOCHS}
            heads = ([("ridge", a, None) for a in ALPHAS] + [("bag", None, e) for e in EPOCHS]
                     + [("ens", a, e) for a in ALPHAS for e in EPOCHS])
            for head, alpha, epochs in heads:
                p = (pr[alpha] if head == "ridge" else pb[epochs] if head == "bag"
                     else [0.5 * (a_ + b_) for a_, b_ in zip(pr[alpha], pb[epochs])])
                for m in SMOOTH:
                    key = key_of(tag, head, alpha, epochs, m)
                    ops[key] = fit_operating_points(scored(p, val, m), BUDGETS)
                    row = {"key": key, "data": data, "weights": weights, "head": head, "alpha": alpha, "epochs": epochs,
                           "smooth": m,
                           **{f"val_recall_at_{b:g}_fa_per_h": round(100 * ops[key][b]["val_recall"], 1) for b in BUDGETS},
                           **{f"val_fa_per_h_at_{b:g}": round(ops[key][b]["val_fa_per_hour"], 2) for b in BUDGETS}}
                    if m == 1:
                        row.update(separation([(raw_frame(s["frame"], pi), s["content"]) for s, pi in zip(val, p)]))
                    row["val_selection_score"] = round(float(np.mean([row[f"val_recall_at_{b:g}_fa_per_h"] for b in SELECTION_BUDGETS])), 2)
                    rows.append(row)
                    log(f"val {key}: score {row['val_selection_score']} | recall@0.5/1/2/5/10/30 FA/h "
                        f"{[row[f'val_recall_at_{b:g}_fa_per_h'] for b in BUDGETS]}")
            del path, bag, pr, pb
    check = {r["key"]: r for r in rows}[CHECK_KEY]["val_selection_score"]
    chosen = choose(rows)
    adopt = bool(chosen["val_selection_score"] > EXP5_SCORE + ADOPT_MARGIN)
    pd.DataFrame(rows).to_csv(out / "val_candidates.csv", index=False)
    validation = {"label": LABEL, "identity": run_identity(splits_file=args.custom_root / "dataset_splits.csv",
                  extra={"data": KINDS, "weights": HNM, "heads": HEADS, "alphas": ALPHAS, "epochs": EPOCHS, "seeds": SEEDS,
                         "smooth": SMOOTH, "mix": {"bed_dbfs": MIX_BED_DBFS, "gap_s": MIX_GAP_S, "level_db": MIX_LEVEL_DB,
                                                   "voice_p": MIX_VOICE_P, "semitones": MIX_SEMITONES, "rate": MIX_RATE,
                                                   "clip_p": MIX_CLIP_P, "drive": MIX_DRIVE, "drop_p": MIX_DROP_P,
                                                   "reverb_p": MIX_REVERB_P},
                         "hnm": {"top": HNM_TOP, "neg_factor": HNM_NEG, "pos_factor": HNM_POS, "ridge_alpha": HNM_ALPHA},
                         "adopt_rule": f"> experiment 5 '{EXP5_KEY}' ({EXP5_SCORE}) + {ADOPT_MARGIN}"}),
                  "train_window_counts": counts, "training_sets": set_info,
                  "reproduction_check_experiment5": {"key": CHECK_KEY, "expected": CHECK_SCORE, "got": check},
                  "validation_table": rows, "chosen_on_validation": chosen["key"], "chosen": chosen, "adopted": adopt,
                  "operating_points": {k: {f"{b:g}": op for b, op in o.items()} for k, o in ops.items()}}
    (out / "stream_mix_validation.json").write_text(json.dumps(validation, indent=2, default=float))
    top = sorted(rows, key=lambda r: -r["val_selection_score"])[:10]
    print("top validation candidates:\n" + "\n".join(f"  {r['key']}: {r['val_selection_score']}" for r in top), flush=True)
    print(f"check (experiment 5 reproduced): {check} vs {CHECK_SCORE}", flush=True)
    log(f"chosen on validation: {chosen['key']} (score {chosen['val_selection_score']}); experiment 5: {EXP5_SCORE} -> "
        f"adopted: {adopt}")
    if not (args.score_test and adopt):
        print("frozen test not touched" + ("" if adopt else " (not adopted)"))
        return 0

    # ---------------- frozen test streams, scored once
    test = build_streams("test", df, args.noise_dir, yamnet, tier1, work)
    wtest, _ = eval_whisper("test", df, args.noise_dir, test, wmodel, work)
    feats_test = [np.hstack([s["feats"], w]) for s, w in zip(test, wtest)]
    c = chosen
    epochs = (c["epochs"],) if c["head"] != "ridge" else (EPOCHS[0],)
    seeds = SEEDS if c["head"] != "ridge" else SEEDS[:1]
    x, y, w, info = training(win, [1, 2, 3, 4], c["data"], c["weights"], log)
    log(f"final training set [{c['data']}|{c['weights']}, folds 1-4]: {info}")
    path = lean_ridge(x, y, w)
    bag = Bag(x, y, w, epochs=epochs, seeds=seeds, name=f"MLP [{c['data']}|{c['weights']}, folds 1-4]") if c["head"] != "ridge" else None
    del x

    def prob(fv):
        if c["head"] == "ridge":
            return path.model(c["alpha"]).predict_proba(fv)
        pb_ = bag.proba(fv, c["epochs"])
        return pb_ if c["head"] == "bag" else 0.5 * (pb_ + path.model(c["alpha"]).predict_proba(fv))

    p = [prob(fv)[:, 0] for fv in feats_test]
    np.savez(out / "test_p_distress.npz", **{f"p{i}": pi for i, pi in enumerate(p)})
    sc = scored(p, test, c["smooth"])
    curve, by_bed = [], []
    for b in BUDGETS:
        op = ops[c["key"]][b]
        curve.append({"candidate": c["key"], "budget_fa_per_h": b, **pooled_ci(op, sc)})
        for bed in sorted({s["bed"] for s in test}):
            by_bed.append({"budget_fa_per_h": b, "bed_dbfs": bed, **pooled_ci(op, [x_ for x_, s in zip(sc, test) if s["bed"] == bed])})
    if c["head"] in ("ridge", "ens"):
        w_, b_ = path.model(c["alpha"]).folded_dense()
        np.savez(out / "models" / "boost_ridge_dense.npz", kernel=w_.astype(np.float32), bias=b_.astype(np.float32))
    if c["head"] in ("bag", "ens"):
        for k, m_ in enumerate(bag.members):
            m_.model.set_weights(m_.snaps[c["epochs"]])
            m_.model.save(out / "models" / f"boost_mlp_seed{k}.keras")
        sc0 = bag.members[0].scaler
        np.savez(out / "models" / "boost_mlp_scaler.npz", mean=sc0.mean_, scale=sc0.scale_)
    exp5 = json.loads((args.exp5_dir / "stream_boost_results.json").read_text())["test_curve"]
    report = {**validation, "test_scored_once_for": c["key"], "test_hours": round(sum(s["hours"] for s in test), 2),
              "test_separation": separation([(raw_frame(s["frame"], pi), s["content"]) for s, pi in zip(test, p)]),
              "test_curve": curve, "test_curve_by_bed": by_bed, "experiment5_test_curve": exp5}
    (out / "stream_mix_results.json").write_text(json.dumps(report, indent=2, default=float))
    table = pd.DataFrame(curve)
    table.to_csv(out / "test_recall_vs_false_alarms.csv", index=False)
    pd.set_option("display.width", 250)
    print(table[["budget_fa_per_h", "k_of_n", "val_recall_pct", "distress_hits", "distress_events", "event_recall_pct",
                 "event_recall_ci95", "false_alarms", "fa_per_hour", "fa_per_hour_ci95"]].to_string(index=False))
    print(pd.DataFrame(by_bed)[["budget_fa_per_h", "bed_dbfs", "event_recall_pct", "event_recall_ci95", "fa_per_hour"]].to_string(index=False))
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
