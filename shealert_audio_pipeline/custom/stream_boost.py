"""Experiment 5: boost experiment 4 (stream-trained YAMNet + short-window Whisper on every window) without new recordings.

Why (experiment 4, custom/stream_whisper.py, frozen test streams): recall at the strict setting is 69 % over the quieter
background (-45 dBFS) but 32 % over the louder one (-30 dBFS); the alarm needs 3 of 4 windows in a row, which short calm
phrases often miss; the judge is a single linear model; the Distress recordings are calm (about 5 % reach scream-range
pitch).

Design, declared before any result was seen (3-label set unchanged, Tier 2 off, temperature 1.0):
  * Features: unchanged (YAMNet 2048 + short-window Whisper-tiny 768 on every Tier-1 window).
  * Data: {nb05+extra (experiment 4's chosen data), nb05+extra+hard}. 'hard' = 120 more minutes per dev fold (1-4),
    seed key 'hard|fold{f}', the notebook 05 builder with (a) a louder background, bed uniform in -36..-24 dBFS, and
    (b) voice augmentation on half of the clips of EVERY class alike: pitch up 0.5-3 semitones, speed 1.00-1.15x.
  * Judges: Ridge (alpha 300 / 1000 / 3000, class-balanced) ; MLP (M0 recipe: 2816 -> 256 -> 64 -> 3, batch 64,
    Adam 1e-3, class-balanced, seed 0) read at epochs 5 / 10 / 20 / 30 ; ensemble = mean of the Ridge alpha 1000 and
    MLP probabilities at the same epochs.
  * Smoothing: p(Distress) averaged over the last m windows (m = 1, 2, 3; a non-voice window counts 0; m = 1 is
    experiment 4), then the same (threshold, k, n) fit per budget (two_stage.fit_operating_points).
  * Selection on the experiment 3/4 validation streams only (heads trained on folds 1-3): mean val recall at
    {1, 2, 5, 10} FA/h. Within 1 point of the best: less data, Ridge < MLP < ensemble, smaller m, then the larger
    alpha / fewer epochs. Check: 'nb05+extra | ridge a1000 | m1' must reproduce experiment 4's 68.75.
  * Adopt only if the chosen candidate beats experiment 4 (68.75) by more than 2 points (bigger grid than before).
  * Frozen test streams scored ONCE, only if adopted and only with --score-test (heads refitted on folds 1-4 with
    the chosen settings, operating points from validation).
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
from custom.noise_pool import load_pool  # noqa: E402
from custom.preprocessing import load_audio  # noqa: E402
from custom.stream_sim import SR, db  # noqa: E402
from custom.stream_training import SELECTION_BUDGETS  # noqa: E402
from custom.stream_whisper import eval_whisper, ridge_path, stacked, train_windows  # noqa: E402
from custom.two_stage import build_streams, combined_frame, fit_operating_points, pooled_ci, raw_frame  # noqa: E402

REPO = PIPELINE_ROOT.parent
DATA = ("nb05+extra", "nb05+extra+hard")
HEADS = ("ridge", "mlp", "ens")
ALPHAS = (300.0, 1000.0, 3000.0)
ENS_ALPHA = 1000.0
EPOCHS = (5, 10, 20, 30)
SMOOTH = (1, 2, 3)
HARD_BED_DBFS = (-36.0, -24.0)
VOICE_P, SEMITONES, RATE = 0.5, (0.5, 3.0), (1.0, 1.15)
EXP4_SCORE, ADOPT_MARGIN = 68.75, 2.0
LABEL = "SIMULATED streams; experiment 5 (harder training audio, MLP / ensemble judges, smoothing); not a live-device test"


# ----------------------------------------------------------------------------- pieces (unit-tested)
def smooth(frame: pd.DataFrame, m: int) -> pd.DataFrame:
    """Mean p(Distress) of the last m windows (a non-voice window counts 0); non-voice windows stay NaN (never pass)."""
    if m == 1:
        return frame
    p = frame["p_distress"].to_numpy()
    s = np.convolve(np.nan_to_num(p, nan=0.0), np.ones(m) / m)[: len(p)]
    out = frame.copy()
    out["p_distress"] = np.where(np.isnan(p), np.nan, s)
    return out


def voice_augment(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pitch up 0.5-3 semitones and speed up 1.00-1.15x (a crude imitation of a more urgent voice)."""
    import librosa

    out = librosa.effects.pitch_shift(y=y.astype(np.float32), sr=SR, n_steps=float(rng.uniform(*SEMITONES)))
    return librosa.effects.time_stretch(y=out, rate=float(rng.uniform(*RATE))).astype(np.float32)


def build_hard_stream(clips: pd.DataFrame, noise: List[np.ndarray], minutes: float, rng: np.random.Generator,
                      bed_dbfs: float, classes=(0, 1, 2), reverb_p: float = 0.3) -> tuple:
    """stream_sim.build_stream (same placement, levels, reverb, band limit) + voice augmentation on VOICE_P of the
    clips of every class alike."""
    n = int(minutes * 60 * SR)
    bed = np.concatenate([noise[int(rng.integers(len(noise)))] for _ in range(int(minutes * 60 / 3) + 4)])[:n]
    bed = bed / (np.sqrt(np.mean(bed ** 2)) + 1e-12) * db(bed_dbfs)
    out = bed.astype(np.float32).copy()
    pool = clips[clips["label"].isin(classes)]
    t, events = int(rng.uniform(2, 6) * SR), []
    while True:
        row = pool.iloc[int(rng.integers(len(pool)))]
        y = load_audio(row["path"])
        if rng.random() < VOICE_P:
            y = voice_augment(y, rng)
        if rng.random() < reverb_p:
            y, _ = A.reverb(y, rng)
        y = y / (np.max(np.abs(y)) + 1e-9) * db(-6.0 + float(rng.uniform(-20.0, 0.0)))
        if t + len(y) >= n:
            break
        out[t:t + len(y)] += y
        events.append({"start_s": t / SR, "end_s": (t + len(y)) / SR, "label": int(row["label"]), "filename": row["filename"]})
        t += len(y) + int(rng.uniform(4, 15) * SR)
    out = A.band_limit(np.clip(out, -1, 1))
    return out.astype(np.float32), events


class Mlp:
    """M0 MLP on standardised features, with weight snapshots at chosen epochs. Prints training progress."""

    def __init__(self, x: np.ndarray, y: np.ndarray, w: np.ndarray, epochs=EPOCHS, seed: int = 0, name: str = "MLP"):
        import tensorflow as tf
        from sklearn.preprocessing import StandardScaler

        from head_experiments import build_m0_model

        tf.keras.utils.set_random_seed(seed)
        self.scaler = StandardScaler().fit(x)
        xs = self.scaler.transform(x).astype(np.float32)
        self.model = build_m0_model(feature_dim=x.shape[1], num_classes=3)
        self.model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                           metrics=["accuracy"])
        self.snaps: Dict[int, list] = {}
        n_batches, last, snaps, model = int(np.ceil(len(xs) / 64)), max(epochs), self.snaps, self.model

        class Progress(tf.keras.callbacks.Callback):
            def on_epoch_begin(self, epoch, logs=None):
                self.t0 = time.time()

            def on_train_batch_end(self, batch, logs=None):
                if (batch + 1) % 150 == 0:
                    print(f"    {name} epoch {self.epoch_no}/{last}  batch {batch + 1}/{n_batches}  loss {logs['loss']:.4f}  "
                          f"accuracy {logs['accuracy']:.3f}", flush=True)

            def on_epoch_end(self, epoch, logs=None):
                print(f"  {name} epoch {epoch + 1}/{last} done: loss {logs['loss']:.4f}, training accuracy {logs['accuracy']:.3f} "
                      f"({time.time() - self.t0:.1f}s)", flush=True)
                if epoch + 1 in epochs:
                    snaps[epoch + 1] = [v.copy() for v in model.get_weights()]

        cb = Progress()
        cb.epoch_no = 0

        class EpochNo(tf.keras.callbacks.Callback):
            def on_epoch_begin(self, epoch, logs=None):
                cb.epoch_no = epoch + 1

        print(f"  training {name}: {len(xs)} windows, {n_batches} batches of 64 per epoch, {last} epochs", flush=True)
        self.model.fit(xs, y, sample_weight=w, batch_size=64, epochs=last, verbose=0, callbacks=[EpochNo(), cb])

    def proba(self, x: np.ndarray, epoch: int) -> np.ndarray:
        self.model.set_weights(self.snaps[epoch])
        return self.model.predict(self.scaler.transform(x).astype(np.float32), batch_size=1024, verbose=0)


def order_key(r: Dict) -> tuple:
    """Simpler first: less data, Ridge < MLP < ensemble, smaller smoothing, then larger alpha / fewer epochs."""
    return (DATA.index(r["data"]), HEADS.index(r["head"]), r["smooth"], -r["alpha"] if r["head"] == "ridge" else r["epochs"])


def choose(rows: List[Dict], tol: float = 1.0) -> Dict:
    best = max(r["val_selection_score"] for r in rows)
    return sorted([r for r in rows if r["val_selection_score"] >= best - tol], key=order_key)[0]


def scored(p: List[np.ndarray], streams: List[Dict], m: int) -> List[tuple]:
    return [(smooth(combined_frame(s["frame"], pi, None, None), m), s["events"], s["hours"]) for s, pi in zip(streams, p)]


# ----------------------------------------------------------------------------- main
def main() -> int:
    pipe = PIPELINE_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, default=REPO / "audio data set fyp" / "custom dataset" / "dataset_fyp")
    ap.add_argument("--noise-dir", type=Path, default=REPO / "kaggle_custom" / "package" / "noise_pool")
    ap.add_argument("--work-dir", type=Path, default=pipe / "output" / "cached_embeddings" / "two_stage_streams")
    ap.add_argument("--out-dir", type=Path, default=pipe / "output" / "stream_boost")
    ap.add_argument("--exp4-dir", type=Path, default=pipe / "output" / "stream_whisper")
    ap.add_argument("--yamnet-path", default=None)
    ap.add_argument("--score-test", action="store_true", help="score the frozen test streams once (only if adopted)")
    args = ap.parse_args()
    out, work = args.out_dir, args.work_dir
    (out / "models").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    import whisper
    from cascade.tier1_vad import Tier1VAD
    from custom.heads import class_balanced_weights
    from models.yamnet_classifier import load_yamnet_backbone
    from provenance import run_identity

    tier1, yamnet = Tier1VAD(), load_yamnet_backbone(args.yamnet_path)
    wmodel = whisper.load_model("tiny", device="cpu")
    df = load_custom_splits(args.custom_root)

    # ---------------- training windows: experiment 4's cached sets + the new 'hard' set
    win, counts = {}, {}
    train_pool = load_pool(args.noise_dir, "train")
    for kind in ("nb05", "extra", "hard"):
        for f in (1, 2, 3, 4):
            path = work / f"train_{kind}_fold{f}.npz"
            if path.exists():
                d = np.load(path); win[(kind, f)] = {k: d[k] for k in ("x", "w", "y")}
            else:
                assert kind == "hard", f"{path} missing: run custom/stream_whisper.py first"
                print(f"building HARD training audio, fold {f} (6 streams x 20 min) ...", flush=True)
                win[(kind, f)] = train_windows(df[df["fold"] == f], train_pool, f"hard|fold{f}", yamnet, tier1, wmodel,
                                               builder=build_hard_stream, bed_range=HARD_BED_DBFS, log=f"hard fold {f}")
                np.savez(path, **win[(kind, f)])
            y = win[(kind, f)]["y"]
            counts[f"{kind}|fold{f}"] = {c: int((y == i).sum()) for i, c in enumerate(("Distress", "Aggression", "Normal"))}
            print(f"training windows {kind} fold {f}: {counts[f'{kind}|fold{f}']} ({time.time() - t0:.0f}s)", flush=True)

    def sets(folds, data):
        kinds = ["nb05", "extra"] + (["hard"] if data.endswith("+hard") else [])
        return [win[(k, f)] for k in kinds for f in folds]

    def judges(folds, data, epochs=EPOCHS, tag=""):
        x, y = stacked(sets(folds, data))
        path = ridge_path(sets(folds, data))
        mlp = Mlp(x, y, class_balanced_weights(y), epochs=epochs, name=f"MLP [{data}{tag}]")
        return path, mlp

    def probs(path, mlp, head, alpha, epochs, feats):
        if head == "ridge":
            return path.model(alpha).predict_proba(feats)
        pm = mlp.proba(feats, epochs)
        return pm if head == "mlp" else 0.5 * (pm + path.model(ENS_ALPHA).predict_proba(feats))

    # ---------------- validation
    val = build_streams("val", df, args.noise_dir, yamnet, tier1, work)
    wval, _ = eval_whisper("val", df, args.noise_dir, val, wmodel, work)
    feats_val = [np.hstack([s["feats"], w]) for s, w in zip(val, wval)]
    rows, ops = [], {}
    for data in DATA:
        path, mlp = judges([1, 2, 3], data)
        heads = [("ridge", a, None) for a in ALPHAS] + [(h, None, e) for h in ("mlp", "ens") for e in EPOCHS]
        for head, alpha, epochs in heads:
            p = [probs(path, mlp, head, alpha, epochs, fv)[:, 0] for fv in feats_val]
            for m in SMOOTH:
                key = f"{data}|{head}" + (f"|a{alpha:g}" if head == "ridge" else f"|e{epochs}") + f"|m{m}"
                ops[key] = fit_operating_points(scored(p, val, m), BUDGETS)
                row = {"key": key, "data": data, "head": head, "alpha": alpha, "epochs": epochs, "smooth": m,
                       **{f"val_recall_at_{b:g}_fa_per_h": round(100 * ops[key][b]["val_recall"], 1) for b in BUDGETS},
                       **{f"val_fa_per_h_at_{b:g}": round(ops[key][b]["val_fa_per_hour"], 2) for b in BUDGETS}}
                if m == 1:
                    row.update(separation([(raw_frame(s["frame"], pi), s["content"]) for s, pi in zip(val, p)]))
                row["val_selection_score"] = round(float(np.mean([row[f"val_recall_at_{b:g}_fa_per_h"] for b in SELECTION_BUDGETS])), 2)
                rows.append(row)
                print(f"val {key}: score {row['val_selection_score']} | recall@0.5/1/2/5/10/30 FA/h "
                      f"{[row[f'val_recall_at_{b:g}_fa_per_h'] for b in BUDGETS]} ({time.time() - t0:.0f}s)", flush=True)
        del path, mlp
    check = {r["key"]: r for r in rows}["nb05+extra|ridge|a1000|m1"]["val_selection_score"]
    chosen = choose(rows)
    adopt = bool(chosen["val_selection_score"] > EXP4_SCORE + ADOPT_MARGIN)
    pd.DataFrame(rows).to_csv(out / "val_candidates.csv", index=False)
    validation = {"label": LABEL, "identity": run_identity(splits_file=args.custom_root / "dataset_splits.csv",
                  extra={"data": DATA, "heads": HEADS, "alphas": ALPHAS, "epochs": EPOCHS, "smooth": SMOOTH,
                         "hard_bed_dbfs": HARD_BED_DBFS, "voice_aug": {"p": VOICE_P, "semitones": SEMITONES, "rate": RATE},
                         "adopt_rule": f"> experiment 4 ({EXP4_SCORE}) + {ADOPT_MARGIN}"}),
                  "train_window_counts": counts, "reproduction_check_experiment4": {"expected": EXP4_SCORE, "got": check},
                  "validation_table": rows, "chosen_on_validation": chosen["key"], "chosen": chosen, "adopted": adopt,
                  "operating_points": {k: {f"{b:g}": op for b, op in o.items()} for k, o in ops.items()}}
    (out / "stream_boost_validation.json").write_text(json.dumps(validation, indent=2, default=float))
    top = sorted(rows, key=lambda r: -r["val_selection_score"])[:8]
    print("top validation candidates:\n" + "\n".join(f"  {r['key']}: {r['val_selection_score']}" for r in top), flush=True)
    print(f"check (experiment 4 reproduced): {check} vs {EXP4_SCORE}", flush=True)
    print(f"chosen on validation: {chosen['key']} (score {chosen['val_selection_score']}); experiment 4: {EXP4_SCORE} -> "
          f"adopted: {adopt} ({time.time() - t0:.0f}s)", flush=True)
    if not (args.score_test and adopt):
        print("frozen test not touched" + ("" if adopt else " (not adopted)"))
        return 0

    # ---------------- frozen test streams, scored once
    test = build_streams("test", df, args.noise_dir, yamnet, tier1, work)
    wtest, _ = eval_whisper("test", df, args.noise_dir, test, wmodel, work)
    feats_test = [np.hstack([s["feats"], w]) for s, w in zip(test, wtest)]
    c = chosen
    epochs = (c["epochs"],) if c["head"] != "ridge" else (EPOCHS[0],)
    path, mlp = judges([1, 2, 3, 4], c["data"], epochs=epochs, tag=", folds 1-4")
    p = [probs(path, mlp, c["head"], c["alpha"], c["epochs"], fv)[:, 0] for fv in feats_test]
    sc = scored(p, test, c["smooth"])
    curve, by_bed = [], []
    for b in BUDGETS:
        op = ops[c["key"]][b]
        curve.append({"candidate": c["key"], "budget_fa_per_h": b, **pooled_ci(op, sc)})
        for bed in sorted({s["bed"] for s in test}):
            by_bed.append({"budget_fa_per_h": b, "bed_dbfs": bed, **pooled_ci(op, [x for x, s in zip(sc, test) if s["bed"] == bed])})
    if c["head"] in ("ridge", "ens"):
        w_, b_ = path.model(c["alpha"] if c["head"] == "ridge" else ENS_ALPHA).folded_dense()
        np.savez(out / "models" / "boost_ridge_dense.npz", kernel=w_.astype(np.float32), bias=b_.astype(np.float32))
    if c["head"] in ("mlp", "ens"):
        mlp.model.set_weights(mlp.snaps[c["epochs"]])
        mlp.model.save(out / "models" / "boost_mlp.keras")
        np.savez(out / "models" / "boost_mlp_scaler.npz", mean=mlp.scaler.mean_, scale=mlp.scaler.scale_)
    exp4 = json.loads((args.exp4_dir / "stream_whisper_results.json").read_text())["test_curve"]
    report = {**validation, "test_scored_once_for": c["key"], "test_hours": round(sum(s["hours"] for s in test), 2),
              "test_separation": separation([(raw_frame(s["frame"], pi), s["content"]) for s, pi in zip(test, p)]),
              "test_curve": curve, "test_curve_by_bed": by_bed, "experiment4_test_curve": exp4}
    (out / "stream_boost_results.json").write_text(json.dumps(report, indent=2, default=float))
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
