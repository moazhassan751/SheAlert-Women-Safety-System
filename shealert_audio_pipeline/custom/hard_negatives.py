"""Phase 5.5: hard-negative training. Noise-only windows are added to training with label Normal.

Why: the stream simulation (notebook 03) showed that a 3-class head trained only on speech clips scores
background-noise windows HIGHER for Distress (median ~0.75) than real Distress speech (median ~0.6), because a
stream window is peak-normalised before YAMNet and the head never saw a noise-only window. No threshold can
separate them, so the validation fit ends at threshold ~1.0 with 0 % recall.

What this does (the 3-label set is UNCHANGED: negatives are labelled Normal):
  1. Draw noise-only 3 s windows from the TRAIN noise pool only (val/test noise stay unseen), scale each to a
     random level, band-limit it like the stream does, peak-normalise it (shared contract), embed with YAMNet.
  2. For each amount of negatives, fit the selected custom-only Ridge (same alpha, class balancing, level 1.0).
  3. Choose the amount on VALIDATION only: clip macro-F1 must not drop, and the validation-stream operating point
     (max Distress event recall at <= the FA/hour budget) must improve.
  4. Score the frozen test streams once per amount (all amounts are reported; none is picked from test). Report the
     whole recall-vs-false-alarm curve (budgets 0.5 ... 30 FA/hour), and save per-window scores for offline diagnosis.
Tier 2 is left OFF here (notebook 03 showed it passes < 3 % of windows and does not help).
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
from custom.noise_pool import load_pool  # noqa: E402
from custom.preprocessing import TARGET_SR, make_window  # noqa: E402
from custom.stream_sim import SR, alerts_from, build_stream, evaluate_alerts, fit_operating_point, gated, poisson_ci  # noqa: E402

WIN = 3 * TARGET_SR
LEVEL_DBFS = (-55.0, -22.0)  # noise-only window RMS range (stream beds are -45 and -30)
AMOUNTS = (0, 250, 750, 1500, 3000)
BUDGETS = (0.5, 1.0, 2.0, 5.0, 10.0, 30.0)  # allowed false alarms per hour, declared in advance; ALL are reported
HEAD = {"level": 1.0, "regime": "custom_only", "cw": "balanced", "hp": 1000.0, "pad": "zero"}  # selected in notebook 02
TEMPERATURE = 1.0  # declared: no calibration; the threshold is fitted on validation streams in these same units


def negative_windows(pool: List[np.ndarray], n: int, seed: int) -> np.ndarray:
    """n raw noise-only windows (n, 48000): random file/offset, random RMS, phone band-limit, hard clip."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, WIN), np.float32)
    for i in range(n):
        f = pool[int(rng.integers(len(pool)))]
        if len(f) < WIN:
            f = np.tile(f, int(np.ceil(WIN / max(len(f), 1))))
        s = int(rng.integers(0, len(f) - WIN + 1))
        seg = f[s:s + WIN].astype(np.float64)
        seg = seg / (np.sqrt(np.mean(seg ** 2)) + 1e-12) * 10 ** (rng.uniform(*LEVEL_DBFS) / 20)
        out[i] = A.band_limit(np.clip(seg, -1, 1)).astype(np.float32)
    return out


def embed_windows(yamnet, raw: np.ndarray) -> np.ndarray:
    import tensorflow as tf

    feats = np.empty((len(raw), 2048), np.float32)
    for i, r in enumerate(raw):
        _, e, _ = yamnet(tf.constant(make_window(r, pad="zero"), tf.float32))
        e = e.numpy()
        feats[i] = np.concatenate([e.mean(0), e.max(0)])
    return feats


def stream_features(stream: np.ndarray, yamnet, tier1, hop_s: float) -> tuple[pd.DataFrame, np.ndarray]:
    """YAMNet features for every window Tier 1 lets through (others are never scored)."""
    win, hop = int(3.0 * SR), int(hop_s * SR)
    rows, feats = [], []
    import tensorflow as tf

    for start in range(0, len(stream) - win + 1, hop):
        raw = stream[start:start + win]
        t1 = bool(tier1(raw))
        rows.append({"t_s": start / SR, "end_s": (start + win) / SR, "tier1": t1})
        if t1:
            _, e, _ = yamnet(tf.constant(make_window(raw, pad="zero"), tf.float32))
            e = e.numpy()
            feats.append(np.concatenate([e.mean(0), e.max(0)]))
        else:
            feats.append(None)
    df = pd.DataFrame(rows)
    df["feat_idx"] = -1
    keep = [i for i, f in enumerate(feats) if f is not None]
    df.loc[keep, "feat_idx"] = np.arange(len(keep))
    return df, (np.stack([feats[i] for i in keep]) if keep else np.zeros((0, 2048), np.float32))


def window_content(frame: pd.DataFrame, events: List[Dict]) -> List[str]:
    """Label each window by the event covering >= half of it ('noise_only' when none does)."""
    names = {0: "Distress", 1: "Aggression", 2: "Normal"}
    out = []
    for t, e_ in zip(frame["t_s"], frame["end_s"]):
        lab, best = "noise_only", 0.0
        for ev in events:
            ov = max(0.0, min(e_, ev["end_s"]) - max(t, ev["start_s"])) / 3.0
            if ov >= 0.5 and ov > best:
                lab, best = names[ev["label"]], ov
        out.append(lab)
    return out


def score_frame(frame: pd.DataFrame, feats: np.ndarray, predict) -> pd.DataFrame:
    s = frame.copy()
    s["tier2_rule"] = True
    p = np.zeros(len(s))
    m = (s["feat_idx"] >= 0).to_numpy()
    if m.any():
        p[m] = predict(feats)[:, 0]
    s["p_raw"] = p
    return s


def train_head(data, train_folds, negatives: np.ndarray):
    """Selected custom-only Ridge + hard negatives (label Normal; real-sample weights unchanged)."""
    from custom.heads import FastRidgePath

    x, y, w = data.train_set(train_folds, HEAD["level"], HEAD["regime"], HEAD["cw"], 1.0)
    if len(negatives):
        w_normal = float(np.mean(w[y == 2]))
        x = np.concatenate([x, negatives]); y = np.concatenate([y, np.full(len(negatives), 2)])
        w = np.concatenate([w, np.full(len(negatives), w_normal)]); w = w / w.mean()
    return FastRidgePath(x, y, w).model(HEAD["hp"])


def clip_f1(data, model, folds) -> Dict[str, float]:
    from custom.experiments import macro_f1

    return {k: round(100 * macro_f1(m["label"].to_numpy(), model.predict_proba(x).argmax(1)), 2)
            for k, (x, m) in data.eval_sets(folds).items()}


def separation(pairs: List[tuple]) -> Dict[str, float]:
    """Window-level: how well does p(Distress) separate real Distress windows from noise-only windows (AUC)?"""
    from sklearn.metrics import roc_auc_score

    p, lab = [], []
    for sc, content in pairs:
        m = sc["tier1"].to_numpy()
        p += list(sc.loc[m, "p_raw"]); lab += [content[i] for i in np.flatnonzero(m)]
    p, lab = np.array(p), np.array(lab)
    d, n = p[lab == "Distress"], p[lab == "noise_only"]
    if len(d) < 3 or len(n) < 3:
        return {"n_distress_windows": int(len(d)), "n_noise_windows": int(len(n))}
    auc = roc_auc_score(np.r_[np.ones(len(d)), np.zeros(len(n))], np.r_[d, n])
    return {"n_distress_windows": int(len(d)), "n_noise_windows": int(len(n)), "median_p_distress_windows": round(float(np.median(d)), 3),
            "median_p_noise_only_windows": round(float(np.median(n)), 3), "p90_noise_only": round(float(np.quantile(n, .9)), 3),
            "auc_distress_vs_noise": round(float(auc), 3)}


def pooled(op: Dict, scored: List[tuple]) -> Dict:
    """Pool all streams at one operating point: Distress event recall, false alarms, FA/hour with a Poisson CI."""
    hits = events = fa = 0
    hours = 0.0
    for sc, evs, h in scored:
        r = evaluate_alerts(alerts_from(sc, op["threshold"], op["k"], op["n"]), evs, h)
        hours += h; fa += r["false_alarms"]
        if r["distress_events"]:
            hits += int(round(r["distress_event_recall_pct"] / 100 * r["distress_events"])); events += r["distress_events"]
    lo, hi = poisson_ci(fa)
    return {"threshold": round(op["threshold"], 4), "k_of_n": f"{op['k']}/{op['n']}", "val_recall_pct": round(100 * op["val_recall"], 1),
            "distress_events": events, "distress_hits": hits, "event_recall_pct": round(100 * hits / events, 1) if events else None,
            "false_alarms": fa, "hours": round(hours, 2), "fa_per_hour": round(fa / hours, 2), "fa_per_hour_ci95": [round(lo / hours, 2), round(hi / hours, 2)]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, required=True)
    ap.add_argument("--noise-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--yamnet-path", default=None)
    ap.add_argument("--amounts", nargs="+", type=int, default=list(AMOUNTS))
    ap.add_argument("--val-minutes-mixed", type=float, default=40.0)
    ap.add_argument("--val-minutes-normal", type=float, default=80.0)
    ap.add_argument("--test-minutes-mixed", type=float, default=20.0, help="longer than notebook 03 for tighter CIs; amount 0 is re-scored in the same run")
    ap.add_argument("--test-minutes-normal", type=float, default=60.0)
    ap.add_argument("--hops", nargs="+", type=float, default=[0.5, 1.0])
    ap.add_argument("--bed-levels", nargs="+", type=float, default=[-45.0, -30.0])
    ap.add_argument("--fa-budget", type=float, default=1.0)
    ap.add_argument("--max-val-clip-drop", type=float, default=1.5, help="max allowed drop of val clean macro-F1 vs amount 0 (points)")
    args = ap.parse_args()
    out = args.out_dir; out.mkdir(parents=True, exist_ok=True)

    from custom.experiments import Data
    from models.yamnet_classifier import load_yamnet_backbone
    from provenance import run_identity

    try:
        from cascade.tier1_vad import Tier1VAD
        tier1, tier1_name = Tier1VAD(), "webrtcvad Tier1VAD"
    except Exception as exc:  # reported, never silent
        tier1 = lambda w: float(np.sqrt(np.mean(w ** 2))) >= 0.005  # noqa: E731
        tier1_name = f"energy floor only (webrtcvad unavailable: {exc})"

    yamnet = load_yamnet_backbone(args.yamnet_path)
    data = Data(args.cache_dir, HEAD["pad"], None)
    df = load_custom_splits(args.custom_root)
    t0 = time.time()

    # 1. hard negatives from the TRAIN noise pool only (resumable)
    n_max = max(args.amounts)
    neg_file = out / "hard_negatives_train.npz"
    if neg_file.exists() and len(np.load(neg_file)["features"]) >= n_max:
        negatives = np.load(neg_file)["features"]
    else:
        raw = negative_windows(load_pool(args.noise_dir, "train"), n_max, A.stable_seed("hardneg-train", "stream"))
        negatives = embed_windows(yamnet, raw)
        np.savez(neg_file, features=negatives, note=np.array("noise-only windows from the TRAIN noise pool, label Normal"))
    print(f"hard negatives ready: {len(negatives)} windows ({time.time() - t0:.0f}s)", flush=True)

    # 2. streams + features (computed once, every head reuses them)
    def make_streams(split, clips, pool, mm, mn):
        res = []
        for bed in args.bed_levels:
            rng = np.random.default_rng(A.stable_seed(f"{split}|{bed}", "stream"))
            for kind, minutes, classes in (("mixed", mm, (0, 1, 2)), ("normal_only", mn, (2,))):
                audio, events = build_stream(clips, pool, minutes, rng, bed, classes=classes)
                frame, feats = stream_features(audio, yamnet, tier1, min(args.hops))
                res.append({"kind": kind, "bed": bed, "events": events, "hours": len(audio) / SR / 3600, "frame": frame,
                            "feats": feats, "content": window_content(frame, events)})
        return res

    val_streams = make_streams("val", df[df["fold"] == 4], load_pool(args.noise_dir, "val"), args.val_minutes_mixed, args.val_minutes_normal)
    print(f"validation streams ready ({time.time() - t0:.0f}s)", flush=True)

    def operating_points(model, streams, hops, budget=None):
        fits = {}
        for hop in hops:
            scored = []
            for s in streams:
                sc = score_frame(s["frame"], s["feats"], model.predict_proba)
                scored.append((gated(sc, min(args.hops), hop, False), s["events"], s["hours"]))
            fits[hop] = fit_operating_point(scored, args.fa_budget if budget is None else budget)
        return fits

    def dump_scores(path, streams, model):
        """Per-window probabilities + window content, so any alert rule / budget can be re-scored offline."""
        frames = []
        for i, s in enumerate(streams):
            f = s["frame"]; m = (f["feat_idx"] >= 0).to_numpy(); p = np.zeros((len(f), 3))
            if m.any():
                p[m] = model.predict_proba(s["feats"])
            frames.append(pd.DataFrame({"stream": i, "kind": s["kind"], "bed_dbfs": s["bed"], "t_s": f["t_s"], "end_s": f["end_s"], "tier1": f["tier1"],
                                        "content": s["content"], "p_distress": p[:, 0], "p_aggression": p[:, 1], "p_normal": p[:, 2]}))
        pd.concat(frames).round(4).to_csv(path, index=False, compression="gzip")

    def dump_events(path, streams):
        path.write_text(json.dumps([{"stream": i, "kind": s["kind"], "bed_dbfs": s["bed"], "hours": s["hours"], "events": s["events"]}
                                    for i, s in enumerate(streams)], indent=0, default=float))

    base_hop = min(args.hops)
    dump_events(out / "events_val.json", val_streams)

    # 3. validation: one head per amount; operating point at the main budget and the whole recall-vs-FA curve
    val_rows, models_val, curve_val = [], {}, {}
    for amount in args.amounts:
        model = train_head(data, [1, 2, 3], negatives[:amount])
        models_val[amount] = model
        dump_scores(out / f"window_scores_val_n{amount}.csv.gz", val_streams, model)
        fits = operating_points(model, val_streams, args.hops)
        sep = separation([(score_frame(s["frame"], s["feats"], model.predict_proba), s["content"]) for s in val_streams])
        row = {"amount": amount, **{f"val_clip_f1_{k}": v for k, v in clip_f1(data, model, [4]).items()}, **sep}
        for hop, f in fits.items():
            row.update({f"hop{hop}_val_recall_pct": round(100 * f["val_recall"], 1), f"hop{hop}_val_fa_per_hour": round(f["val_fa_per_hour"], 2),
                        f"hop{hop}_threshold": round(f["threshold"], 4), f"hop{hop}_k_of_n": f"{f['k']}/{f['n']}"})
        curve_val[amount] = {}
        for b in BUDGETS:  # recall vs allowed false alarms per hour (hop = finest)
            f = operating_points(model, val_streams, [base_hop], budget=b)[base_hop]
            curve_val[amount][b] = f
            row[f"val_recall_at_{b}_fa_per_h"] = round(100 * f["val_recall"], 1)
        val_rows.append(row)
        print(f"val amount={amount}: {row}", flush=True)
    val = pd.DataFrame(val_rows)
    val.to_csv(out / "val_hard_negative_amounts.csv", index=False)

    # 4. 'chosen' on VALIDATION: clip F1 must hold; then best stream recall, smallest amount within 2 points
    base = val.loc[val["amount"] == 0].iloc[0]
    ok = val[val["val_clip_f1_clean"] >= base["val_clip_f1_clean"] - args.max_val_clip_drop]
    key = f"hop{base_hop}_val_recall_pct"
    best = ok[key].max()
    chosen = int(ok[ok[key] >= best - 2.0].sort_values("amount").iloc[0]["amount"])
    print(f"chosen on validation: {chosen} hard negatives (val stream recall {best}%, reference {base[key]}%)", flush=True)

    # 5. frozen test streams. EVERY amount is scored and ALL are reported (nothing is picked from test).
    test_streams = make_streams("test", df[df["fold"] == 0], load_pool(args.noise_dir, "test"), args.test_minutes_mixed, args.test_minutes_normal)
    dump_events(out / "events_test.json", test_streams)
    report = {"identity": run_identity(splits_file=args.custom_root / "dataset_splits.csv", cache_dir=args.cache_dir, cache_hash=data.chash,
                                       seeds=[], extra={"hard_negative_amounts": args.amounts, "head": HEAD, "temperature": TEMPERATURE,
                                                        "tier1": tier1_name, "level_dbfs_range": LEVEL_DBFS, "fa_budgets": BUDGETS,
                                                        "val_minutes": [args.val_minutes_mixed, args.val_minutes_normal],
                                                        "test_minutes": [args.test_minutes_mixed, args.test_minutes_normal]}),
              "label": "SIMULATED streams; hard-negative experiment; not a live-device test; Tier 2 off",
              "chosen_on_validation": chosen, "validation_table": val_rows, "test": [], "test_curve": [], "test_separation": {}}
    for amount in args.amounts:
        model = train_head(data, [1, 2, 3, 4], negatives[:amount])
        dump_scores(out / f"window_scores_test_n{amount}.csv.gz", test_streams, model)
        # operating points come from VALIDATION streams scored by the folds-1-3 head (as in stream_sim)
        fits = operating_points(models_val[amount], val_streams, args.hops)
        for hop in args.hops:
            op = fits[hop]
            for s in test_streams:
                sc = gated(score_frame(s["frame"], s["feats"], model.predict_proba), base_hop, hop, False)
                r = evaluate_alerts(alerts_from(sc, op["threshold"], op["k"], op["n"]), s["events"], s["hours"])
                report["test"].append({"hard_negatives": amount, "hop": hop, "stream": s["kind"], "bed_dbfs": s["bed"], **op, **r,
                                       "tier1_pass_pct": round(100 * sc["tier1"].mean(), 1)})
        scored = [(gated(score_frame(s["frame"], s["feats"], model.predict_proba), base_hop, base_hop, False), s["events"], s["hours"]) for s in test_streams]
        for b in BUDGETS:
            report["test_curve"].append({"hard_negatives": amount, "budget_fa_per_h": b, **pooled(curve_val[amount][b], scored)})
        report["test_separation"][str(amount)] = separation([(score_frame(s["frame"], s["feats"], model.predict_proba), s["content"]) for s in test_streams])
        if amount == chosen:
            w, b_ = model.folded_dense()
            np.savez(out / "hardneg_ridge_dense.npz", kernel=w.astype(np.float32), bias=b_.astype(np.float32),
                     note=np.array(f"custom-only Ridge + {amount} hard negatives; logits = x @ kernel + bias; probs = softmax(logits / T), T=1.0"))
        print(f"test amount={amount} done ({time.time() - t0:.0f}s)", flush=True)
    (out / "hard_negative_results.json").write_text(json.dumps(report, indent=2, default=float))
    pd.DataFrame(report["test"]).to_csv(out / "test_hard_negative_streams.csv", index=False)
    curve = pd.DataFrame(report["test_curve"]); curve.to_csv(out / "test_recall_vs_false_alarms.csv", index=False)
    pd.set_option("display.width", 250)
    print(curve.to_string(index=False))
    print(json.dumps(report["test_separation"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
