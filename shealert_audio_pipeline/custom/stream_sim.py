"""Phase 5.1: simulated continuous streams -> false alarms per hour and event recall.

Streams are synthesised (no live recording exists yet), so results are labelled "simulated":
  * a background bed of noise files (VAL pool for fitting, TEST pool for evaluation) at a chosen
    level, plus a phone-mic band-limit (300-3400 Hz) and optional reverb on the speech;
  * clips inserted with 4-15 s gaps and a random distance gain (0 to -20 dB);
  * "mixed" streams hold Distress / Aggression / Normal events; "normal-only" streams hold Normal
    speech and background only (they define false alarms per hour).
Pipeline per window (same logic as the phone): Tier 1 (WebRTC VAD + RMS floor, cascade/tier1_vad.py)
-> optional Tier 2 (cascade/tier2_rules.py == Kotlin after the fix) -> shared preprocessing
(per-window peak norm) -> YAMNet -> head -> temperature -> Distress probability -> threshold ->
k-of-n smoothing -> alert events (10 s refractory).
FITTING: threshold and k/n are chosen on VALIDATION streams (fold-4 speakers, val noise) using a
head trained on folds 1-3 only; budget = at most ``--fa-budget`` false alarms per hour.
EVALUATION: the final head (folds 1-4) on TEST streams (fold-0 speakers, test noise), once.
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

from custom import augment_v2 as A  # noqa: E402
from custom.custom_data import load_custom_splits  # noqa: E402
from custom.noise_pool import load_pool  # noqa: E402
from custom.preprocessing import TARGET_SR, load_audio, make_window  # noqa: E402
from experiment_protocol import apply_temperature  # noqa: E402

SR = TARGET_SR


def db(x: float) -> float:
    return 10 ** (x / 20)


def build_stream(clips: pd.DataFrame, noise: List[np.ndarray], minutes: float, rng: np.random.Generator,
                 bed_dbfs: float, classes=(0, 1, 2), reverb_p: float = 0.3) -> tuple[np.ndarray, List[Dict]]:
    """Return (audio, events). Events: {start_s, end_s, label, filename}."""
    n = int(minutes * 60 * SR)
    bed = np.concatenate([noise[int(rng.integers(len(noise)))] for _ in range(int(minutes * 60 / 3) + 4)])[:n]
    bed = bed / (np.sqrt(np.mean(bed ** 2)) + 1e-12) * db(bed_dbfs)
    out = bed.astype(np.float32).copy()
    pool = clips[clips["label"].isin(classes)]
    t, events = int(rng.uniform(2, 6) * SR), []
    while True:
        row = pool.iloc[int(rng.integers(len(pool)))]
        y = load_audio(row["path"])
        if rng.random() < reverb_p:
            y, _ = A.reverb(y, rng)
        y = y / (np.max(np.abs(y)) + 1e-9) * db(-6.0 + float(rng.uniform(-20.0, 0.0)))  # speech peak -6..-26 dBFS
        if t + len(y) >= n:
            break
        out[t:t + len(y)] += y
        events.append({"start_s": t / SR, "end_s": (t + len(y)) / SR, "label": int(row["label"]), "filename": row["filename"]})
        t += len(y) + int(rng.uniform(4, 15) * SR)
    out = A.band_limit(np.clip(out, -1, 1))  # phone-mic band limit on everything
    return out.astype(np.float32), events


def window_scores(stream: np.ndarray, yamnet, head, temperature: float, hop_s: float, win_s: float,
                  tier1=None, tier2=None, distress_index: int = 0) -> pd.DataFrame:
    """Score EVERY window once (YAMNet always runs here); gates are stored as flags.

    ``gated(scores, hop, use_tier2)`` derives each setting without re-running YAMNet: a coarser
    hop is a subsample of this one, and Tier 1/2 only mask windows (classifier not invoked).
    """
    import tensorflow as tf

    win, hop = int(win_s * SR), int(hop_s * SR)
    rows = []
    for start in range(0, len(stream) - win + 1, hop):
        raw = stream[start:start + win]
        t1 = bool(tier1(raw)) if tier1 is not None else True
        t2 = bool(tier2(raw)) if tier2 is not None else True
        w = make_window(raw, pad="zero")  # full window from the stream: no padding happens
        _, e, _ = yamnet(tf.constant(w, tf.float32)); e = e.numpy()
        f = np.concatenate([e.mean(0), e.max(0)])[None, :]
        p = float(apply_temperature(head(f), temperature)[0, distress_index])
        rows.append({"t_s": start / SR, "end_s": (start + win) / SR, "tier1": t1, "tier2_rule": t2, "p_raw": p})
    scores = pd.DataFrame(rows)
    return gated(scores, hop_s, hop_s, use_tier2=tier2 is not None)


def gated(scores: pd.DataFrame, base_hop_s: float, hop_s: float, use_tier2: bool) -> pd.DataFrame:
    step = int(round(hop_s / base_hop_s))
    s = scores.iloc[::max(step, 1)].reset_index(drop=True).copy()
    s["tier2"] = s["tier1"] & (s["tier2_rule"] if use_tier2 else True)
    s["p_distress"] = np.where(s["tier2"], s["p_raw"], np.nan)
    return s


def alerts_from(scores: pd.DataFrame, threshold: float, k: int, n: int, refractory_s: float = 10.0) -> List[float]:
    hit = (scores["p_distress"].fillna(-1.0).to_numpy() >= threshold).astype(np.int32)
    counts = np.convolve(hit, np.ones(n, dtype=np.int32))[: len(hit)]  # hits in the last n windows
    ends = scores["end_s"].to_numpy()
    times, last = [], -1e9
    for i in np.flatnonzero(counts >= k):  # only candidate windows, refractory applied in order
        if ends[i] - last >= refractory_s:
            times.append(float(ends[i])); last = times[-1]
    return times


def evaluate_alerts(alerts: List[float], events: List[Dict], hours: float, tol_s: float = 1.5) -> Dict:
    """A Distress event is hit when an alert falls in [start, end + 3 s + tol]; an alert outside every such
    span is a false alarm. Vectorised with searchsorted (2026-12-06): same results as the original
    per-alert loops (tests/test_custom_pipeline.py compares them), fast enough for the dense threshold grid."""
    a = np.sort(np.asarray(alerts, dtype=float))
    spans = sorted((float(e["start_s"]), float(e["end_s"]) + 3.0 + tol_s) for e in events if e["label"] == 0)
    if spans:
        s = np.array([x[0] for x in spans]); e = np.array([x[1] for x in spans])
        hit = (np.searchsorted(a, e, side="right") - np.searchsorted(a, s, side="left")) > 0  # any alert inside the span
        last = np.searchsorted(s, a, side="right") - 1  # latest span starting at or before each alert
        reach = np.maximum.accumulate(e)                # furthest span end among spans started so far
        covered = (last >= 0) & (a <= reach[np.clip(last, 0, None)])
    else:
        hit, covered = np.zeros(0, bool), np.zeros(len(a), bool)
    fa = int(np.sum(~covered))
    lo, hi = poisson_ci(fa)
    return {"distress_events": len(spans), "distress_event_recall_pct": round(100 * float(np.mean(hit)), 1) if len(hit) else None,
            "false_alarms": fa, "hours": round(hours, 3), "false_alarms_per_hour": round(fa / hours, 2),
            "fa_per_hour_ci95": [round(lo / hours, 2), round(hi / hours, 2)]}


def poisson_ci(k: int) -> tuple[float, float]:
    from scipy.stats import chi2
    lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
    return float(lo), float(chi2.ppf(0.975, 2 * (k + 1)) / 2)


def fit_operating_point(scored: List[tuple], budget: float, dense_top: bool = True) -> Dict:
    """Choose (threshold, k, n) on validation streams: max Distress event recall with FA/h <= budget.

    Candidate thresholds: 60 quantiles 0.50-0.999 of the validation window scores, plus (``dense_top``,
    default) 120 log-spaced quantiles 0.99-0.99999. One false alarm per hour allows about 1 false window
    in 10,000, which lies above the old grid's top (0.999): on the notebook-04 v2 validation streams the
    old grid understated recall by up to 4.5 points (CHANGELOG 2026-12-06). ``dense_top=False`` reproduces
    the published notebook 03-05 operating points exactly.
    """
    best = None
    all_p = np.concatenate([s["p_distress"].dropna().to_numpy() for s, _, _ in scored])
    qs = np.linspace(0.5, 0.999, 60)
    if dense_top:
        qs = np.concatenate([qs, 1.0 - np.logspace(-2, -5, 120)])
    cands = np.unique(np.quantile(all_p, qs)) if len(all_p) else np.array([0.5])
    for n in (1, 2, 3, 4):
        for k in range(1, n + 1):
            for th in cands:
                fa = recall_hits = n_dist = 0; hours = 0.0
                for scores, events, h in scored:
                    r = evaluate_alerts(alerts_from(scores, th, k, n), events, h)
                    fa += r["false_alarms"]; hours += h
                    if r["distress_events"]:
                        recall_hits += r["distress_event_recall_pct"] / 100 * r["distress_events"]; n_dist += r["distress_events"]
                fah = fa / hours
                rec = recall_hits / max(n_dist, 1)
                if fah <= budget and (best is None or rec > best["val_recall"] or (rec == best["val_recall"] and fah < best["val_fa_per_hour"])):
                    best = {"threshold": float(th), "k": k, "n": n, "val_recall": rec, "val_fa_per_hour": fah}
    return best or {"threshold": 1.01, "k": 1, "n": 1, "val_recall": 0.0, "val_fa_per_hour": 0.0, "note": "budget unreachable"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, required=True)
    ap.add_argument("--noise-dir", type=Path, required=True)
    ap.add_argument("--experiments-dir", type=Path, required=True, help="output of custom/experiments.py")
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--public-cache-dir", type=Path, required=True)
    ap.add_argument("--public-splits", type=Path, required=True)
    ap.add_argument("--public-audit", type=Path, required=True)
    ap.add_argument("--candidate", default=None, help="selection.json key; default: best validation score")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--yamnet-path", default=None)
    ap.add_argument("--minutes-mixed", type=float, default=10.0)
    ap.add_argument("--minutes-normal", type=float, default=30.0)
    ap.add_argument("--hops", nargs="+", type=float, default=[0.5, 1.0])
    ap.add_argument("--fa-budget", type=float, default=1.0)
    ap.add_argument("--bed-levels", nargs="+", type=float, default=[-45.0, -30.0])
    args = ap.parse_args()
    out = args.out_dir; out.mkdir(parents=True, exist_ok=True)

    from custom.experiments import Data, FastRidgePath, fit_logreg, fit_mlp  # same recipe as Phase 4
    from cascade.tier2_rules import Tier2RuleFilter
    from models.yamnet_classifier import load_yamnet_backbone
    try:
        from cascade.tier1_vad import Tier1VAD
        tier1 = Tier1VAD()
        tier1_name = "webrtcvad Tier1VAD"
    except Exception as exc:  # webrtcvad unavailable -> energy floor only, reported
        rms_floor = 0.005
        tier1 = lambda w: float(np.sqrt(np.mean(w ** 2))) >= rms_floor  # noqa: E731
        tier1_name = f"energy floor only (webrtcvad unavailable: {exc})"

    sel = json.loads((args.experiments_dir / "selection.json").read_text())
    res = json.loads((args.experiments_dir / "test_results.json").read_text())["results"]
    cand = args.candidate or max((k for k in sel if k != "public_only"), key=lambda k: sel[k]["val_score"])
    row = sel[cand]; temperature = res[cand]["temperature"]
    df = load_custom_splits(args.custom_root)

    from head_experiments import load_verified_data
    pub_folds, _ = load_verified_data(args.public_cache_dir, args.public_splits, args.public_audit)
    public = {"x": np.concatenate([pub_folds[f]["features"] for f in range(5)]), "y": np.concatenate([pub_folds[f]["labels"] for f in range(5)]).astype(int)}
    data = Data(args.cache_dir, row["pad"], public)

    def make_head(train_folds):
        if row["regime"] == "public_only":
            m = FastRidgePath(public["x"], public["y"]).model(1.0); return m.predict_proba
        x, y, w = data.train_set(train_folds, row["level"], row["regime"], row["cw"], row["pub_weight"])
        if row["head"] == "ridge":
            return FastRidgePath(x, y, w).model(row["hp"]).predict_proba
        if row["head"] == "logreg":
            return fit_logreg(x, y, row["hp"], sample_weight=w).predict_proba
        ms = [fit_mlp(x, y, s, sample_weight=w, fixed_epochs=20) for s in (11, 29, 43)]
        return lambda f: np.mean([m.predict_proba(f) for m in ms], axis=0)

    yamnet = load_yamnet_backbone(args.yamnet_path)
    pools = {p: load_pool(args.noise_dir, p) for p in ("val", "test")}
    tier2 = Tier2RuleFilter()
    from provenance import run_identity

    report = {"identity": run_identity(splits_file=args.custom_root / "dataset_splits.csv", cache_dir=args.cache_dir, cache_hash=data.chash,
                                       extra={"experiments_dir": str(args.experiments_dir), "minutes_mixed": args.minutes_mixed,
                                              "minutes_normal": args.minutes_normal, "hops": args.hops, "bed_levels": args.bed_levels}),
              "candidate": cand, "config": row["key"], "temperature": temperature, "tier1": tier1_name, "fa_budget_per_hour": args.fa_budget,
              "label": "SIMULATED streams (synthetic mixes of recorded clips + noise); not a live-device test", "results": []}
    t0 = time.time()
    for split, clips, pool, head in (("val", df[df["fold"] == 4], pools["val"], make_head([1, 2, 3])),
                                     ("test", df[df["fold"] == 0], pools["test"], make_head([1, 2, 3, 4]))):
        streams = []
        for bed in args.bed_levels:
            rng = np.random.default_rng(A.stable_seed(f"{split}|{bed}", "stream"))
            streams.append(("mixed", bed, *build_stream(clips, pool, args.minutes_mixed, rng, bed)))
            streams.append(("normal_only", bed, *build_stream(clips, pool, args.minutes_normal, rng, bed, classes=(2,))))
        base_hop = min(args.hops)
        raw_scores = [(window_scores(a, yamnet, head, temperature, base_hop, 3.0, tier1, tier2), ev, len(a) / SR / 3600)
                      for _, _, a, ev in streams]  # YAMNet runs once per window at the finest hop
        for hop in args.hops:
            for use_t2 in (False, True):
                scored = [(gated(sc, base_hop, hop, use_t2), ev, h) for sc, ev, h in raw_scores]
                key = f"hop{hop}|tier2={use_t2}"
                if split == "val":
                    report.setdefault("fitted", {})[key] = fit_operating_point(scored, args.fa_budget)
                    continue
                op = report["fitted"][key]
                for (kind, bed, a, ev), (sc, _, h) in zip(streams, scored):
                    r = evaluate_alerts(alerts_from(sc, op["threshold"], op["k"], op["n"]), ev, h)
                    gate = {"tier1_pass_pct": round(100 * sc["tier1"].mean(), 1), "tier2_pass_pct": round(100 * sc["tier2"].mean(), 1),
                            "classifier_calls_per_min": round(sc["tier2"].sum() / (h * 60), 1)}
                    report["results"].append({"setting": key, "stream": kind, "bed_dbfs": bed, **op, **r, **gate})
                print(f"[{split}] {key} done ({time.time() - t0:.0f}s)", flush=True)
    (out / "stream_results.json").write_text(json.dumps(report, indent=2, default=float))
    pd.DataFrame(report["results"]).to_csv(out / "stream_results.csv", index=False)
    print(pd.DataFrame(report["results"])[["setting", "stream", "bed_dbfs", "distress_event_recall_pct", "false_alarms_per_hour", "fa_per_hour_ci95", "tier2_pass_pct"]].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
