"""Gated cascade for the phone: a cheap YAMNet "doorman" wakes the experiment-5 judge (YAMNet + Whisper-tiny) only when
a voice window looks suspicious. Goal: experiment 5's accuracy with Whisper running on a small share of windows.

Protocol = experiment 5 (custom/stream_boost.py):
  * validation: judge (Ridge a1000 + MLP e10 average, nb05+extra+hard windows) and doorman trained on dev folds 1-3,
    measured on the fold-4 validation streams; operating points (threshold, k-of-n) fitted per false-alarm budget there.
  * doorman: StandardScaler + Ridge (alpha 1000) on the YAMNet half of the same training windows; score = 1 - p(Normal).
    Its threshold lets a declared share of the Tier-1 (voice) windows through; windows it stops are never judged (NaN).
  * pre-declared rule: the SMALLEST share whose validation selection score (mean recall at 1, 2, 5, 10 FA/h) is within
    1.0 point of the ungated judge. Shares tried: 5, 10, 15, 20, 30, 50 % and 100 % (= ungated experiment 5).
  * test: the frozen fold-0 test streams are scored with experiment 5's SAVED judge (folds 1-4) at experiment 5's own
    operating points; the result must equal the published test numbers. Nothing is chosen on the test streams.
Sanity checks (printed, and stored): ungated validation score vs experiment 5's chosen score (the retrained MLP varies
by a few points; the deterministic Ridge reproduces exactly, 2026-12-12); saved-judge test == published.
Also saves per-window probabilities of the val/test streams (ungated and gated) for the audio+motion fusion study.

Needs the experiment caches (shealert-experiment-caches.zip extracted): output/cached_embeddings/two_stage_streams/.
Run (venv with keras>=3.16):  python custom/gated_cascade.py              (validation only, test untouched)
                              python custom/gated_cascade.py --score-test (then the frozen test, once)
Writes output/gated_cascade/{validation.json, gate_curve_val.csv, test_results.json, stream_probs_{val,test}.npz}.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from custom.hard_negatives import BUDGETS  # noqa: E402
from custom.stream_boost import ENS_ALPHA, Mlp, smooth  # noqa: E402
from custom.stream_training import SELECTION_BUDGETS  # noqa: E402
from custom.stream_whisper import stacked  # noqa: E402
from custom.two_stage import combined_frame, fit_operating_points, pooled_ci  # noqa: E402

SHARES = (0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.00)
TOLERANCE = 1.0
GATE_ALPHA = 1000.0
JUDGE = dict(data="nb05+extra+hard", head="ens", epochs=10, smooth=3)    # experiment 5's chosen candidate
KINDS = ("nb05", "extra", "hard")
LABEL = "SIMULATED streams; gated cascade (YAMNet doorman -> experiment-5 judge); not a live-device test"


# ----------------------------------------------------------------------------- pieces (unit-tested)
def gate_threshold(scores_tier1: np.ndarray, share: float) -> float:
    """Threshold that lets `share` of the Tier-1 windows through (share 1.0 -> everything)."""
    if share >= 1.0:
        return -np.inf
    return float(np.quantile(scores_tier1, 1.0 - share))


def gated_scored(streams: List[Dict], p_gate: List[np.ndarray], p_judge: List[np.ndarray], thr: float, m: int) -> List[tuple]:
    """(smoothed window table, events, hours) per stream; windows the doorman stops are never judged (NaN)."""
    out = []
    for s, g, j in zip(streams, p_gate, p_judge):
        fr = combined_frame(s["frame"], g, j, None if thr == -np.inf else thr)
        out.append((smooth(fr, m), s["events"], s["hours"]))
    return out


def selection_score(ops: Dict) -> float:
    return round(float(np.mean([100 * ops[b]["val_recall"] for b in SELECTION_BUDGETS])), 2)


def pick_share(rows: List[Dict], tol: float = TOLERANCE) -> Dict:
    """Smallest share whose score is within `tol` of the ungated (share 1.0) score."""
    ref = next(r for r in rows if r["share"] >= 1.0)["val_selection_score"]
    ok = [r for r in rows if r["val_selection_score"] >= ref - tol]
    return sorted(ok, key=lambda r: r["share"])[0]


# ----------------------------------------------------------------------------- data
def load_training(work: Path) -> Dict:
    win = {}
    for k in KINDS:
        for f in (1, 2, 3, 4):
            d = np.load(work / f"train_{k}_fold{f}.npz")
            win[(k, f)] = {c: d[c] for c in ("x", "w", "y")}
    return win


def load_streams(work: Path, split: str) -> List[Dict]:
    streams = pickle.loads((work / f"streams_{split}.pkl").read_bytes())["streams"]
    d = np.load(work / f"whisper_short_{split}.npz")
    for i, s in enumerate(streams):
        s["whisper"] = d[f"w{i}"]
        assert len(s["whisper"]) == len(s["feats"]), f"{split} stream {i}: Whisper and YAMNet window counts differ"
    return streams


def train(win: Dict, folds) -> tuple:
    """(judge function, doorman function) trained on `folds` exactly like experiment 5's chosen candidate."""
    from custom.heads import FastRidgePath, class_balanced_weights
    sets = [win[(k, f)] for k in KINDS for f in folds]
    x, y = stacked(sets)                                  # YAMNet 2048 + Whisper 768
    w = class_balanced_weights(y)
    ridge = FastRidgePath(x, y, w).model(ENS_ALPHA)
    mlp = Mlp(x, y, w, epochs=(JUDGE["epochs"],), name=f"MLP folds {list(folds)}")
    door = FastRidgePath(np.concatenate([s["x"] for s in sets]), y, w).model(GATE_ALPHA)

    def judge(feats):
        return 0.5 * (mlp.proba(feats, JUDGE["epochs"]) + ridge.predict_proba(feats))[:, 0]

    def doorman(yfeats):
        return 1.0 - door.predict_proba(yfeats)[:, 2]
    return judge, doorman


def probs(streams, judge, doorman):
    pj = [judge(np.hstack([s["feats"], s["whisper"]])) for s in streams]
    pg = [doorman(s["feats"]) for s in streams]
    return pj, pg


def save_stream_probs(path: Path, streams, pj, pg, thr):
    """Per stream: window times, Tier-1 flag, judge p(Distress) (ungated), doorman score, gated flag, events."""
    arrs = {}
    for i, (s, j, g) in enumerate(zip(streams, pj, pg)):
        fr = s["frame"]
        idx = fr["feat_idx"].to_numpy()
        v = idx >= 0
        pj_full = np.full(len(fr), np.nan); pj_full[v] = j[idx[v]]
        pg_full = np.full(len(fr), np.nan); pg_full[v] = g[idx[v]]
        arrs[f"s{i}_t"] = fr["t_s"].to_numpy(np.float32)
        arrs[f"s{i}_judge"] = pj_full.astype(np.float32)
        arrs[f"s{i}_door"] = pg_full.astype(np.float32)
    meta = [dict(bed=s["bed"], kind=s["kind"], hours=s["hours"], events=s["events"]) for s in streams]
    np.savez_compressed(path, meta=np.array(json.dumps(meta, default=float)), gate_threshold=np.array(thr), **arrs)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=PIPELINE_ROOT / "output" / "cached_embeddings" / "two_stage_streams")
    ap.add_argument("--out-dir", type=Path, default=PIPELINE_ROOT / "output" / "gated_cascade")
    ap.add_argument("--exp5-dir", type=Path, default=PIPELINE_ROOT / "output" / "stream_boost")
    ap.add_argument("--score-test", action="store_true")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    win = load_training(a.work_dir)
    val = load_streams(a.work_dir, "val")
    exp5_val = json.loads((a.exp5_dir / "stream_boost_validation.json").read_text())["chosen"]

    # ---------------- validation
    judge, doorman = train(win, (1, 2, 3))
    pj, pg = probs(val, judge, doorman)
    tier1 = np.concatenate(pg)
    rows, ops_by_share = [], {}
    for share in SHARES:
        thr = gate_threshold(tier1, share)
        sc = gated_scored(val, pg, pj, thr, JUDGE["smooth"])
        ops = fit_operating_points(sc, BUDGETS)
        ops_by_share[share] = (thr, ops)
        passed = float(np.mean(tier1 >= thr))
        hours = sum(s["hours"] for s in val)
        rows.append(dict(share=share, gate_threshold=thr if share < 1 else None, passed_share_tier1=round(passed, 4),
                         whisper_calls_per_hour=round(passed * len(tier1) / hours, 1), val_selection_score=selection_score(ops),
                         **{f"val_recall_at_{b:g}": round(100 * ops[b]["val_recall"], 1) for b in BUDGETS}))
        print(f"share {share:.2f}: Whisper on {100 * passed:.1f} % of voice windows -> score {rows[-1]['val_selection_score']} "
              f"({time.time() - t0:.0f}s)", flush=True)
    ref = next(r for r in rows if r["share"] >= 1)["val_selection_score"]
    check = {"expected_exp5_val_score": exp5_val["val_selection_score"], "got_ungated": ref,
             "ok": abs(ref - exp5_val["val_selection_score"]) <= 0.5,
             "note": "MLP retrained on this machine; Ridge-only candidates reproduce experiment 5 exactly"}
    chosen = pick_share(rows)
    pd.DataFrame(rows).to_csv(a.out_dir / "gate_curve_val.csv", index=False)
    (a.out_dir / "validation.json").write_text(json.dumps(dict(label=LABEL, judge=JUDGE, gate_alpha=GATE_ALPHA, shares=SHARES,
        tolerance=TOLERANCE, reproduction_check=check, curve=rows, chosen=chosen,
        operating_points={f"{s:g}": {f"{b:g}": o for b, o in ops.items()} for s, (_, ops) in ops_by_share.items()}),
        indent=2, default=float))
    save_stream_probs(a.out_dir / "stream_probs_val.npz", val, pj, pg, ops_by_share[chosen["share"]][0])
    print(f"\nreproduction check (ungated == experiment 5 validation): {check}")
    print(f"chosen share {chosen['share']}: Whisper on {100 * chosen['passed_share_tier1']:.1f} % of voice windows, "
          f"score {chosen['val_selection_score']} vs ungated {ref}")
    if not a.score_test:
        print("frozen test not touched")
        return 0

    # ---------------- frozen test: experiment 5's SAVED judge (folds 1-4), no new fitting
    # Retraining the MLP on this machine does not reproduce experiment 5 (the MLP varies by a few points between runs;
    # the deterministic Ridge reproduces exactly), so the test streams are scored with the judge files experiment 5
    # saved and at experiment 5's own validation operating points. The published test numbers must come out exactly;
    # nothing is chosen on the test streams. A gated test is scored only if validation chose a share below 1.0.
    from demo.live_listen import BoostJudge
    test = load_streams(a.work_dir, "test")
    saved = BoostJudge("ens", a.exp5_dir / "models")
    pj_t = [saved.proba(np.hstack([s["feats"], s["whisper"]]))[:, 0] for s in test]
    pg_t = [doorman(s["feats"]) for s in test]           # doorman and threshold from validation (folds 1-3)
    exp5_ops = json.loads((a.exp5_dir / "stream_boost_validation.json").read_text())["operating_points"][exp5_val["key"]]
    sc = gated_scored(test, pg_t, pj_t, -np.inf, JUDGE["smooth"])
    curve = [dict(budget_fa_per_h=float(b), **pooled_ci({**exp5_ops[f"{b:g}"]}, sc)) for b in BUDGETS]
    pub = pd.read_csv(a.exp5_dir / "test_recall_vs_false_alarms.csv")
    mine = pd.DataFrame(curve)
    rep = dict(published_hits=pub.distress_hits.tolist(), reproduced_hits=mine.distress_hits.tolist(),
               published_false_alarms=pub.false_alarms.tolist(), reproduced_false_alarms=mine.false_alarms.tolist())
    rep["ok"] = rep["published_hits"] == rep["reproduced_hits"] and rep["published_false_alarms"] == rep["reproduced_false_alarms"]
    res = {"ungated_experiment5_saved_judge": dict(share=1.0, curve=curve)}
    if chosen["share"] < 1.0:
        thr, ops = ops_by_share[chosen["share"]]
        scg = gated_scored(test, pg_t, pj_t, thr, JUDGE["smooth"])
        res["gated"] = dict(share=chosen["share"], passed_share_tier1_test=round(float(np.mean(np.concatenate(pg_t) >= thr)), 4),
                            curve=[dict(budget_fa_per_h=float(b), **pooled_ci(ops[b], scg)) for b in BUDGETS])
    (a.out_dir / "test_results.json").write_text(json.dumps(dict(label=LABEL, chosen_on_validation=chosen, reproduction_check=rep,
                                                                  results=res), indent=2, default=float))
    if not rep["ok"]:
        print(f"\nTEST REPRODUCTION FAILED, nothing saved for fusion: {rep}")
        return 1
    save_stream_probs(a.out_dir / "stream_probs_test.npz", test, pj_t, pg_t, ops_by_share[chosen["share"]][0])
    print(f"\ntest reproduction check (saved judge == published experiment 5): {rep}")
    for name, r in res.items():
        print(f"\n{name}:")
        print(pd.DataFrame(r["curve"])[["budget_fa_per_h", "event_recall_pct", "event_recall_ci95", "false_alarms", "fa_per_hour"]].to_string(index=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
