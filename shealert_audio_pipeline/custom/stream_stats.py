"""Full statistics for the continuous-listening detectors (experiments 4, 5 and 6) on the frozen TEST streams.

Reporting only: the models, smoothing and operating points are the ones already chosen on validation and already
scored once on the test streams (custom/stream_whisper.py, custom/stream_boost.py); nothing is selected here. The
event recall and false alarms reproduce those runs exactly (checked below); this adds:
  * alarm level: all alarms, true alarms, ALARM PRECISION (= true / all), event recall, F1, false alarms per hour,
    and where each false alarm happened (during an Aggression phrase, a Normal phrase, or background only);
  * window level (every 3 s window, hop 0.5 s): Distress-vs-rest accuracy, precision, recall, F1 at the operating
    threshold (non-voice windows count as 'not Distress'; truth = a Distress phrase covers >= half the window);
    and 3-class accuracy / macro-F1 on voice windows that one phrase covers >= half (argmax of the judge).
SIMULATED streams; not a live-device test.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from custom.hard_negatives import BUDGETS, pooled  # noqa: E402
from custom.stream_sim import alerts_from, evaluate_alerts  # noqa: E402
from custom.two_stage import combined_frame  # noqa: E402

REPO = PIPELINE_ROOT.parent
NAMES = {0: "Distress", 1: "Aggression", 2: "Normal"}


def false_alarm_places(alerts: List[float], events: List[Dict], tol_s: float = 1.5) -> Dict[str, int]:
    """For each alarm that is NOT on a Distress phrase: during which other phrase (or background only) it fired.
    Spans as in stream_sim.evaluate_alerts: [start, end + 3 s + tol]."""
    out = {"Distress": 0, "Aggression": 0, "Normal": 0, "background": 0}
    for a in alerts:
        labels = [e["label"] for e in events if e["start_s"] <= a <= e["end_s"] + 3.0 + tol_s]
        if 0 in labels:
            out["Distress"] += 1
        elif 1 in labels:
            out["Aggression"] += 1
        elif 2 in labels:
            out["Normal"] += 1
        else:
            out["background"] += 1
    return out


def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p + r and not np.isnan(p + r) else float("nan")
    return {"precision_pct": round(100 * p, 1), "recall_pct": round(100 * r, 1), "f1_pct": round(100 * f, 1)}


def alarm_level(scored: List[tuple], op: Dict) -> Dict:
    n_alarms = fa = hits = n_events = 0
    hours, places = 0.0, {"Aggression": 0, "Normal": 0, "background": 0}
    for sc, events, h in scored:
        al = alerts_from(sc, op["threshold"], op["k"], op["n"])
        r = evaluate_alerts(al, events, h)
        n_alarms += len(al); fa += r["false_alarms"]; hours += h
        if r["distress_events"]:
            hits += int(round(r["distress_event_recall_pct"] / 100 * r["distress_events"])); n_events += r["distress_events"]
        pl = false_alarm_places(al, events)
        for k in places:
            places[k] += pl[k]
    true_alarms = n_alarms - fa
    precision = true_alarms / n_alarms if n_alarms else float("nan")
    recall = hits / n_events
    f1 = 2 * precision * recall / (precision + recall) if n_alarms and precision + recall else float("nan")
    return {"alarms": n_alarms, "true_alarms": true_alarms, "false_alarms": fa, "events": n_events, "events_caught": hits,
            "event_recall_pct": round(100 * recall, 1), "alarm_precision_pct": round(100 * precision, 1) if n_alarms else None,
            "f1_pct": round(100 * f1, 1) if n_alarms else None, "false_alarms_per_hour": round(fa / hours, 2),
            "false_alarm_places": places}


def window_level(streams: List[Dict], probs: List[np.ndarray], scored: List[tuple], threshold: float) -> Dict:
    """Distress-vs-rest at the threshold over every window, and 3-class on single-phrase voice windows."""
    from sklearn.metrics import f1_score

    tp = fp = fn = tn = 0
    y3, p3 = [], []
    for s, pr, (sc, _, _) in zip(streams, probs, scored):
        truth = np.array([c == "Distress" for c in s["content"]])
        pred = (sc["p_distress"].fillna(-1.0).to_numpy() >= threshold)
        tp += int(np.sum(truth & pred)); fp += int(np.sum(~truth & pred)); fn += int(np.sum(truth & ~pred)); tn += int(np.sum(~truth & ~pred))
        idx = s["frame"]["feat_idx"].to_numpy()
        for i, c in enumerate(s["content"]):
            if c in ("Distress", "Aggression", "Normal") and idx[i] >= 0:
                y3.append({"Distress": 0, "Aggression": 1, "Normal": 2}[c]); p3.append(int(np.argmax(pr[idx[i]])))
    y3, p3 = np.array(y3), np.array(p3)
    return {"windows": tp + fp + fn + tn, "distress_windows": tp + fn, **prf(tp, fp, fn),
            "accuracy_pct": round(100 * (tp + tn) / (tp + fp + fn + tn), 2),
            "three_class_speech_windows": {"n": int(len(y3)), "accuracy_pct": round(100 * float(np.mean(y3 == p3)), 1),
                                           "macro_f1_pct": round(100 * f1_score(y3, p3, average="macro"), 1),
                                           "per_class_recall_pct": {NAMES[c]: round(100 * float(np.mean(p3[y3 == c] == c)), 1) for c in (0, 1, 2)}}}


def smooth_scored(streams, p, m):
    from custom.stream_boost import smooth

    return [(smooth(combined_frame(s["frame"], pi, None, None), m), s["events"], s["hours"]) for s, pi in zip(streams, p)]


def main() -> int:
    pipe = PIPELINE_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=pipe / "output" / "cached_embeddings" / "two_stage_streams")
    ap.add_argument("--out", type=Path, default=pipe / "output" / "stream_boost" / "full_test_stats.json")
    args = ap.parse_args()
    import pickle

    from demo.live_listen import BoostJudge, Dense

    test = pickle.loads((args.work_dir / "streams_test.pkl").read_bytes())["streams"]
    w = np.load(args.work_dir / "whisper_short_test.npz")
    feats = [np.hstack([s["feats"], w[f"w{i}"]]) for i, s in enumerate(test)]
    hours = sum(s["hours"] for s in test)

    v4 = json.loads((pipe / "output" / "stream_whisper" / "stream_whisper_results.json").read_text())
    v5 = json.loads((pipe / "output" / "stream_boost" / "stream_boost_results.json").read_text())
    models = {"experiment 4 (Ridge)": (Dense(pipe / "output" / "stream_whisper" / "models" / "stream_concat_ridge_dense.npz"),
                                        v4["operating_points"][v4["chosen_on_validation"]], 1, v4["test_curve"]),
              "experiment 5 (" + v5["chosen_on_validation"] + ")": (BoostJudge(v5["chosen"]["head"]),
                                        v5["operating_points"][v5["chosen_on_validation"]], int(v5["chosen"]["smooth"]), v5["test_curve"])}
    mix = pipe / "output" / "stream_mix" / "stream_mix_results.json"
    if mix.exists():  # experiment 6 (custom/stream_mix.py), loaded from its saved files as the laptop demo does
        v6 = json.loads(mix.read_text())
        models["experiment 6 (" + v6["chosen_on_validation"] + ")"] = (
            BoostJudge(v6["chosen"]["head"], pipe / "output" / "stream_mix" / "models"),
            v6["operating_points"][v6["chosen_on_validation"]], int(v6["chosen"]["smooth"]), v6["test_curve"])
    report = {"label": "frozen TEST streams; reporting only (no selection); SIMULATED", "test_hours": round(hours, 2), "models": {}}
    for name, (judge, ops, m, saved_curve) in models.items():
        probs = [judge.proba(f) for f in feats]
        sc = smooth_scored(test, [pr[:, 0] for pr in probs], m)
        rows = []
        for b in BUDGETS:
            op = ops[f"{b:g}"]
            check = pooled(op, sc)
            saved = [c for c in saved_curve if c["budget_fa_per_h"] == b][0]
            assert (check["distress_hits"], check["false_alarms"]) == (saved["distress_hits"], saved["false_alarms"]), (name, b, check, saved)
            rows.append({"budget_fa_per_h": b, "k_of_n": f"{op['k']}/{op['n']}", "threshold": round(op["threshold"], 4),
                         **alarm_level(sc, op), "window": window_level(test, probs, sc, op["threshold"])})
        report["models"][name] = rows
        print(f"\n=== {name}: frozen test streams, {hours:.2f} h, 72 Distress events (matches the saved run) ===")
        for r in rows:
            print(f"budget {r['budget_fa_per_h']:>4g}/h: caught {r['events_caught']}/{r['events']} = recall {r['event_recall_pct']} % | "
                  f"alarms {r['alarms']} (true {r['true_alarms']}, false {r['false_alarms']}) -> precision {r['alarm_precision_pct']} % | "
                  f"F1 {r['f1_pct']} % | {r['false_alarms_per_hour']} FA/h | false alarms during {r['false_alarm_places']}")
        r = rows[BUDGETS.index(10.0)]["window"]
        print(f"windows (10/h point): accuracy {r['accuracy_pct']} %, Distress precision {r['precision_pct']} %, recall "
              f"{r['recall_pct']} %, F1 {r['f1_pct']} % | 3-class on speech windows: {r['three_class_speech_windows']}")
    args.out.write_text(json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
