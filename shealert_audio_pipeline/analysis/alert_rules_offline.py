"""Offline alert-rule study on saved per-window scores (no YAMNet, no Kaggle).

Input: a notebook-04 v2 result folder (window_scores_{val,test}_n*.csv.gz + events_{val,test}.json).
Rules (declared in advance; each applied to p(Distress) of Tier-1 windows, hop 0.5 s):
  raw       - p itself (the current rule; k-of-n on top)
  mean3     - mean of p over the last 3 windows (1.5 s)
  contrast  - p minus the median p of the previous 20 s (40 windows): "a jump above the recent background"
  contrast3 - mean3 minus the median of the previous 20 s
For every (model, rule) the operating point (threshold, k-of-n) is fitted on VALIDATION streams per FA/hour
budget. Selection score (declared): mean val Distress event recall at budgets {1, 2, 5, 10} FA/h.
The frozen test streams are then scored once for every (model, rule) and ALL are reported.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from custom.hard_negatives import BUDGETS, pooled  # noqa: E402
from custom.stream_sim import fit_operating_point  # noqa: E402

RULES = ("raw", "mean3", "contrast", "contrast3")
SELECTION_BUDGETS = (1.0, 2.0, 5.0, 10.0)
BACKGROUND_WINDOWS = 40  # 20 s at hop 0.5 s


def rule_scores(w: pd.DataFrame, rule: str) -> np.ndarray:
    """Transformed score for ONE stream (rows sorted by time). Non-Tier-1 windows -> NaN (never fire)."""
    p = np.where(w["tier1"].to_numpy(), w["p_distress"].to_numpy(), np.nan)
    s = pd.Series(p)
    base = s.rolling(3, min_periods=1).mean() if rule in ("mean3", "contrast3") else s
    if rule.startswith("contrast"):
        bg = s.shift(1).rolling(BACKGROUND_WINDOWS, min_periods=5).median()  # previous 20 s only (causal)
        base = base - bg.fillna(0.0)
    out = base.to_numpy()
    out[~w["tier1"].to_numpy()] = np.nan
    return out


def scored_streams(scores_csv: Path, events_json: Path, rule: str) -> list:
    w = pd.read_csv(scores_csv)
    ev = {e["stream"]: e for e in json.loads(events_json.read_text())}
    res = []
    for sid, g in w.groupby("stream", sort=True):
        g = g.sort_values("t_s").reset_index(drop=True)
        res.append((pd.DataFrame({"end_s": g["end_s"], "p_distress": rule_scores(g, rule)}), ev[sid]["events"], ev[sid]["hours"]))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=True, help="notebook 04 v2 output (window scores + events)")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    models = sorted(int(p.name.split("_n")[1].split(".")[0]) for p in args.results_dir.glob("window_scores_val_n*.csv.gz"))

    rows, fits = [], {}
    for n in models:
        for rule in RULES:
            val = scored_streams(args.results_dir / f"window_scores_val_n{n}.csv.gz", args.results_dir / "events_val.json", rule)
            fits[(n, rule)] = {b: fit_operating_point(val, b) for b in BUDGETS}
            row = {"hard_negatives": n, "rule": rule, **{f"val_recall_at_{b:g}": round(100 * fits[(n, rule)][b]["val_recall"], 1) for b in BUDGETS}}
            row["val_selection_score"] = round(float(np.mean([row[f"val_recall_at_{b:g}"] for b in SELECTION_BUDGETS])), 2)
            rows.append(row)
            print(row, flush=True)
    val = pd.DataFrame(rows)
    val.to_csv(args.out_dir / "val_alert_rules.csv", index=False)
    best = val.sort_values(["val_selection_score", "hard_negatives"], ascending=[False, True]).iloc[0]
    chosen = (int(best["hard_negatives"]), str(best["rule"]))

    test_rows = []
    for (n, rule), f in fits.items():
        test = scored_streams(args.results_dir / f"window_scores_test_n{n}.csv.gz", args.results_dir / "events_test.json", rule)
        for b in BUDGETS:
            test_rows.append({"hard_negatives": n, "rule": rule, "budget_fa_per_h": b, **pooled(f[b], test)})
    test = pd.DataFrame(test_rows)
    test.to_csv(args.out_dir / "test_alert_rules.csv", index=False)
    (args.out_dir / "alert_rules_summary.json").write_text(json.dumps({
        "label": "SIMULATED streams; offline alert-rule study on notebook-04 v2 window scores; not a live-device test",
        "source": str(args.results_dir), "rules": RULES, "selection": f"mean val recall at {SELECTION_BUDGETS} FA/h",
        "chosen_on_validation": {"hard_negatives": chosen[0], "rule": chosen[1], "val_selection_score": float(best["val_selection_score"])},
    }, indent=2))
    pd.set_option("display.width", 250)
    print("chosen on validation:", chosen)
    print(test[(test.hard_negatives == chosen[0]) & (test.rule == chosen[1])].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
