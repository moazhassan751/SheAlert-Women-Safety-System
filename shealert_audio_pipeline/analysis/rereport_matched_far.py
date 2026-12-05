"""Re-report Ridge R0 and Ensemble E2 at matched Normal-FAR from ONE shared code path.

Uses the saved calibrated validation/test probabilities of the 15-run head benchmark
(output/head_experiments/calibrated_probabilities.npz) and experiment_protocol.threshold_at_far,
so both heads are scored by exactly the same threshold rule (CODE_REVIEW issue 7).
No retraining. Thresholds are fitted on the validation fold only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from experiment_protocol import SEEDS, alert_metrics_at_threshold, threshold_at_far  # noqa: E402
from head_experiments import load_verified_data  # noqa: E402
from provenance import run_identity, sha256_file  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-file", type=Path, default=PIPELINE_ROOT / "output" / "splits.csv")
    parser.add_argument("--cached-dir", type=Path, default=PIPELINE_ROOT / "output" / "cached_embeddings" / "center_3s")
    parser.add_argument("--audit-csv", type=Path, default=PIPELINE_ROOT / "output" / "label_assignment_audit.csv")
    parser.add_argument("--probs", type=Path, default=PIPELINE_ROOT / "output" / "head_experiments" / "calibrated_probabilities.npz")
    parser.add_argument("--output", type=Path, default=PIPELINE_ROOT / "output" / "matched_far_shared" / "matched_far_shared.json")
    args = parser.parse_args()

    folds, _ = load_verified_data(args.cached_dir, args.splits_file, args.audit_csv)
    probs = np.load(args.probs)
    heads = {
        "R0": lambda part, s, t: probs[f"r0_{part}_{s}_{t}"],
        "M0": lambda part, s, t: probs[f"m0_{part}_{s}_{t}"],
        "E2": lambda part, s, t: 0.5 * probs[f"r0_{part}_{s}_{t}"] + 0.5 * probs[f"m0_{part}_{s}_{t}"],
    }
    out = {"far_targets": {}, "note": "Mean over 15 fold-seed runs; R0 is deterministic so its 3 seeds are repeats (5 independent folds)."}
    for far in (0.01, 0.05, 0.10):
        per_head = {}
        for name, get in heads.items():
            runs = []
            for seed in SEEDS:
                for test_fold in range(5):
                    val_fold = (test_fold + 1) % 5
                    val_y, test_y = folds[val_fold]["labels"], folds[test_fold]["labels"]
                    val_p, test_p = get("val", seed, test_fold), get("test", seed, test_fold)
                    assert len(val_p) == len(val_y) and len(test_p) == len(test_y), "probability/label length mismatch"
                    threshold, _ = threshold_at_far(val_p[:, 0], val_y, far)
                    metrics = alert_metrics_at_threshold(test_y, test_p[:, 0], threshold)
                    runs.append({"seed": seed, "test_fold": test_fold, "threshold": threshold, **metrics})
            recall = np.array([r["distress_recall"] for r in runs])
            per_head[name] = {
                "mean_distress_recall_pct": round(100 * float(recall.mean()), 2),
                "mean_normal_far_pct": round(100 * float(np.mean([r["normal_far"] for r in runs])), 2),
                "mean_distress_precision_pct": round(100 * float(np.mean([r["distress_precision"] for r in runs])), 2),
                "runs": runs,
            }
        # Paired E2 - R0 difference per (seed, fold); spread over the 5 independent folds.
        diffs = np.array([e["distress_recall"] - r["distress_recall"] for e, r in zip(per_head["E2"]["runs"], per_head["R0"]["runs"])])
        by_fold = diffs.reshape(len(SEEDS), 5).mean(axis=0)
        per_head["E2_minus_R0"] = {
            "mean_pct_points": round(100 * float(diffs.mean()), 2),
            "per_fold_pct_points": [round(100 * float(x), 2) for x in by_fold],
            "folds_where_E2_better": int(np.sum(by_fold > 0)),
        }
        out["far_targets"][str(far)] = per_head
    out["identity"] = run_identity(splits_file=args.splits_file, audit_csv=args.audit_csv, cache_dir=args.cached_dir,
                                   cache_hash="legacy-center3s-1992a35e6218", seeds=SEEDS,
                                   extra={"probabilities_file": str(args.probs), "probabilities_sha256": sha256_file(args.probs)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for far, block in out["far_targets"].items():
        print(f"FAR {far}: " + " | ".join(f"{k} recall {v['mean_distress_recall_pct']} (FAR {v['mean_normal_far_pct']})" for k, v in block.items() if k != "E2_minus_R0")
              + f" | E2-R0 {block['E2_minus_R0']['mean_pct_points']} pts, per fold {block['E2_minus_R0']['per_fold_pct_points']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
