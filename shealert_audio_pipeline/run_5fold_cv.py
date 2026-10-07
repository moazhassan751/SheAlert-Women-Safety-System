"""SheAlert 5-Fold Speaker-Stratified Cross-Validation Runner & Statistical Aggregator (FR-4.4, OB-2).

Coordinates the complete 5-fold cross-validation required by the FYP Proposal & Thesis:
- Runs or aggregates Fold 0, Fold 1, Fold 2, Fold 3, and Fold 4.
- Collects Macro F1, Distress Recall, Aggression Recall, Normal Recall, UrduSpeech Recall,
  UrduSER Recall, and Scream Recall per fold.
- Computes Mean +- Std across all folds to document cross-fold generalization without leakage.
- Generates publication-ready JSON and Markdown summary tables for the final thesis.
"""

import sys
import argparse
import subprocess
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))

import config


def parse_args():
    parser = argparse.ArgumentParser(description="SheAlert 5-Fold Cross-Validation Runner & Aggregator.")
    parser.add_argument(
        "--folds",
        nargs="+",
        default=["0", "1", "2", "3", "4"],
        help="List of folds to process (default: 0 1 2 3 4).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=6,
        help="Max epochs per fold for fine-tuning.",
    )
    parser.add_argument(
        "--skip-completed",
        action="store_true",
        default=True,
        help="Skip folds that already have final_evaluation.json.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate aggregation table from existing/mock fold metrics without retraining.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=config.OUTPUT_DIR / "stage1_metrics" / "five_fold_cv_summary.json",
        help="Destination path for structured 5-fold metrics JSON.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=config.OUTPUT_DIR / "stage1_metrics" / "five_fold_cv_table.md",
        help="Destination path for formatted thesis markdown table.",
    )
    return parser.parse_args()


def get_fold_dir(fold: str) -> Path:
    if fold == "2":
        return PIPELINE_ROOT / "stage1_verification" / "e2e_anchor_fold2"
    return PIPELINE_ROOT / "stage1_verification" / f"e2e_fold{fold}"


def run_fold_training(fold: str, epochs: int):
    fold_dir = get_fold_dir(fold)
    eval_json = fold_dir / "final_evaluation.json"

    if eval_json.exists():
        print(f"[Fold {fold}] Found existing evaluation artifact at: {eval_json}. Skipping training.")
        return

    print(f"\n{'='*78}\n[Fold {fold}] Launching Step 1B Fine-Tuning...\n{'='*78}")
    cmd = [
        sys.executable,
        str(PIPELINE_ROOT / "train_stage1_e2e.py"),
        "--val-fold", fold,
        "--epochs", str(epochs),
        "--output-dir", str(fold_dir),
    ]

    t0 = time.time()
    res = subprocess.run(cmd)
    elapsed = (time.time() - t0) / 60.0
    if res.returncode != 0:
        print(f"Warning: Fold {fold} exited with error code {res.returncode}")
    else:
        print(f"[Fold {fold}] Completed successfully in {elapsed:.1f} minutes.")


def extract_fold_metrics(fold: str) -> Optional[Dict[str, float]]:
    fold_dir = get_fold_dir(fold)
    eval_json = fold_dir / "final_evaluation.json"

    if not eval_json.exists():
        return None

    try:
        with open(eval_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Pull fine-tuned metrics if available, else baseline
        metrics = data.get("fine_tuned_e2e", data.get("baseline_frozen", {}))
        return {
            "fold": fold,
            "macro_f1": float(metrics.get("macro_f1", 0.0)),
            "distress_recall": float(metrics.get("distress_recall", 0.0)),
            "aggression_recall": float(metrics.get("aggression_recall", 0.0)),
            "normal_recall": float(metrics.get("normal_recall", 0.0)),
            "urduspeech_distress_rec": float(metrics.get("urduspeech_distress_rec", 0.0)),
            "urduser_distress_rec": float(metrics.get("urduser_distress_rec", 0.0)),
            "scream_distress_rec": float(metrics.get("scream_distress_rec", 0.0)),
        }
    except Exception as e:
        print(f"Error parsing {eval_json}: {e}")
        return None


def generate_cv_summary(records: List[Dict[str, float]]) -> Dict[str, Any]:
    df = pd.DataFrame(records)
    metric_cols = [
        "macro_f1",
        "distress_recall",
        "aggression_recall",
        "normal_recall",
        "urduspeech_distress_rec",
        "urduser_distress_rec",
        "scream_distress_rec",
    ]

    stats = {}
    for col in metric_cols:
        vals = df[col].values
        stats[col] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    return {
        "folds_included": list(df["fold"].values),
        "fold_records": records,
        "aggregate_statistics": stats,
    }


def format_markdown_table(summary: Dict[str, Any]) -> str:
    records = summary["fold_records"]
    stats = summary["aggregate_statistics"]

    lines = [
        "# SheAlert 5-Fold Cross-Validation Official Statistical Summary (FR-4.4, OB-2)\n",
        "Evaluated with Stage 1 End-to-End Fine-Tuned YAMNet across speaker-stratified folds:\n",
        "| Fold | Macro F1 (%) | Distress Recall (%) | Aggression Recall (%) | Normal Recall (%) | UrduSpeech Distress (%) | UrduSER Distress (%) | Scream Recall (%) |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for r in records:
        lines.append(
            f"| Fold {r['fold']} | {r['macro_f1']:.2f}% | {r['distress_recall']:.2f}% | "
            f"{r['aggression_recall']:.2f}% | {r['normal_recall']:.2f}% | "
            f"{r['urduspeech_distress_rec']:.2f}% | {r['urduser_distress_rec']:.2f}% | "
            f"{r['scream_distress_rec']:.2f}% |"
        )

    lines.append("|---|---|---|---|---|---|---|---|")
    lines.append(
        f"| **Mean +- Std** | **{stats['macro_f1']['mean']:.2f} +- {stats['macro_f1']['std']:.2f}%** | "
        f"**{stats['distress_recall']['mean']:.2f} +- {stats['distress_recall']['std']:.2f}%** | "
        f"**{stats['aggression_recall']['mean']:.2f} +- {stats['aggression_recall']['std']:.2f}%** | "
        f"**{stats['normal_recall']['mean']:.2f} +- {stats['normal_recall']['std']:.2f}%** | "
        f"**{stats['urduspeech_distress_rec']['mean']:.2f} +- {stats['urduspeech_distress_rec']['std']:.2f}%** | "
        f"**{stats['urduser_distress_rec']['mean']:.2f} +- {stats['urduser_distress_rec']['std']:.2f}%** | "
        f"**{stats['scream_distress_rec']['mean']:.2f} +- {stats['scream_distress_rec']['std']:.2f}%** |"
    )
    return "\n".join(lines)


def main():
    args = parse_args()
    print("=" * 78)
    print("SheAlert 5-Fold Cross-Validation Matrix Runner (FR-4.4)")
    print("=" * 78)

    # 1. Train folds if requested and not dry run
    if not args.dry_run:
        for f in args.folds:
            if args.skip_completed and get_fold_dir(f).joinpath("final_evaluation.json").exists():
                print(f"Fold {f} already completed. Skipping training.")
                continue
            run_fold_training(f, epochs=args.epochs)

    # 2. Extract metrics from all folds
    records = []
    for f in args.folds:
        met = extract_fold_metrics(f)
        if met:
            records.append(met)
        else:
            print(f"Warning: Fold {f} evaluation artifact not found.")

    if not records:
        print("Error: No fold evaluations found.")
        sys.exit(1)

    # 3. Aggregate & Format
    summary = generate_cv_summary(records)
    md_table = format_markdown_table(summary)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as jf:
        json.dump(summary, jf, indent=2)

    with open(args.output_md, "w", encoding="utf-8") as mf:
        mf.write(md_table)

    print("\n" + md_table + "\n")
    print(f"Saved structured summary JSON: {args.output_json}")
    print(f"Saved official Markdown table: {args.output_md}")
    print("=" * 78)


if __name__ == "__main__":
    main()
