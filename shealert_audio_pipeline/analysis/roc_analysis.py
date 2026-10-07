"""SheAlert ROC & Decision Threshold Optimization Engine (FR-5.1, FR-5.3, LM-5).

Statistically justifies and validates the three SheAlert sensitivity operating modes:
- Safe Mode (Threshold = 0.65): High specificity, minimal false alarms in calm environments.
- Standard Mode (Threshold = 0.50): Balanced sensitivity and specificity.
- Aggressive Mode (Threshold = 0.35): High sensitivity / maximum recall for hazardous contexts.

Calculates:
- ROC Curve & ROC-AUC score for binary Threat detection (Distress/Aggression vs Normal).
- Precision-Recall Curve & Average Precision (PR-AUC).
- Sensitivity (Recall), Specificity, False Positive Rate (FPR), Precision, and F1 at preset thresholds.
- Mathematically optimal operating point via Youden's J statistic: J = TPR - FPR.
- F1-optimal decision threshold: argmax_T F1(T).
"""

import sys
import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    f1_score,
    recall_score,
    precision_score,
)

PIPELINE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PIPELINE_ROOT))

import config
from utils import resolve_relative_path
from train_stage1_e2e import load_audio_waveform


def parse_args():
    parser = argparse.ArgumentParser(description="SheAlert ROC & Decision Threshold Analysis Engine.")
    parser.add_argument(
        "--splits-file",
        type=Path,
        default=config.OUTPUT_DIR / "splits.csv",
        help="Path to splits.csv dataset manifest.",
    )
    parser.add_argument(
        "--tflite-path",
        type=Path,
        default=config.OUTPUT_DIR / "models" / "stage1_e2e_raw_fp16.tflite",
        help="Path to standalone FP16 raw-waveform TFLite binary.",
    )
    parser.add_argument(
        "--target-dataset",
        type=str,
        default="realworld_urdu",
        choices=["realworld_urdu", "val_fold2", "all_urdu"],
        help="Target evaluation corpus for threshold validation.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=500,
        help="Maximum samples to evaluate (for fast CPU validation).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=config.OUTPUT_DIR / "stage1_metrics" / "roc_threshold_analysis.json",
        help="Destination path for structured ROC JSON report.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=config.OUTPUT_DIR / "stage1_metrics" / "roc_sweep.csv",
        help="Destination path for full threshold sweep CSV table.",
    )
    return parser.parse_args()


class TFLiteEvaluator:
    """Wrapper to run standalone TFLite model on raw audio waveforms."""

    def __init__(self, tflite_path: Path):
        self.interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        self.interpreter.allocate_tensors()
        self.in_idx = self.interpreter.get_input_details()[0]["index"]
        self.out_idx = self.interpreter.get_output_details()[0]["index"]

    def predict(self, wav: np.ndarray) -> np.ndarray:
        if len(wav) < 48000:
            wav = np.pad(wav, (0, 48000 - len(wav)), mode="constant")
        elif len(wav) > 48000:
            wav = wav[:48000]

        max_val = np.max(np.abs(wav))
        if max_val > 1e-6:
            wav = wav / max_val

        self.interpreter.set_tensor(self.in_idx, wav.astype(np.float32))
        self.interpreter.invoke()
        probs = self.interpreter.get_tensor(self.out_idx)
        if probs.ndim > 1:
            probs = probs[0]
        return probs.astype(np.float32)


def select_evaluation_subset(df_splits: pd.DataFrame, target: str, max_samples: int) -> pd.DataFrame:
    """Filters evaluation records based on target corpus specification."""
    if target == "realworld_urdu":
        subset = df_splits[df_splits["source_dataset"] == "realworld_urdu"].copy()
    elif target == "val_fold2":
        # Fold 2 validation split from training manifest
        subset = df_splits[df_splits["fold"].astype(str) == "2"].copy()
    elif target == "all_urdu":
        subset = df_splits[df_splits["source_dataset"].isin(["realworld_urdu", "urduser", "urduspeech"])].copy()
    else:
        raise ValueError(f"Unknown target dataset: {target}")

    # Binary Threat definition: Distress (0) or Aggression (1) = Threat (1); Normal (2) = Safe (0)
    subset = subset[subset["label"].isin(["Distress", "Aggression", "Normal"])].copy()
    subset["is_threat"] = subset["label"].apply(lambda l: 1 if l in ["Distress", "Aggression"] else 0)

    if len(subset) > max_samples:
        subset = subset.sample(n=max_samples, random_state=42).reset_index(drop=True)

    return subset


def evaluate_predictions(evaluator: TFLiteEvaluator, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """Runs inference across the dataset and returns ground truth, threat scores, and inference latencies."""
    y_true = []
    threat_scores = []
    latencies = []

    print(f"Executing TFLite raw-waveform inference over {len(df)} clips...")
    for idx, row in df.iterrows():
        full_path = resolve_relative_path(row["filepath"])
        if not full_path.exists():
            continue

        try:
            wav = load_audio_waveform(full_path, target_sr=16000, target_duration=3.0)
            t0 = time.perf_counter()
            probs = evaluator.predict(wav)
            lat = (time.perf_counter() - t0) * 1000.0

            # Threat score = P(Distress) + P(Aggression) = 1.0 - P(Normal)
            threat_p = float(probs[0] + probs[1])

            y_true.append(row["is_threat"])
            threat_scores.append(threat_p)
            latencies.append(lat)
        except Exception as e:
            print(f"Warning: error evaluating {full_path.name}: {e}")
            continue

    return np.array(y_true, dtype=int), np.array(threat_scores, dtype=float), latencies


def compute_metrics_at_threshold(y_true: np.ndarray, threat_scores: np.ndarray, threshold: float) -> Dict[str, float]:
    """Calculates full diagnostic metrics for a specific decision threshold."""
    y_pred = (threat_scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    specificity = 1.0 - fpr
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * (precision * tpr) / (precision + tpr) if (precision + tpr) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    youden_j = tpr - fpr

    return {
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "tpr_sensitivity": float(tpr),
        "fpr": float(fpr),
        "specificity": float(specificity),
        "precision": float(precision),
        "f1_score": float(f1),
        "accuracy": float(accuracy),
        "youden_j": float(youden_j),
    }


def main():
    args = parse_args()
    print("=" * 78)
    print("SheAlert Decision Threshold & ROC / PR Analysis Engine")
    print("=" * 78)

    if not args.splits_file.exists():
        print(f"Error: Splits manifest not found: {args.splits_file}")
        sys.exit(1)
    if not args.tflite_path.exists():
        print(f"Error: TFLite model not found: {args.tflite_path}")
        sys.exit(1)

    evaluator = TFLiteEvaluator(args.tflite_path)
    df_splits = pd.read_csv(args.splits_file)
    eval_df = select_evaluation_subset(df_splits, args.target_dataset, args.max_samples)

    print(f"Target Corpus: {args.target_dataset} ({len(eval_df)} samples)")
    print(f"Class Distribution: {eval_df['label'].value_counts().to_dict()}")
    print(f"Binary Threat Split: Threat={sum(eval_df['is_threat'] == 1)}, Normal={sum(eval_df['is_threat'] == 0)}")

    y_true, threat_scores, latencies = evaluate_predictions(evaluator, eval_df)
    if len(y_true) == 0:
        print("Error: No audio files could be evaluated.")
        sys.exit(1)

    mean_lat = float(np.mean(latencies))
    p95_lat = float(np.percentile(latencies, 95))
    print(f"Inference Latency: Mean={mean_lat:.2f} ms, 95th Percentile={p95_lat:.2f} ms\n")

    # 1. ROC & PR Curve Computation
    fpr_arr, tpr_arr, roc_thresholds = roc_curve(y_true, threat_scores)
    roc_auc = float(auc(fpr_arr, tpr_arr))

    prec_arr, rec_arr, pr_thresholds = precision_recall_curve(y_true, threat_scores)
    pr_auc = float(average_precision_score(y_true, threat_scores))

    print(f"Overall Metrics:")
    print(f"  - ROC-AUC: {roc_auc:.4f}")
    print(f"  - PR-AUC : {pr_auc:.4f}\n")

    # 2. Preset Operating Modes
    modes_results = {
        "Safe (T=0.65)": compute_metrics_at_threshold(y_true, threat_scores, 0.65),
        "Standard (T=0.50)": compute_metrics_at_threshold(y_true, threat_scores, 0.50),
        "Aggressive (T=0.35)": compute_metrics_at_threshold(y_true, threat_scores, 0.35),
    }

    # 3. Fine-grained Threshold Sweep (0.05 to 0.95 with step 0.05)
    sweep_records = []
    best_j = -1.0
    best_j_record = None
    best_f1 = -1.0
    best_f1_record = None

    for t_val in np.linspace(0.05, 0.95, 19):
        rec = compute_metrics_at_threshold(y_true, threat_scores, t_val)
        sweep_records.append(rec)
        if rec["youden_j"] > best_j:
            best_j = rec["youden_j"]
            best_j_record = rec
        if rec["f1_score"] > best_f1:
            best_f1 = rec["f1_score"]
            best_f1_record = rec

    df_sweep = pd.DataFrame(sweep_records)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_sweep.to_csv(args.output_csv, index=False)
    print(f"Saved full threshold sweep table to: {args.output_csv}")

    # 4. Formatted Summary Table
    print("\n" + "=" * 78)
    print(f"{'Operating Mode':<20} | {'Thresh':<7} | {'TPR (Sens)':<10} | {'FPR':<8} | {'Spec':<8} | {'Prec':<8} | {'F1':<6}")
    print("-" * 78)
    for mode_name, m in modes_results.items():
        print(
            f"{mode_name:<20} | {m['threshold']:<7.2f} | "
            f"{m['tpr_sensitivity']*100:<9.1f}% | {m['fpr']*100:<7.1f}% | "
            f"{m['specificity']*100:<7.1f}% | {m['precision']*100:<7.1f}% | "
            f"{m['f1_score']*100:<5.1f}%"
        )
    print("-" * 78)
    if best_j_record:
        print(
            f"{'Youden Optimal':<20} | {best_j_record['threshold']:<7.2f} | "
            f"{best_j_record['tpr_sensitivity']*100:<9.1f}% | {best_j_record['fpr']*100:<7.1f}% | "
            f"{best_j_record['specificity']*100:<7.1f}% | {best_j_record['precision']*100:<7.1f}% | "
            f"{best_j_record['f1_score']*100:<5.1f}%"
        )
    if best_f1_record:
        print(
            f"{'F1 Optimal':<20} | {best_f1_record['threshold']:<7.2f} | "
            f"{best_f1_record['tpr_sensitivity']*100:<9.1f}% | {best_f1_record['fpr']*100:<7.1f}% | "
            f"{best_f1_record['specificity']*100:<7.1f}% | {best_f1_record['precision']*100:<7.1f}% | "
            f"{best_f1_record['f1_score']*100:<5.1f}%"
        )
    print("=" * 78 + "\n")

    # 5. Export JSON Report
    report = {
        "target_dataset": args.target_dataset,
        "sample_count": len(y_true),
        "threat_count": int(np.sum(y_true == 1)),
        "normal_count": int(np.sum(y_true == 0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "latency_mean_ms": mean_lat,
        "latency_p95_ms": p95_lat,
        "preset_modes": modes_results,
        "youden_optimal": best_j_record,
        "f1_optimal": best_f1_record,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved structured ROC analysis to: {args.output_json}")


if __name__ == "__main__":
    main()
