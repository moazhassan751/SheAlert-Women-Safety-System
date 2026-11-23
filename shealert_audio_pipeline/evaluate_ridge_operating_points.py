"""Matched-FAR and calibration evaluation for the validated ridge head."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

PIPELINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))

from experiment_protocol import SEEDS, nested_splits


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    logits -= np.max(logits, axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.sum(exp, axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)

    def objective(temperature: float) -> float:
        probabilities = softmax(logits / temperature)
        rows = np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)
        return float(-np.mean(np.log(rows)))

    result = minimize_scalar(objective, bounds=(0.05, 20.0), method="bounded")
    return float(result.x)


def threshold_at_far(validation_probs: np.ndarray, validation_labels: np.ndarray, far_target: float) -> tuple[float, float]:
    normal = validation_labels == 2
    candidates = np.unique(np.concatenate(([0.0], validation_probs, [1.0])))
    best_threshold = 1.0
    best_recall = -1.0
    for threshold in candidates:
        alerts = validation_probs >= threshold
        far = float(np.mean(alerts[normal])) if np.any(normal) else 1.0
        distress = validation_labels == 0
        recall = float(np.mean(alerts[distress])) if np.any(distress) else 0.0
        if far <= far_target and recall > best_recall:
            best_recall = recall
            best_threshold = float(threshold)
    return best_threshold, best_recall


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-file", type=Path, default=PIPELINE_ROOT / "output" / "verified_splits.csv")
    parser.add_argument("--cached-dir", type=Path, default=PIPELINE_ROOT / "output" / "cached_embeddings" / "center_3s")
    parser.add_argument("--audit-csv", type=Path, default=PIPELINE_ROOT / "output" / "label_assignment_audit.csv")
    parser.add_argument("--output", type=Path, default=PIPELINE_ROOT / "output" / "ridge_matched_far.json")
    args = parser.parse_args()

    splits = pd.read_csv(args.splits_file)
    splits = splits[splits["fold"].astype(str) != "ood"].copy()
    audit = pd.read_csv(args.audit_csv)
    excluded = set(audit.loc[audit["exclude_for_verified_eval"].astype(bool), "filepath"].astype(str))

    folds = {}
    for fold in range(5):
        data = np.load(args.cached_dir / f"fold_{fold}.npz", allow_pickle=True)
        paths = data["filepaths"].astype(str)
        keep = np.array([path not in excluded for path in paths], dtype=bool)
        features = np.concatenate([data["mean_embeddings"], data["max_embeddings"]], axis=1)[keep]
        labels = data["labels"].astype(np.int32)[keep]
        folds[fold] = (features.astype(np.float32), labels)

    far_targets = (0.01, 0.05, 0.10, 0.20)
    records = []
    pooled = {target: {"threshold": [], "distress_recall": [], "normal_far": [], "distress_precision": []} for target in far_targets}
    temperatures = []

    for seed in SEEDS:
        for rotation in nested_splits(splits):
            test_fold = int(rotation["test_fold"])
            val_fold = int(rotation["val_fold"])
            train_folds = rotation["train_folds"]

            train_x = np.concatenate([folds[f][0] for f in train_folds])
            train_y = np.concatenate([folds[f][1] for f in train_folds])
            val_x, val_y = folds[val_fold]
            test_x, test_y = folds[test_fold]

            scaler = StandardScaler()
            train_x = scaler.fit_transform(train_x)
            val_x = scaler.transform(val_x)
            test_x = scaler.transform(test_x)

            model = RidgeClassifier(alpha=1.0)
            model.fit(train_x, train_y)
            val_logits = model.decision_function(val_x)
            test_logits = model.decision_function(test_x)
            if val_logits.ndim == 1:
                val_logits = np.column_stack((-val_logits, val_logits))
            if test_logits.ndim == 1:
                test_logits = np.column_stack((-test_logits, test_logits))

            temperature = fit_temperature(val_logits, val_y)
            temperatures.append(temperature)
            val_probs = softmax(val_logits / temperature)
            test_probs = softmax(test_logits / temperature)

            binary_true = test_y == 0
            binary_score = test_probs[:, 0]
            try:
                roc_auc = float(roc_auc_score(binary_true, binary_score))
            except ValueError:
                roc_auc = None
            try:
                pr_auc = float(average_precision_score(binary_true, binary_score))
            except ValueError:
                pr_auc = None

            record = {
                "seed": seed,
                "test_fold": test_fold,
                "val_fold": val_fold,
                "temperature": temperature,
                "distress_roc_auc": roc_auc,
                "distress_pr_auc": pr_auc,
                "operating_points": {},
            }

            for target in far_targets:
                threshold, _ = threshold_at_far(val_probs[:, 0], val_y, target)
                alerts = test_probs[:, 0] >= threshold
                distress = test_y == 0
                normal = test_y == 2
                distress_recall = float(np.mean(alerts[distress])) if np.any(distress) else 0.0
                normal_far = float(np.mean(alerts[normal])) if np.any(normal) else 0.0
                distress_precision = float(np.sum(alerts & distress) / max(np.sum(alerts), 1))
                record["operating_points"][str(target)] = {
                    "threshold_from_validation": threshold,
                    "distress_recall": distress_recall,
                    "distress_precision": distress_precision,
                    "normal_false_alarm_rate": normal_far,
                    "confusion_matrix": confusion_matrix(test_y, np.where(alerts, 0, np.where(test_probs[:, 1] >= test_probs[:, 2], 1, 2)), labels=[0, 1, 2]).tolist(),
                }
                pooled[target]["threshold"].append(threshold)
                pooled[target]["distress_recall"].append(distress_recall)
                pooled[target]["normal_far"].append(normal_far)
                pooled[target]["distress_precision"].append(distress_precision)

            records.append(record)

    summary = {
        "public_data_only": True,
        "verified_label_subset": True,
        "method": "validation-fitted temperature and validation-fitted Normal-FAR thresholds",
        "mean_temperature": float(np.mean(temperatures)),
        "temperature_std": float(np.std(temperatures)),
        "operating_points": {},
        "records": records,
    }
    for target in far_targets:
        summary["operating_points"][str(target)] = {
            "mean_threshold": float(np.mean(pooled[target]["threshold"])),
            "mean_distress_recall": float(np.mean(pooled[target]["distress_recall"])),
            "std_distress_recall": float(np.std(pooled[target]["distress_recall"])),
            "mean_normal_false_alarm_rate": float(np.mean(pooled[target]["normal_far"])),
            "std_normal_false_alarm_rate": float(np.std(pooled[target]["normal_far"])),
            "mean_distress_precision": float(np.mean(pooled[target]["distress_precision"])),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
