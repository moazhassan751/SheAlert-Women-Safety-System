"""SheAlert Head Experiments Benchmark Engine.

Compares classification head variants on cached verified 3.0s center-crop YAMNet embeddings:
- R0: Ridge Classifier (alpha in [0.1, 1.0, 10.0] on validation) [reproduces verified baseline 0.73298]
- R1: Ridge Classifier with source+class balanced sample weights
- L1: Logistic Regression (C swept on validation, solver='lbfgs')
- M0: Frozen MLP baseline (2048 -> 256 -> 64 -> 3)
- M1: Regularized MLP with source+class balanced weights, dropout 0.3, weight decay, FAR-penalized early stopping
- E1: Calibrated Ensemble (Average of calibrated Ridge R0 and M1 probabilities)

Protocol:
- 5-fold cross-validation nested 3-way rotation (train 3, validate 1, test 1)
- Seeds 11, 29, 43 (15 evaluations per experiment)
- Hyperparameters chosen strictly on validation fold
- Thresholds for 5% and 10% Normal FAR fit strictly on validation fold
- Out-of-Distribution evaluation on RealWorld-Urdu (fold_ood.npz)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

PIPELINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))

import config
from experiment_protocol import SEEDS, nested_splits

SOURCES_FOR_DISTRESS_RECALL = [
    ("urduser", "UrduSER"),
    ("urduspeech", "UrduSpeech"),
    ("audioset_scream", "AudioSet"),
    ("semour", "SEMOUR+"),
    ("cremad", "CREMA-D"),
    ("ravdess", "RAVDESS"),
]

LABEL_MAP = {"Distress": 0, "Aggression": 1, "Normal": 2}
INDEX_TO_LABEL = {0: "Distress", 1: "Aggression", 2: "Normal"}


# -----------------------------------------------------------------------------
# Calibration and Threshold Utilities
# -----------------------------------------------------------------------------

def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute row-wise softmax stably."""
    logits = np.asarray(logits, dtype=np.float64)
    logits -= np.max(logits, axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.sum(exp, axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit temperature parameter via NLL minimization on validation logits."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)

    def objective(temperature: float) -> float:
        probabilities = softmax(logits / temperature)
        rows = np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)
        return float(-np.mean(np.log(rows)))

    result = minimize_scalar(objective, bounds=(0.05, 20.0), method="bounded")
    return float(result.x)


def threshold_at_far(validation_probs: np.ndarray, validation_labels: np.ndarray, far_target: float) -> tuple[float, float]:
    """Find lowest threshold where validation Normal False Alarm Rate <= far_target."""
    normal = validation_labels == 2
    distress = validation_labels == 0
    order = np.argsort(validation_probs)[::-1]
    s_probs = validation_probs[order]
    s_norm = normal[order]
    s_dist = distress[order]
    cum_norm = np.cumsum(s_norm)
    cum_dist = np.cumsum(s_dist)
    total_norm = np.sum(s_norm)
    total_dist = np.sum(s_dist)
    fars = cum_norm / max(total_norm, 1)
    recalls = cum_dist / max(total_dist, 1)
    valid = fars <= far_target
    if np.any(valid):
        idx = np.where(valid)[0][-1]
        return float(s_probs[idx]), float(recalls[idx])
    return 1.0, 0.0


def compute_source_class_weights(labels: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """Compute balanced sample weights across both class and source dataset.
    
    Each of the 3 classes receives equal total weight (1/3).
    Within each class, each contributing source dataset receives equal weight (1 / S_c).
    Normalized so sum(weights) == N and mean(weights) == 1.0.
    """
    df_w = pd.DataFrame({"label": labels, "source": sources})
    counts = df_w.groupby(["source", "label"]).size()
    num_sources_per_class = df_w.groupby("label")["source"].nunique()

    weights = np.zeros(len(labels), dtype=np.float32)
    for i, (lbl, src) in enumerate(zip(labels, sources)):
        n_sc = counts.loc[(src, lbl)]
        s_c = num_sources_per_class.loc[lbl]
        weights[i] = 1.0 / (s_c * n_sc)

    weights = weights / np.sum(weights) * len(labels)
    return weights


# -----------------------------------------------------------------------------
# Model Architectures
# -----------------------------------------------------------------------------

def build_m0_model(feature_dim: int = 2048, num_classes: int = 3) -> tf.keras.Model:
    """Existing frozen MLP baseline (2048 -> 256 -> 64 -> 3)."""
    inputs = tf.keras.Input(shape=(feature_dim,), name="feature_input")
    x = tf.keras.layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4), name="dense_256")(inputs)
    x = tf.keras.layers.BatchNormalization(name="bn_1")(x)
    x = tf.keras.layers.Dropout(0.3, name="drop_1")(x)
    x = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4), name="dense_64")(x)
    x = tf.keras.layers.BatchNormalization(name="bn_2")(x)
    x = tf.keras.layers.Dropout(0.2, name="drop_2")(x)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(x)
    probs = tf.keras.layers.Softmax(name="safety_probabilities")(logits)
    return tf.keras.Model(inputs=inputs, outputs=probs, name="mlp_baseline_m0")


def build_m1_model(feature_dim: int = 2048, num_classes: int = 3) -> tf.keras.Model:
    """Regularized MLP with weight decay and dropout 0.3 on both dense layers."""
    inputs = tf.keras.Input(shape=(feature_dim,), name="feature_input")
    x = tf.keras.layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-3), name="dense_256")(inputs)
    x = tf.keras.layers.BatchNormalization(name="bn_1")(x)
    x = tf.keras.layers.Dropout(0.3, name="drop_1")(x)
    x = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-3), name="dense_64")(x)
    x = tf.keras.layers.BatchNormalization(name="bn_2")(x)
    x = tf.keras.layers.Dropout(0.3, name="drop_2")(x)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(x)
    probs = tf.keras.layers.Softmax(name="safety_probabilities")(logits)
    return tf.keras.Model(inputs=inputs, outputs=probs, name="mlp_regularized_m1")


class MacroF1FarEarlyStopping(tf.keras.callbacks.Callback):
    """Early stopping on validation macro-F1 minus Normal FAR penalty."""

    def __init__(self, val_x: np.ndarray, val_y: np.ndarray, patience: int = 8, penalty_factor: float = 0.5):
        super().__init__()
        self.val_x = val_x
        self.val_y = val_y
        self.patience = patience
        self.penalty_factor = penalty_factor
        self.best_score = -float("inf")
        self.best_weights = None
        self.wait = 0

    def on_epoch_end(self, epoch, logs=None):
        probs = self.model.predict(self.val_x, batch_size=512, verbose=0)
        preds = np.argmax(probs, axis=1)
        macro_f1 = float(f1_score(self.val_y, preds, average="macro", zero_division=0))
        normal = (self.val_y == 2)
        far = float(np.mean(preds[normal] != 2)) if np.any(normal) else 0.0
        score = macro_f1 - self.penalty_factor * far

        if score > self.best_score:
            self.best_score = score
            self.best_weights = self.model.get_weights()
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)


# -----------------------------------------------------------------------------
# Data Loading & Verification
# -----------------------------------------------------------------------------

def load_verified_data(
    cached_dir: Path,
    splits_file: Path,
    audit_file: Path,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Load cached embeddings and join with splits.csv, asserting alignment and applying exclusions."""
    splits_df = pd.read_csv(splits_file)
    audit_df = pd.read_csv(audit_file)
    excluded = set(audit_df.loc[audit_df["exclude_for_verified_eval"].astype(bool), "filepath"].astype(str))

    folds: dict[int, dict[str, Any]] = {}
    total_retained = 0
    total_excluded = 0

    for fold in range(5):
        npz_path = cached_dir / f"fold_{fold}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing cached fold file: {npz_path}")

        data = np.load(npz_path, allow_pickle=True)
        f_df = splits_df[splits_df["fold"].astype(str) == str(fold)].copy()

        npz_paths = [str(p).replace("\\", "/") for p in data["filepaths"]]
        csv_paths = [str(p).replace("\\", "/") for p in f_df["filepath"]]
        assert npz_paths == csv_paths, f"Filepath mismatch in fold {fold}"

        mapped_csv_labels = f_df["label"].map(LABEL_MAP).values
        assert np.array_equal(mapped_csv_labels, data["labels"]), f"Label mismatch in fold {fold}"

        keep = np.array([p not in excluded for p in data["filepaths"]], dtype=bool)
        total_retained += int(np.sum(keep))
        total_excluded += int(np.sum(~keep))

        features = np.concatenate([data["mean_embeddings"], data["max_embeddings"]], axis=1)[keep].astype(np.float32)
        labels = data["labels"].astype(np.int32)[keep]
        sources = f_df["source_dataset"].values[keep]
        group_ids = f_df["group_id"].values[keep]
        paths = np.array(npz_paths)[keep]

        folds[fold] = {
            "features": features,
            "labels": labels,
            "sources": sources,
            "group_ids": group_ids,
            "filepaths": paths,
        }

    assert total_excluded == 340, f"Expected 340 quarantined clips excluded, got {total_excluded}"
    assert total_retained == 21889, f"Expected 21,889 retained clips across 5 folds, got {total_retained}"

    # Load OOD set
    ood_npz_path = cached_dir / "fold_ood.npz"
    if not ood_npz_path.exists():
        raise FileNotFoundError(f"Missing cached OOD file: {ood_npz_path}")

    ood_data = np.load(ood_npz_path, allow_pickle=True)
    ood_df = splits_df[splits_df["fold"].astype(str) == "ood"].copy()
    npz_ood_paths = [str(p).replace("\\", "/") for p in ood_data["filepaths"]]
    csv_ood_paths = [str(p).replace("\\", "/") for p in ood_df["filepath"]]
    assert npz_ood_paths == csv_ood_paths, "OOD filepath mismatch"
    mapped_ood_labels = ood_df["label"].map(LABEL_MAP).values
    assert np.array_equal(mapped_ood_labels, ood_data["labels"]), "OOD label mismatch"

    ood_features = np.concatenate([ood_data["mean_embeddings"], ood_data["max_embeddings"]], axis=1).astype(np.float32)
    ood_labels = ood_data["labels"].astype(np.int32)
    ood_sources = ood_df["source_dataset"].values

    ood = {
        "features": ood_features,
        "labels": ood_labels,
        "sources": ood_sources,
        "filepaths": np.array(npz_ood_paths),
    }

    return folds, ood


# -----------------------------------------------------------------------------
# Experiment Runner Engine
# -----------------------------------------------------------------------------

def evaluate_predictions(
    pooled_targets: np.ndarray,
    pooled_preds: np.ndarray,
    pooled_sources: np.ndarray,
    fold_macro_f1s: list[float],
    far_records: list[dict[str, Any]],
    ood_mean_probs: np.ndarray,
    ood_labels: np.ndarray,
    runtime_s: float,
    exp_code: str,
    exp_name: str,
) -> dict[str, Any]:
    """Calculate all standard and operating point metrics for one experiment."""
    macro_mean = float(np.mean(fold_macro_f1s))
    macro_std = float(np.std(fold_macro_f1s))
    pooled_macro = float(f1_score(pooled_targets, pooled_preds, average="macro"))

    report = classification_report(
        pooled_targets, pooled_preds, target_names=["Distress", "Aggression", "Normal"],
        output_dict=True, zero_division=0,
    )

    # Operating points
    d_rec_5 = float(np.mean([r["far_0.05"]["distress_recall"] for r in far_records]))
    d_far_5 = float(np.mean([r["far_0.05"]["normal_far"] for r in far_records]))
    d_prec_5 = float(np.mean([r["far_0.05"]["distress_precision"] for r in far_records]))

    d_rec_10 = float(np.mean([r["far_0.10"]["distress_recall"] for r in far_records]))
    d_far_10 = float(np.mean([r["far_0.10"]["normal_far"] for r in far_records]))
    d_prec_10 = float(np.mean([r["far_0.10"]["distress_precision"] for r in far_records]))

    # Per-source Distress recall (on test predictions where true label is Distress)
    per_source_distress: dict[str, float] = {}
    for src_key, src_label in SOURCES_FOR_DISTRESS_RECALL:
        mask = (pooled_sources == src_key) & (pooled_targets == 0)
        if np.sum(mask) > 0:
            rec = float(np.mean(pooled_preds[mask] == 0))
        else:
            rec = 0.0
        per_source_distress[src_key] = rec

    # OOD metrics
    ood_preds = np.argmax(ood_mean_probs, axis=1)
    ood_acc = float(np.mean(ood_preds == ood_labels))
    agg_mask = ood_labels == 1
    norm_mask = ood_labels == 2
    ood_agg_rec = float(np.mean(ood_preds[agg_mask] == 1)) if np.any(agg_mask) else 0.0
    ood_norm_rec = float(np.mean(ood_preds[norm_mask] == 2)) if np.any(norm_mask) else 0.0

    return {
        "experiment": exp_code,
        "description": exp_name,
        "runtime_s": round(runtime_s, 2),
        "macro_f1_mean": round(macro_mean * 100, 2),
        "macro_f1_std": round(macro_std * 100, 2),
        "pooled_macro_f1": round(pooled_macro * 100, 2),
        "raw_pooled_macro_f1": pooled_macro,
        "distress_precision": round(report["Distress"]["precision"] * 100, 2),
        "distress_recall": round(report["Distress"]["recall"] * 100, 2),
        "distress_f1": round(report["Distress"]["f1-score"] * 100, 2),
        "aggression_precision": round(report["Aggression"]["precision"] * 100, 2),
        "aggression_recall": round(report["Aggression"]["recall"] * 100, 2),
        "aggression_f1": round(report["Aggression"]["f1-score"] * 100, 2),
        "normal_precision": round(report["Normal"]["precision"] * 100, 2),
        "normal_recall": round(report["Normal"]["recall"] * 100, 2),
        "normal_f1": round(report["Normal"]["f1-score"] * 100, 2),
        "distress_recall_at_5pct_far": round(d_rec_5 * 100, 2),
        "normal_far_at_5pct_target": round(d_far_5 * 100, 2),
        "distress_precision_at_5pct_far": round(d_prec_5 * 100, 2),
        "distress_recall_at_10pct_far": round(d_rec_10 * 100, 2),
        "normal_far_at_10pct_target": round(d_far_10 * 100, 2),
        "distress_precision_at_10pct_far": round(d_prec_10 * 100, 2),
        "distress_recall_urduser": round(per_source_distress["urduser"] * 100, 2),
        "distress_recall_urduspeech": round(per_source_distress["urduspeech"] * 100, 2),
        "distress_recall_audioset": round(per_source_distress["audioset_scream"] * 100, 2),
        "distress_recall_semour": round(per_source_distress["semour"] * 100, 2),
        "distress_recall_cremad": round(per_source_distress["cremad"] * 100, 2),
        "distress_recall_ravdess": round(per_source_distress["ravdess"] * 100, 2),
        "ood_accuracy": round(ood_acc * 100, 2),
        "ood_aggression_recall": round(ood_agg_rec * 100, 2),
        "ood_normal_recall": round(ood_norm_rec * 100, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="SheAlert Head Experiments Runner.")
    parser.add_argument("--splits-file", type=Path, default=PIPELINE_ROOT / "output" / "splits.csv")
    parser.add_argument("--cached-dir", type=Path, default=PIPELINE_ROOT / "output" / "cached_embeddings" / "center_3s")
    parser.add_argument("--audit-csv", type=Path, default=PIPELINE_ROOT / "output" / "label_assignment_audit.csv")
    parser.add_argument("--output-dir", type=Path, default=PIPELINE_ROOT / "output" / "head_experiments")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("SHEALERT HEAD EXPERIMENTS BENCHMARK ENGINE")
    print(f"Splits File: {args.splits_file}")
    print(f"Cached Dir : {args.cached_dir}")
    print(f"Audit CSV  : {args.audit_csv}")
    print(f"Output Dir : {args.output_dir}")
    print("=" * 80)

    # 1. Load Data
    folds, ood = load_verified_data(args.cached_dir, args.splits_file, args.audit_csv)
    print(f"[Data] Loaded 5 folds (21,889 verified clips, 340 quarantined excluded)")
    print(f"[Data] Loaded OOD set ({len(ood['labels'])} RealWorld-Urdu clips)")

    # Construct nested splits partition template from splits
    df_splits = pd.read_csv(args.splits_file)
    df_splits = df_splits[df_splits["fold"].astype(str) != "ood"].copy()
    audit_df = pd.read_csv(args.audit_csv)
    excluded = set(audit_df.loc[audit_df["exclude_for_verified_eval"].astype(bool), "filepath"].astype(str))
    df_splits = df_splits[~df_splits["filepath"].isin(excluded)].copy()

    rotations = list(nested_splits(df_splits))
    assert len(rotations) == 5, f"Expected 5 rotations, got {len(rotations)}"

    results: list[dict[str, Any]] = []

    # Storage for calibrated predictions needed by Ensembles (E1, E2, E3)
    r0_test_calibrated_probs: dict[tuple[int, int], np.ndarray] = {}
    r0_val_calibrated_probs: dict[tuple[int, int], np.ndarray] = {}
    r0_ood_calibrated_probs: dict[tuple[int, int], np.ndarray] = {}

    l1_test_calibrated_probs: dict[tuple[int, int], np.ndarray] = {}
    l1_val_calibrated_probs: dict[tuple[int, int], np.ndarray] = {}
    l1_ood_calibrated_probs: dict[tuple[int, int], np.ndarray] = {}

    m0_test_calibrated_probs: dict[tuple[int, int], np.ndarray] = {}
    m0_val_calibrated_probs: dict[tuple[int, int], np.ndarray] = {}
    m0_ood_calibrated_probs: dict[tuple[int, int], np.ndarray] = {}

    m1_test_calibrated_probs: dict[tuple[int, int], np.ndarray] = {}
    m1_val_calibrated_probs: dict[tuple[int, int], np.ndarray] = {}
    m1_ood_calibrated_probs: dict[tuple[int, int], np.ndarray] = {}

    # Common storage for ground truths
    ground_truth_test: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for seed in SEEDS:
        for rot in rotations:
            test_fold = int(rot["test_fold"])
            val_fold = int(rot["val_fold"])
            key = (seed, test_fold)
            ground_truth_test[key] = {
                "test_y": folds[test_fold]["labels"],
                "test_src": folds[test_fold]["sources"],
                "val_y": folds[val_fold]["labels"],
            }

    # =========================================================================
    # EXPERIMENT R0: Ridge alpha chosen from [0.1, 1.0, 10.0] (Baseline)
    # MUST reproduce pooled macro-F1 0.73298
    # =========================================================================
    print("\n" + "=" * 80)
    print("RUNNING EXPERIMENT R0: Ridge Classifier (alpha in [0.1, 1.0, 10.0])")
    print("=" * 80)
    t0 = time.time()
    r0_pooled_targets, r0_pooled_preds, r0_pooled_sources = [], [], []
    r0_fold_f1s = []
    r0_far_records = []
    r0_ood_probs_list = []

    for seed in SEEDS:
        for rot in rotations:
            test_fold = int(rot["test_fold"])
            val_fold = int(rot["val_fold"])
            train_folds = rot["train_folds"]

            train_x = np.concatenate([folds[f]["features"] for f in train_folds])
            train_y = np.concatenate([folds[f]["labels"] for f in train_folds])
            val_x = folds[val_fold]["features"]
            val_y = folds[val_fold]["labels"]
            test_x = folds[test_fold]["features"]
            test_y = folds[test_fold]["labels"]
            test_src = folds[test_fold]["sources"]

            scaler = StandardScaler()
            train_x_s = scaler.fit_transform(train_x)
            val_x_s = scaler.transform(val_x)
            test_x_s = scaler.transform(test_x)
            ood_x_s = scaler.transform(ood["features"])

            best_model = None
            best_score = -1.0
            for alpha in (0.1, 1.0, 10.0):
                clf = RidgeClassifier(alpha=alpha)
                clf.fit(train_x_s, train_y)
                val_pred = clf.predict(val_x_s)
                score = float(f1_score(val_y, val_pred, average="macro"))
                if score > best_score:
                    best_score = score
                    best_model = clf

            test_pred = best_model.predict(test_x_s)
            fold_f1 = float(f1_score(test_y, test_pred, average="macro"))
            r0_fold_f1s.append(fold_f1)
            print(f"  [R0] Seed {seed}, Fold {test_fold}: Test Macro-F1 = {fold_f1*100:.2f}%")

            r0_pooled_targets.extend(test_y.tolist())
            r0_pooled_preds.extend(test_pred.tolist())
            r0_pooled_sources.extend(test_src.tolist())

            # Logits & Calibration
            val_logits = best_model.decision_function(val_x_s)
            test_logits = best_model.decision_function(test_x_s)
            ood_logits = best_model.decision_function(ood_x_s)

            temp = fit_temperature(val_logits, val_y)
            val_probs = softmax(val_logits / temp)
            test_probs = softmax(test_logits / temp)
            ood_probs = softmax(ood_logits / temp)

            r0_ood_probs_list.append(ood_probs)
            key = (seed, test_fold)
            r0_val_calibrated_probs[key] = val_probs
            r0_test_calibrated_probs[key] = test_probs
            r0_ood_calibrated_probs[key] = ood_probs

            # Operating points
            th_5, _ = threshold_at_far(val_probs[:, 0], val_y, 0.05)
            alerts_5 = test_probs[:, 0] >= th_5
            rec_5 = float(np.mean(alerts_5[test_y == 0])) if np.any(test_y == 0) else 0.0
            far_5 = float(np.mean(alerts_5[test_y == 2])) if np.any(test_y == 2) else 0.0
            prec_5 = float(np.sum(alerts_5 & (test_y == 0)) / max(np.sum(alerts_5), 1))

            th_10, _ = threshold_at_far(val_probs[:, 0], val_y, 0.10)
            alerts_10 = test_probs[:, 0] >= th_10
            rec_10 = float(np.mean(alerts_10[test_y == 0])) if np.any(test_y == 0) else 0.0
            far_10 = float(np.mean(alerts_10[test_y == 2])) if np.any(test_y == 2) else 0.0
            prec_10 = float(np.sum(alerts_10 & (test_y == 0)) / max(np.sum(alerts_10), 1))

            r0_far_records.append({
                "far_0.05": {"distress_recall": rec_5, "normal_far": far_5, "distress_precision": prec_5},
                "far_0.10": {"distress_recall": rec_10, "normal_far": far_10, "distress_precision": prec_10},
            })

    r0_runtime = time.time() - t0
    r0_ood_mean_probs = np.mean(r0_ood_probs_list, axis=0)
    r0_eval = evaluate_predictions(
        np.array(r0_pooled_targets), np.array(r0_pooled_preds), np.array(r0_pooled_sources),
        r0_fold_f1s, r0_far_records, r0_ood_mean_probs, ood["labels"], r0_runtime,
        "R0", "Ridge baseline (alpha in [0.1, 1, 10])",
    )
    results.append(r0_eval)

    print(f"R0 Runtime: {r0_runtime:.2f} s")
    print(f"R0 Pooled Macro-F1: {r0_eval['raw_pooled_macro_f1']:.6f} ({r0_eval['pooled_macro_f1']}%)")
    print(f"R0 Mean Macro-F1  : {r0_eval['macro_f1_mean']}% +/- {r0_eval['macro_f1_std']}%")

    # MANDATORY ASSERTION FOR R0: MUST REPRODUCE 0.73298
    if abs(r0_eval["raw_pooled_macro_f1"] - 0.732983735) > 1e-4:
        raise ValueError(
            f"FATAL: R0 failed to reproduce verified baseline 0.73298! "
            f"Got {r0_eval['raw_pooled_macro_f1']:.7f} instead. Execution halted as instructed."
        )
    print(">> VERIFIED: R0 reproduced the exact 0.73298 macro-F1 baseline! <<")

    # =========================================================================
    # EXPERIMENT R1: Ridge with source+class balanced sample weights
    # =========================================================================
    print("\n" + "=" * 80)
    print("RUNNING EXPERIMENT R1: Ridge + Source-Class Balanced Weights")
    print("=" * 80)
    t0 = time.time()
    r1_pooled_targets, r1_pooled_preds, r1_pooled_sources = [], [], []
    r1_fold_f1s = []
    r1_far_records = []
    r1_ood_probs_list = []

    for seed in SEEDS:
        for rot in rotations:
            test_fold = int(rot["test_fold"])
            val_fold = int(rot["val_fold"])
            train_folds = rot["train_folds"]

            train_x = np.concatenate([folds[f]["features"] for f in train_folds])
            train_y = np.concatenate([folds[f]["labels"] for f in train_folds])
            train_src = np.concatenate([folds[f]["sources"] for f in train_folds])
            val_x = folds[val_fold]["features"]
            val_y = folds[val_fold]["labels"]
            test_x = folds[test_fold]["features"]
            test_y = folds[test_fold]["labels"]
            test_src = folds[test_fold]["sources"]

            sample_weights = compute_source_class_weights(train_y, train_src)

            scaler = StandardScaler()
            train_x_s = scaler.fit_transform(train_x)
            val_x_s = scaler.transform(val_x)
            test_x_s = scaler.transform(test_x)
            ood_x_s = scaler.transform(ood["features"])

            best_model = None
            best_score = -1.0
            for alpha in (0.1, 1.0, 10.0):
                clf = RidgeClassifier(alpha=alpha)
                clf.fit(train_x_s, train_y, sample_weight=sample_weights)
                val_pred = clf.predict(val_x_s)
                score = float(f1_score(val_y, val_pred, average="macro"))
                if score > best_score:
                    best_score = score
                    best_model = clf

            test_pred = best_model.predict(test_x_s)
            fold_f1 = float(f1_score(test_y, test_pred, average="macro"))
            r1_fold_f1s.append(fold_f1)
            print(f"  [R1] Seed {seed}, Fold {test_fold}: Test Macro-F1 = {fold_f1*100:.2f}%")

            r1_pooled_targets.extend(test_y.tolist())
            r1_pooled_preds.extend(test_pred.tolist())
            r1_pooled_sources.extend(test_src.tolist())

            val_logits = best_model.decision_function(val_x_s)
            test_logits = best_model.decision_function(test_x_s)
            ood_logits = best_model.decision_function(ood_x_s)

            temp = fit_temperature(val_logits, val_y)
            val_probs = softmax(val_logits / temp)
            test_probs = softmax(test_logits / temp)
            ood_probs = softmax(ood_logits / temp)

            r1_ood_probs_list.append(ood_probs)

            th_5, _ = threshold_at_far(val_probs[:, 0], val_y, 0.05)
            alerts_5 = test_probs[:, 0] >= th_5
            rec_5 = float(np.mean(alerts_5[test_y == 0])) if np.any(test_y == 0) else 0.0
            far_5 = float(np.mean(alerts_5[test_y == 2])) if np.any(test_y == 2) else 0.0
            prec_5 = float(np.sum(alerts_5 & (test_y == 0)) / max(np.sum(alerts_5), 1))

            th_10, _ = threshold_at_far(val_probs[:, 0], val_y, 0.10)
            alerts_10 = test_probs[:, 0] >= th_10
            rec_10 = float(np.mean(alerts_10[test_y == 0])) if np.any(test_y == 0) else 0.0
            far_10 = float(np.mean(alerts_10[test_y == 2])) if np.any(test_y == 2) else 0.0
            prec_10 = float(np.sum(alerts_10 & (test_y == 0)) / max(np.sum(alerts_10), 1))

            r1_far_records.append({
                "far_0.05": {"distress_recall": rec_5, "normal_far": far_5, "distress_precision": prec_5},
                "far_0.10": {"distress_recall": rec_10, "normal_far": far_10, "distress_precision": prec_10},
            })

    r1_runtime = time.time() - t0
    r1_ood_mean_probs = np.mean(r1_ood_probs_list, axis=0)
    r1_eval = evaluate_predictions(
        np.array(r1_pooled_targets), np.array(r1_pooled_preds), np.array(r1_pooled_sources),
        r1_fold_f1s, r1_far_records, r1_ood_mean_probs, ood["labels"], r1_runtime,
        "R1", "Ridge + source-class balanced weights",
    )
    results.append(r1_eval)
    print(f"R1 Runtime: {r1_runtime:.2f} s | Pooled Macro-F1: {r1_eval['pooled_macro_f1']}%")

    # =========================================================================
    # EXPERIMENT L1: Logistic Regression (C grid swept on validation)
    # =========================================================================
    print("\n" + "=" * 80)
    print("RUNNING EXPERIMENT L1: Logistic Regression (C grid on validation)")
    print("=" * 80)
    t0 = time.time()
    l1_pooled_targets, l1_pooled_preds, l1_pooled_sources = [], [], []
    l1_fold_f1s = []
    l1_far_records = []
    l1_ood_probs_list = []

    for seed in SEEDS:
        for rot in rotations:
            test_fold = int(rot["test_fold"])
            val_fold = int(rot["val_fold"])
            train_folds = rot["train_folds"]

            train_x = np.concatenate([folds[f]["features"] for f in train_folds])
            train_y = np.concatenate([folds[f]["labels"] for f in train_folds])
            val_x = folds[val_fold]["features"]
            val_y = folds[val_fold]["labels"]
            test_x = folds[test_fold]["features"]
            test_y = folds[test_fold]["labels"]
            test_src = folds[test_fold]["sources"]

            scaler = StandardScaler()
            train_x_s = scaler.fit_transform(train_x)
            val_x_s = scaler.transform(val_x)
            test_x_s = scaler.transform(test_x)
            ood_x_s = scaler.transform(ood["features"])

            best_model = None
            best_score = -1.0
            for c_val in (0.01, 0.1, 1.0, 10.0):
                clf = LogisticRegression(C=c_val, max_iter=200, solver="lbfgs", random_state=seed)
                clf.fit(train_x_s, train_y)
                val_pred = clf.predict(val_x_s)
                score = float(f1_score(val_y, val_pred, average="macro"))
                if score > best_score:
                    best_score = score
                    best_model = clf

            test_pred = best_model.predict(test_x_s)
            fold_f1 = float(f1_score(test_y, test_pred, average="macro"))
            l1_fold_f1s.append(fold_f1)
            print(f"  [L1] Seed {seed}, Fold {test_fold}: Test Macro-F1 = {fold_f1*100:.2f}%")

            l1_pooled_targets.extend(test_y.tolist())
            l1_pooled_preds.extend(test_pred.tolist())
            l1_pooled_sources.extend(test_src.tolist())

            val_logits = best_model.decision_function(val_x_s)
            test_logits = best_model.decision_function(test_x_s)
            ood_logits = best_model.decision_function(ood_x_s)

            temp = fit_temperature(val_logits, val_y)
            val_probs = softmax(val_logits / temp)
            test_probs = softmax(test_logits / temp)
            ood_probs = softmax(ood_logits / temp)

            l1_ood_probs_list.append(ood_probs)
            key = (seed, test_fold)
            l1_val_calibrated_probs[key] = val_probs
            l1_test_calibrated_probs[key] = test_probs
            l1_ood_calibrated_probs[key] = ood_probs

            th_5, _ = threshold_at_far(val_probs[:, 0], val_y, 0.05)
            alerts_5 = test_probs[:, 0] >= th_5
            rec_5 = float(np.mean(alerts_5[test_y == 0])) if np.any(test_y == 0) else 0.0
            far_5 = float(np.mean(alerts_5[test_y == 2])) if np.any(test_y == 2) else 0.0
            prec_5 = float(np.sum(alerts_5 & (test_y == 0)) / max(np.sum(alerts_5), 1))

            th_10, _ = threshold_at_far(val_probs[:, 0], val_y, 0.10)
            alerts_10 = test_probs[:, 0] >= th_10
            rec_10 = float(np.mean(alerts_10[test_y == 0])) if np.any(test_y == 0) else 0.0
            far_10 = float(np.mean(alerts_10[test_y == 2])) if np.any(test_y == 2) else 0.0
            prec_10 = float(np.sum(alerts_10 & (test_y == 0)) / max(np.sum(alerts_10), 1))

            l1_far_records.append({
                "far_0.05": {"distress_recall": rec_5, "normal_far": far_5, "distress_precision": prec_5},
                "far_0.10": {"distress_recall": rec_10, "normal_far": far_10, "distress_precision": prec_10},
            })

    l1_runtime = time.time() - t0
    l1_ood_mean_probs = np.mean(l1_ood_probs_list, axis=0)
    l1_eval = evaluate_predictions(
        np.array(l1_pooled_targets), np.array(l1_pooled_preds), np.array(l1_pooled_sources),
        l1_fold_f1s, l1_far_records, l1_ood_mean_probs, ood["labels"], l1_runtime,
        "L1", "Logistic Regression (C tuned on val)",
    )
    results.append(l1_eval)
    print(f"L1 Runtime: {l1_runtime:.2f} s | Pooled Macro-F1: {l1_eval['pooled_macro_f1']}%")

    # =========================================================================
    # EXPERIMENT M0: Frozen MLP baseline (2048-256-64-3)
    # =========================================================================
    print("\n" + "=" * 80)
    print("RUNNING EXPERIMENT M0: Frozen MLP baseline (2048-256-64-3)")
    print("=" * 80)
    t0 = time.time()
    m0_pooled_targets, m0_pooled_preds, m0_pooled_sources = [], [], []
    m0_fold_f1s = []
    m0_far_records = []
    m0_ood_probs_list = []

    m0_class_weights = {0: 1.2, 1: 1.0, 2: 1.0}

    for seed in SEEDS:
        tf.keras.utils.set_random_seed(seed)
        for rot in rotations:
            test_fold = int(rot["test_fold"])
            val_fold = int(rot["val_fold"])
            train_folds = rot["train_folds"]

            train_x = np.concatenate([folds[f]["features"] for f in train_folds])
            train_y = np.concatenate([folds[f]["labels"] for f in train_folds])
            val_x = folds[val_fold]["features"]
            val_y = folds[val_fold]["labels"]
            test_x = folds[test_fold]["features"]
            test_y = folds[test_fold]["labels"]
            test_src = folds[test_fold]["sources"]

            scaler = StandardScaler()
            train_x_s = scaler.fit_transform(train_x)
            val_x_s = scaler.transform(val_x)
            test_x_s = scaler.transform(test_x)
            ood_x_s = scaler.transform(ood["features"])

            model = build_m0_model(feature_dim=train_x_s.shape[1], num_classes=3)
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                metrics=["accuracy"],
            )

            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=8,
                    restore_best_weights=True,
                    verbose=0,
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=3,
                    min_lr=1e-6,
                    verbose=0,
                ),
            ]

            model.fit(
                train_x_s,
                train_y,
                validation_data=(val_x_s, val_y),
                epochs=40,
                batch_size=64,
                class_weight=m0_class_weights,
                callbacks=callbacks,
                verbose=0,
            )

            logits_extractor = tf.keras.Model(inputs=model.inputs, outputs=model.get_layer("logits").output)
            test_probs_raw = model.predict(test_x_s, batch_size=256, verbose=0)
            test_logits = logits_extractor.predict(test_x_s, batch_size=256, verbose=0)
            val_probs_raw = model.predict(val_x_s, batch_size=256, verbose=0)
            val_logits = logits_extractor.predict(val_x_s, batch_size=256, verbose=0)
            ood_probs_raw = model.predict(ood_x_s, batch_size=256, verbose=0)
            ood_logits = logits_extractor.predict(ood_x_s, batch_size=256, verbose=0)

            test_pred = np.argmax(test_probs_raw, axis=1)
            fold_f1 = float(f1_score(test_y, test_pred, average="macro"))
            m0_fold_f1s.append(fold_f1)
            print(f"  [M0] Seed {seed}, Fold {test_fold}: Test Macro-F1 = {fold_f1*100:.2f}%")

            m0_pooled_targets.extend(test_y.tolist())
            m0_pooled_preds.extend(test_pred.tolist())
            m0_pooled_sources.extend(test_src.tolist())

            temp = fit_temperature(val_logits, val_y)
            val_probs = softmax(val_logits / temp)
            test_probs = softmax(test_logits / temp)
            ood_probs = softmax(ood_logits / temp)

            m0_ood_probs_list.append(ood_probs)
            key = (seed, test_fold)
            m0_val_calibrated_probs[key] = val_probs
            m0_test_calibrated_probs[key] = test_probs
            m0_ood_calibrated_probs[key] = ood_probs

            th_5, _ = threshold_at_far(val_probs[:, 0], val_y, 0.05)
            alerts_5 = test_probs[:, 0] >= th_5
            rec_5 = float(np.mean(alerts_5[test_y == 0])) if np.any(test_y == 0) else 0.0
            far_5 = float(np.mean(alerts_5[test_y == 2])) if np.any(test_y == 2) else 0.0
            prec_5 = float(np.sum(alerts_5 & (test_y == 0)) / max(np.sum(alerts_5), 1))

            th_10, _ = threshold_at_far(val_probs[:, 0], val_y, 0.10)
            alerts_10 = test_probs[:, 0] >= th_10
            rec_10 = float(np.mean(alerts_10[test_y == 0])) if np.any(test_y == 0) else 0.0
            far_10 = float(np.mean(alerts_10[test_y == 2])) if np.any(test_y == 2) else 0.0
            prec_10 = float(np.sum(alerts_10 & (test_y == 0)) / max(np.sum(alerts_10), 1))

            m0_far_records.append({
                "far_0.05": {"distress_recall": rec_5, "normal_far": far_5, "distress_precision": prec_5},
                "far_0.10": {"distress_recall": rec_10, "normal_far": far_10, "distress_precision": prec_10},
            })

    m0_runtime = time.time() - t0
    m0_ood_mean_probs = np.mean(m0_ood_probs_list, axis=0)
    m0_eval = evaluate_predictions(
        np.array(m0_pooled_targets), np.array(m0_pooled_preds), np.array(m0_pooled_sources),
        m0_fold_f1s, m0_far_records, m0_ood_mean_probs, ood["labels"], m0_runtime,
        "M0", "Frozen MLP (2048-256-64-3) baseline",
    )
    results.append(m0_eval)
    print(f"M0 Runtime: {m0_runtime:.2f} s | Pooled Macro-F1: {m0_eval['pooled_macro_f1']}%")

    # =========================================================================
    # EXPERIMENT M1: Regularized MLP with source+class weights & FAR penalty
    # =========================================================================
    print("\n" + "=" * 80)
    print("RUNNING EXPERIMENT M1: Regularized MLP + Source-Class Weights + FAR Early Stopping")
    print("=" * 80)
    t0 = time.time()
    m1_pooled_targets, m1_pooled_preds, m1_pooled_sources = [], [], []
    m1_fold_f1s = []
    m1_far_records = []
    m1_ood_probs_list = []

    for seed in SEEDS:
        tf.keras.utils.set_random_seed(seed)
        for rot in rotations:
            test_fold = int(rot["test_fold"])
            val_fold = int(rot["val_fold"])
            train_folds = rot["train_folds"]

            train_x = np.concatenate([folds[f]["features"] for f in train_folds])
            train_y = np.concatenate([folds[f]["labels"] for f in train_folds])
            train_src = np.concatenate([folds[f]["sources"] for f in train_folds])
            val_x = folds[val_fold]["features"]
            val_y = folds[val_fold]["labels"]
            test_x = folds[test_fold]["features"]
            test_y = folds[test_fold]["labels"]
            test_src = folds[test_fold]["sources"]

            sample_weights = compute_source_class_weights(train_y, train_src)

            scaler = StandardScaler()
            train_x_s = scaler.fit_transform(train_x)
            val_x_s = scaler.transform(val_x)
            test_x_s = scaler.transform(test_x)
            ood_x_s = scaler.transform(ood["features"])

            model = build_m1_model(feature_dim=train_x_s.shape[1], num_classes=3)
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                metrics=["accuracy"],
            )

            callbacks = [
                MacroF1FarEarlyStopping(val_x_s, val_y, patience=8, penalty_factor=0.5),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=3,
                    min_lr=1e-6,
                    verbose=0,
                ),
            ]

            model.fit(
                train_x_s,
                train_y,
                sample_weight=sample_weights,
                validation_data=(val_x_s, val_y),
                epochs=40,
                batch_size=64,
                callbacks=callbacks,
                verbose=0,
            )

            logits_extractor = tf.keras.Model(inputs=model.inputs, outputs=model.get_layer("logits").output)
            test_probs_raw = model.predict(test_x_s, batch_size=256, verbose=0)
            test_logits = logits_extractor.predict(test_x_s, batch_size=256, verbose=0)
            val_probs_raw = model.predict(val_x_s, batch_size=256, verbose=0)
            val_logits = logits_extractor.predict(val_x_s, batch_size=256, verbose=0)
            ood_probs_raw = model.predict(ood_x_s, batch_size=256, verbose=0)
            ood_logits = logits_extractor.predict(ood_x_s, batch_size=256, verbose=0)

            test_pred = np.argmax(test_probs_raw, axis=1)
            fold_f1 = float(f1_score(test_y, test_pred, average="macro"))
            m1_fold_f1s.append(fold_f1)
            print(f"  [M1] Seed {seed}, Fold {test_fold}: Test Macro-F1 = {fold_f1*100:.2f}%")

            m1_pooled_targets.extend(test_y.tolist())
            m1_pooled_preds.extend(test_pred.tolist())
            m1_pooled_sources.extend(test_src.tolist())

            temp = fit_temperature(val_logits, val_y)
            val_probs = softmax(val_logits / temp)
            test_probs = softmax(test_logits / temp)
            ood_probs = softmax(ood_logits / temp)

            m1_ood_probs_list.append(ood_probs)
            key = (seed, test_fold)
            m1_val_calibrated_probs[key] = val_probs
            m1_test_calibrated_probs[key] = test_probs
            m1_ood_calibrated_probs[key] = ood_probs

            th_5, _ = threshold_at_far(val_probs[:, 0], val_y, 0.05)
            alerts_5 = test_probs[:, 0] >= th_5
            rec_5 = float(np.mean(alerts_5[test_y == 0])) if np.any(test_y == 0) else 0.0
            far_5 = float(np.mean(alerts_5[test_y == 2])) if np.any(test_y == 2) else 0.0
            prec_5 = float(np.sum(alerts_5 & (test_y == 0)) / max(np.sum(alerts_5), 1))

            th_10, _ = threshold_at_far(val_probs[:, 0], val_y, 0.10)
            alerts_10 = test_probs[:, 0] >= th_10
            rec_10 = float(np.mean(alerts_10[test_y == 0])) if np.any(test_y == 0) else 0.0
            far_10 = float(np.mean(alerts_10[test_y == 2])) if np.any(test_y == 2) else 0.0
            prec_10 = float(np.sum(alerts_10 & (test_y == 0)) / max(np.sum(alerts_10), 1))

            m1_far_records.append({
                "far_0.05": {"distress_recall": rec_5, "normal_far": far_5, "distress_precision": prec_5},
                "far_0.10": {"distress_recall": rec_10, "normal_far": far_10, "distress_precision": prec_10},
            })

    m1_runtime = time.time() - t0
    m1_ood_mean_probs = np.mean(m1_ood_probs_list, axis=0)
    m1_eval = evaluate_predictions(
        np.array(m1_pooled_targets), np.array(m1_pooled_preds), np.array(m1_pooled_sources),
        m1_fold_f1s, m1_far_records, m1_ood_mean_probs, ood["labels"], m1_runtime,
        "M1", "MLP + source-class weights + dropout 0.3 + FAR penalty",
    )
    results.append(m1_eval)
    print(f"M1 Runtime: {m1_runtime:.2f} s | Pooled Macro-F1: {m1_eval['pooled_macro_f1']}%")

    # =========================================================================
    # EXPERIMENT E1: Calibrated Ensemble (Ridge R0 + MLP M1)
    # =========================================================================
    print("\n" + "=" * 80)
    print("RUNNING EXPERIMENT E1: Ensemble (Calibrated Ridge R0 + Calibrated M1)")
    print("=" * 80)
    t0 = time.time()
    e1_pooled_targets, e1_pooled_preds, e1_pooled_sources = [], [], []
    e1_fold_f1s = []
    e1_far_records = []
    e1_ood_probs_list = []

    for seed in SEEDS:
        for rot in rotations:
            test_fold = int(rot["test_fold"])
            val_fold = int(rot["val_fold"])
            key = (seed, test_fold)

            test_y = ground_truth_test[key]["test_y"]
            test_src = ground_truth_test[key]["test_src"]
            val_y = ground_truth_test[key]["val_y"]

            val_probs_ridge = r0_val_calibrated_probs[key]
            test_probs_ridge = r0_test_calibrated_probs[key]
            ood_probs_ridge = r0_ood_calibrated_probs[key]

            val_probs_m1 = m1_val_calibrated_probs[key]
            test_probs_m1 = m1_test_calibrated_probs[key]
            ood_probs_m1 = m1_ood_calibrated_probs[key]

            # Probabilities ensemble (arithmetic mean of calibrated probabilities)
            val_probs = 0.5 * val_probs_ridge + 0.5 * val_probs_m1
            test_probs = 0.5 * test_probs_ridge + 0.5 * test_probs_m1
            ood_probs = 0.5 * ood_probs_ridge + 0.5 * ood_probs_m1

            test_pred = np.argmax(test_probs, axis=1)
            fold_f1 = float(f1_score(test_y, test_pred, average="macro"))
            e1_fold_f1s.append(fold_f1)

            e1_pooled_targets.extend(test_y.tolist())
            e1_pooled_preds.extend(test_pred.tolist())
            e1_pooled_sources.extend(test_src.tolist())
            e1_ood_probs_list.append(ood_probs)

            # Matched FAR operating points fit on ensemble validation probabilities
            th_5, _ = threshold_at_far(val_probs[:, 0], val_y, 0.05)
            alerts_5 = test_probs[:, 0] >= th_5
            rec_5 = float(np.mean(alerts_5[test_y == 0])) if np.any(test_y == 0) else 0.0
            far_5 = float(np.mean(alerts_5[test_y == 2])) if np.any(test_y == 2) else 0.0
            prec_5 = float(np.sum(alerts_5 & (test_y == 0)) / max(np.sum(alerts_5), 1))

            th_10, _ = threshold_at_far(val_probs[:, 0], val_y, 0.10)
            alerts_10 = test_probs[:, 0] >= th_10
            rec_10 = float(np.mean(alerts_10[test_y == 0])) if np.any(test_y == 0) else 0.0
            far_10 = float(np.mean(alerts_10[test_y == 2])) if np.any(test_y == 2) else 0.0
            prec_10 = float(np.sum(alerts_10 & (test_y == 0)) / max(np.sum(alerts_10), 1))

            e1_far_records.append({
                "far_0.05": {"distress_recall": rec_5, "normal_far": far_5, "distress_precision": prec_5},
                "far_0.10": {"distress_recall": rec_10, "normal_far": far_10, "distress_precision": prec_10},
            })

    e1_runtime = time.time() - t0
    e1_ood_mean_probs = np.mean(e1_ood_probs_list, axis=0)
    e1_eval = evaluate_predictions(
        np.array(e1_pooled_targets), np.array(e1_pooled_preds), np.array(e1_pooled_sources),
        e1_fold_f1s, e1_far_records, e1_ood_mean_probs, ood["labels"], e1_runtime,
        "E1", "Calibrated Ensemble (Ridge R0 + MLP M1)",
    )
    results.append(e1_eval)
    print(f"E1 Runtime: {e1_runtime:.2f} s | Pooled Macro-F1: {e1_eval['pooled_macro_f1']}%")

    # =========================================================================
    # EXPERIMENT E2: Calibrated Ensemble (Ridge R0 + MLP M0)
    # =========================================================================
    print("\n" + "=" * 80)
    print("RUNNING EXPERIMENT E2: Ensemble (Calibrated Ridge R0 + Calibrated MLP M0)")
    print("=" * 80)
    t0 = time.time()
    e2_pooled_targets, e2_pooled_preds, e2_pooled_sources = [], [], []
    e2_fold_f1s = []
    e2_far_records = []
    e2_ood_probs_list = []

    for seed in SEEDS:
        for rot in rotations:
            test_fold = int(rot["test_fold"])
            val_fold = int(rot["val_fold"])
            key = (seed, test_fold)

            test_y = ground_truth_test[key]["test_y"]
            test_src = ground_truth_test[key]["test_src"]
            val_y = ground_truth_test[key]["val_y"]

            val_probs_ridge = r0_val_calibrated_probs[key]
            test_probs_ridge = r0_test_calibrated_probs[key]
            ood_probs_ridge = r0_ood_calibrated_probs[key]

            val_probs_m0 = m0_val_calibrated_probs[key]
            test_probs_m0 = m0_test_calibrated_probs[key]
            ood_probs_m0 = m0_ood_calibrated_probs[key]

            val_probs = 0.5 * val_probs_ridge + 0.5 * val_probs_m0
            test_probs = 0.5 * test_probs_ridge + 0.5 * test_probs_m0
            ood_probs = 0.5 * ood_probs_ridge + 0.5 * ood_probs_m0

            test_pred = np.argmax(test_probs, axis=1)
            fold_f1 = float(f1_score(test_y, test_pred, average="macro"))
            e2_fold_f1s.append(fold_f1)

            e2_pooled_targets.extend(test_y.tolist())
            e2_pooled_preds.extend(test_pred.tolist())
            e2_pooled_sources.extend(test_src.tolist())
            e2_ood_probs_list.append(ood_probs)

            th_5, _ = threshold_at_far(val_probs[:, 0], val_y, 0.05)
            alerts_5 = test_probs[:, 0] >= th_5
            rec_5 = float(np.mean(alerts_5[test_y == 0])) if np.any(test_y == 0) else 0.0
            far_5 = float(np.mean(alerts_5[test_y == 2])) if np.any(test_y == 2) else 0.0
            prec_5 = float(np.sum(alerts_5 & (test_y == 0)) / max(np.sum(alerts_5), 1))

            th_10, _ = threshold_at_far(val_probs[:, 0], val_y, 0.10)
            alerts_10 = test_probs[:, 0] >= th_10
            rec_10 = float(np.mean(alerts_10[test_y == 0])) if np.any(test_y == 0) else 0.0
            far_10 = float(np.mean(alerts_10[test_y == 2])) if np.any(test_y == 2) else 0.0
            prec_10 = float(np.sum(alerts_10 & (test_y == 0)) / max(np.sum(alerts_10), 1))

            e2_far_records.append({
                "far_0.05": {"distress_recall": rec_5, "normal_far": far_5, "distress_precision": prec_5},
                "far_0.10": {"distress_recall": rec_10, "normal_far": far_10, "distress_precision": prec_10},
            })

    e2_runtime = time.time() - t0
    e2_ood_mean_probs = np.mean(e2_ood_probs_list, axis=0)
    e2_eval = evaluate_predictions(
        np.array(e2_pooled_targets), np.array(e2_pooled_preds), np.array(e2_pooled_sources),
        e2_fold_f1s, e2_far_records, e2_ood_mean_probs, ood["labels"], e2_runtime,
        "E2", "Calibrated Ensemble (Ridge R0 + MLP M0)",
    )
    results.append(e2_eval)
    print(f"E2 Runtime: {e2_runtime:.2f} s | Pooled Macro-F1: {e2_eval['pooled_macro_f1']}%")

    # =========================================================================
    # EXPERIMENT E3: Calibrated Ensemble (Logistic Regression L1 + MLP M0)
    # =========================================================================
    print("\n" + "=" * 80)
    print("RUNNING EXPERIMENT E3: Ensemble (Calibrated Logistic L1 + Calibrated MLP M0)")
    print("=" * 80)
    t0 = time.time()
    e3_pooled_targets, e3_pooled_preds, e3_pooled_sources = [], [], []
    e3_fold_f1s = []
    e3_far_records = []
    e3_ood_probs_list = []

    for seed in SEEDS:
        for rot in rotations:
            test_fold = int(rot["test_fold"])
            val_fold = int(rot["val_fold"])
            key = (seed, test_fold)

            test_y = ground_truth_test[key]["test_y"]
            test_src = ground_truth_test[key]["test_src"]
            val_y = ground_truth_test[key]["val_y"]

            val_probs_l1 = l1_val_calibrated_probs[key]
            test_probs_l1 = l1_test_calibrated_probs[key]
            ood_probs_l1 = l1_ood_calibrated_probs[key]

            val_probs_m0 = m0_val_calibrated_probs[key]
            test_probs_m0 = m0_test_calibrated_probs[key]
            ood_probs_m0 = m0_ood_calibrated_probs[key]

            val_probs = 0.5 * val_probs_l1 + 0.5 * val_probs_m0
            test_probs = 0.5 * test_probs_l1 + 0.5 * test_probs_m0
            ood_probs = 0.5 * ood_probs_l1 + 0.5 * ood_probs_m0

            test_pred = np.argmax(test_probs, axis=1)
            fold_f1 = float(f1_score(test_y, test_pred, average="macro"))
            e3_fold_f1s.append(fold_f1)

            e3_pooled_targets.extend(test_y.tolist())
            e3_pooled_preds.extend(test_pred.tolist())
            e3_pooled_sources.extend(test_src.tolist())
            e3_ood_probs_list.append(ood_probs)

            th_5, _ = threshold_at_far(val_probs[:, 0], val_y, 0.05)
            alerts_5 = test_probs[:, 0] >= th_5
            rec_5 = float(np.mean(alerts_5[test_y == 0])) if np.any(test_y == 0) else 0.0
            far_5 = float(np.mean(alerts_5[test_y == 2])) if np.any(test_y == 2) else 0.0
            prec_5 = float(np.sum(alerts_5 & (test_y == 0)) / max(np.sum(alerts_5), 1))

            th_10, _ = threshold_at_far(val_probs[:, 0], val_y, 0.10)
            alerts_10 = test_probs[:, 0] >= th_10
            rec_10 = float(np.mean(alerts_10[test_y == 0])) if np.any(test_y == 0) else 0.0
            far_10 = float(np.mean(alerts_10[test_y == 2])) if np.any(test_y == 2) else 0.0
            prec_10 = float(np.sum(alerts_10 & (test_y == 0)) / max(np.sum(alerts_10), 1))

            e3_far_records.append({
                "far_0.05": {"distress_recall": rec_5, "normal_far": far_5, "distress_precision": prec_5},
                "far_0.10": {"distress_recall": rec_10, "normal_far": far_10, "distress_precision": prec_10},
            })

    e3_runtime = time.time() - t0
    e3_ood_mean_probs = np.mean(e3_ood_probs_list, axis=0)
    e3_eval = evaluate_predictions(
        np.array(e3_pooled_targets), np.array(e3_pooled_preds), np.array(e3_pooled_sources),
        e3_fold_f1s, e3_far_records, e3_ood_mean_probs, ood["labels"], e3_runtime,
        "E3", "Calibrated Ensemble (Logistic L1 + MLP M0)",
    )
    results.append(e3_eval)
    print(f"E3 Runtime: {e3_runtime:.2f} s | Pooled Macro-F1: {e3_eval['pooled_macro_f1']}%")

    # =========================================================================
    # Write Output Tables (results_table.csv and results_table.md)
    # =========================================================================
    print("\n" + "=" * 80)
    print("WRITING BENCHMARK RESULTS TABLES")
    print("=" * 80)

    # Save detailed JSON
    json_path = args.output_dir / "head_experiments_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved detailed JSON: {json_path}")

    # Save calibrated probabilities for fast zero-retrain ensemble reuse
    prob_dict_save = {}
    for prefix, d in [
        ("r0_val", r0_val_calibrated_probs), ("r0_test", r0_test_calibrated_probs), ("r0_ood", r0_ood_calibrated_probs),
        ("l1_val", l1_val_calibrated_probs), ("l1_test", l1_test_calibrated_probs), ("l1_ood", l1_ood_calibrated_probs),
        ("m0_val", m0_val_calibrated_probs), ("m0_test", m0_test_calibrated_probs), ("m0_ood", m0_ood_calibrated_probs),
        ("m1_val", m1_val_calibrated_probs), ("m1_test", m1_test_calibrated_probs), ("m1_ood", m1_ood_calibrated_probs),
    ]:
        for (s, f), arr in d.items():
            prob_dict_save[f"{prefix}_{s}_{f}"] = arr
    np.savez_compressed(args.output_dir / "calibrated_probabilities.npz", **prob_dict_save)
    print(f"Saved calibrated probabilities: {args.output_dir / 'calibrated_probabilities.npz'}")

    # Build DataFrame
    df_results = pd.DataFrame(results)

    # Reorder columns logically
    cols = [
        "experiment", "description", "runtime_s",
        "macro_f1_mean", "macro_f1_std", "pooled_macro_f1",
        "distress_precision", "distress_recall", "distress_f1",
        "aggression_precision", "aggression_recall", "aggression_f1",
        "normal_precision", "normal_recall", "normal_f1",
        "distress_recall_at_5pct_far", "normal_far_at_5pct_target", "distress_precision_at_5pct_far",
        "distress_recall_at_10pct_far", "normal_far_at_10pct_target", "distress_precision_at_10pct_far",
        "distress_recall_urduser", "distress_recall_urduspeech", "distress_recall_audioset",
        "distress_recall_semour", "distress_recall_cremad", "distress_recall_ravdess",
        "ood_accuracy", "ood_aggression_recall", "ood_normal_recall",
    ]
    df_results = df_results[cols]

    csv_path = args.output_dir / "results_table.csv"
    df_results.to_csv(csv_path, index=False)
    print(f"Saved CSV: {csv_path}")

    # Markdown Table
    md_path = args.output_dir / "results_table.md"
    md_content = []
    md_content.append("# SheAlert Head Experiments Benchmark Results\n")
    md_content.append("Evaluation across 5-fold nested 3-way rotation (15 fold-seed runs per experiment) on verified 2048-d center-crop embeddings.\n")
    md_content.append("### Summary Table\n")
    md_content.append(df_results.to_markdown(index=False))
    md_content.append("\n\n### Metric Descriptions\n")
    md_content.append("- **macro_f1_mean / std**: Mean +/- Std of test Macro-F1 across the 15 fold-seed rotations.")
    md_content.append("- **pooled_macro_f1**: Macro-F1 computed on all 65,667 pooled test predictions.")
    md_content.append("- **distress_recall_at_5pct_far**: Distress Recall when threshold is chosen on validation to keep Normal FAR <= 5.0%.")
    md_content.append("- **distress_recall_at_10pct_far**: Distress Recall when threshold is chosen on validation to keep Normal FAR <= 10.0%.")
    md_content.append("- **distress_recall_<source>**: Distress Recall for specific benchmark source dataset (UrduSER, UrduSpeech, AudioSet screams, SEMOUR+, CREMA-D, RAVDESS).")
    md_content.append("- **ood_accuracy / recalls**: Out-of-Distribution performance on RealWorld-Urdu benchmark (76 field recordings).")
    md_content.append("- **runtime_s**: Total execution runtime in seconds.\n")

    md_path.write_text("\n".join(md_content), encoding="utf-8")
    print(f"Saved Markdown: {md_path}")

    print("\n" + df_results[["experiment", "description", "pooled_macro_f1", "distress_recall", "distress_recall_at_5pct_far", "distress_recall_urduspeech", "distress_recall_urduser", "ood_accuracy", "runtime_s"]].to_string(index=False))
    print("\n[Done] All experiments completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
