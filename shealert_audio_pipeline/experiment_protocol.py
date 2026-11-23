"""Leak-safe Stage 1 experiment protocol utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterator, Tuple

import numpy as np
import pandas as pd


SEEDS = (11, 29, 43)


def nested_splits(df: pd.DataFrame, num_folds: int = 5) -> Iterator[Dict[str, object]]:
    """Yield train/validation/test partitions for one 5-fold outer rotation.

    For outer test fold k, validation is k+1, and the remaining three folds train.
    Each group_id is unique to exactly one role.
    """
    fold_values = df["fold"].astype(str)
    for test_fold in range(num_folds):
        val_fold = (test_fold + 1) % num_folds
        train_folds = [fold for fold in range(num_folds) if fold not in (test_fold, val_fold)]
        train = df[fold_values.isin([str(fold) for fold in train_folds])].copy()
        val = df[fold_values == str(val_fold)].copy()
        test = df[fold_values == str(test_fold)].copy()

        for role, frame in (("train", train), ("val", val), ("test", test)):
            if frame.empty:
                raise ValueError(f"Empty {role} partition for outer test fold {test_fold}")

        train_groups = set(train["group_id"].astype(str))
        val_groups = set(val["group_id"].astype(str))
        test_groups = set(test["group_id"].astype(str))
        if train_groups & val_groups or train_groups & test_groups or val_groups & test_groups:
            raise ValueError("Speaker/group leakage across train, validation, and test")

        yield {
            "test_fold": test_fold,
            "val_fold": val_fold,
            "train_folds": train_folds,
            "train": train,
            "val": val,
            "test": test,
        }


def config_hash(config: Dict[str, object]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def choose_binary_threshold(probs: np.ndarray, labels: np.ndarray, target: str = "distress_recall", target_value: float = 0.80) -> float:
    """Choose a threshold using validation data only.

    The caller must never pass test probabilities or labels.
    """
    candidates = np.unique(np.clip(probs, 0.0, 1.0))
    candidates = np.concatenate(([0.0], candidates, [1.0]))
    binary = labels.astype(bool)
    best = 1.0
    best_score = -np.inf
    for threshold in candidates:
        predicted = probs >= threshold
        tp = np.sum(predicted & binary)
        fn = np.sum(~predicted & binary)
        recall = tp / max(tp + fn, 1)
        fp = np.sum(predicted & ~binary)
        tn = np.sum(~predicted & ~binary)
        far = fp / max(fp + tn, 1)
        if target == "distress_recall":
            score = recall - 0.5 * far
            if recall >= target_value:
                score += 1.0
        else:
            score = -far
        if score > best_score:
            best_score = score
            best = float(threshold)
    return best


def thresholded_class_predictions(probs: np.ndarray, distress_threshold: float) -> np.ndarray:
    """Apply a validation-selected distress threshold to multiclass probabilities."""
    predictions = np.argmax(probs, axis=1)
    distress = probs[:, 0] >= distress_threshold
    predictions[distress] = 0
    non_distress = ~distress
    if np.any(non_distress):
        predictions[non_distress] = 1 + np.argmax(probs[non_distress, 1:], axis=1)
    return predictions.astype(np.int32)


def binary_alert_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, float]:
    """Return alert recall and normal false-alarm rate at one fixed threshold."""
    labels = labels.astype(np.int32)
    alert = probs >= threshold
    distress = labels == 0
    normal = labels == 2
    return {
        "distress_recall": float(np.sum(alert & distress) / max(np.sum(distress), 1)),
        "normal_false_alarm_rate": float(np.sum(alert & normal) / max(np.sum(normal), 1)),
        "alert_rate": float(np.mean(alert)),
    }


def bootstrap_speaker_ci(values: np.ndarray, groups: np.ndarray, seed: int = 11, n_boot: int = 2000) -> Tuple[float, float]:
    """Speaker-cluster bootstrap confidence interval for a mean metric."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    group_values = np.asarray([
        np.mean(values[groups == group]) for group in unique
    ], dtype=np.float64)
    estimates = []
    for _ in range(n_boot):
        chosen = rng.integers(0, len(group_values), size=len(group_values))
        estimates.append(float(np.mean(group_values[chosen])))
    return float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))


def bootstrap_speaker_rate_ci(
    numerator: np.ndarray,
    denominator: np.ndarray,
    groups: np.ndarray,
    seed: int = 11,
    n_boot: int = 2000,
) -> Tuple[float, float]:
    """Bootstrap a rate with equal weight per speaker, ignoring empty speakers."""
    unique = np.unique(groups)
    rates = np.asarray([
        np.sum(numerator[groups == group]) / np.sum(denominator[groups == group])
        for group in unique
        if np.sum(denominator[groups == group]) > 0
    ], dtype=np.float64)
    if len(rates) == 0:
        raise ValueError("No groups contain denominator samples")
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(rates), size=(n_boot, len(rates)))
    estimates = np.mean(rates[samples], axis=1)
    return float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))
