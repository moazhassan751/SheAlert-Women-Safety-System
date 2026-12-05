"""Train and export the validated ridge decision head over frozen YAMNet features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

PIPELINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))


def fold_scaler_ridge(scaler, classifier):
    """Fold StandardScaler + RidgeClassifier into one Dense layer: x @ kernel + bias == decision_function.

    Covered by tests/test_custom_pipeline.py::test_ridge_dense_folding_matches_decision_function.
    """
    coef = classifier.coef_.astype(np.float32)
    intercept = classifier.intercept_.astype(np.float32)
    scale = scaler.scale_.astype(np.float32)
    mean = scaler.mean_.astype(np.float32)
    kernel = (coef.T / scale[:, None]).astype(np.float32)
    bias = (intercept - (mean / scale) @ coef.T).astype(np.float32)
    return coef, intercept, mean, scale, kernel, bias


def load_verified_features(cached_dir: Path, splits: pd.DataFrame, excluded: set[str]):
    features = []
    labels = []
    for fold in range(5):
        data = np.load(cached_dir / f"fold_{fold}.npz", allow_pickle=True)
        paths = data["filepaths"].astype(str)
        keep = np.array([path not in excluded for path in paths], dtype=bool)
        fold_features = np.concatenate(
            [data["mean_embeddings"], data["max_embeddings"]], axis=1
        )[keep]
        fold_labels = data["labels"].astype(np.int32)[keep]
        features.append(fold_features)
        labels.append(fold_labels)
    X = np.concatenate(features, axis=0).astype(np.float32)
    y = np.concatenate(labels, axis=0).astype(np.int32)
    return X, y


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached-dir", type=Path, default=PIPELINE_ROOT / "output" / "cached_embeddings" / "center_3s")
    parser.add_argument("--splits-file", type=Path, default=PIPELINE_ROOT / "output" / "verified_splits.csv")
    parser.add_argument("--audit-csv", type=Path, default=PIPELINE_ROOT / "output" / "label_assignment_audit.csv")
    parser.add_argument("--output-dir", type=Path, default=PIPELINE_ROOT / "stage1_verification" / "verified_ridge")
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = pd.read_csv(args.splits_file)
    splits = splits[splits["fold"].astype(str).isin([str(i) for i in range(5)])]
    audit = pd.read_csv(args.audit_csv)
    excluded = set(audit.loc[audit["exclude_for_verified_eval"].astype(bool), "filepath"].astype(str))

    X, y = load_verified_features(args.cached_dir, splits, excluded)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    classifier = RidgeClassifier(alpha=args.alpha)
    classifier.fit(X_scaled, y)

    # Convert scaler + ridge coefficients into one deployable Keras Dense softmax head.
    coef, intercept, mean, scale, kernel, bias = fold_scaler_ridge(scaler, classifier)

    inputs = tf.keras.Input(shape=(2048,), name="embedding_input")
    logits = tf.keras.layers.Dense(
        3,
        activation="softmax",
        use_bias=True,
        kernel_initializer=tf.keras.initializers.Constant(kernel),
        bias_initializer=tf.keras.initializers.Constant(bias),
        name="ridge_probabilities",
    )(inputs)
    head = tf.keras.Model(inputs, logits, name="shealert_verified_ridge_head")
    head_path = args.output_dir / "verified_ridge_head.keras"
    head.save(str(head_path))

    ridge_path = args.output_dir / "ridge_parameters.npz"
    np.savez(
        ridge_path,
        coef=coef,
        intercept=intercept,
        mean=mean,
        scale=scale,
        kernel=kernel,
        bias=bias,
    )

    train_probs = head.predict(X, batch_size=64, verbose=0)
    train_pred = np.argmax(train_probs, axis=1)
    report = classification_report(
        y, train_pred,
        target_names=["Distress", "Aggression", "Normal"],
        output_dict=True,
        zero_division=0,
    )
    outcome = {
        "public_data_only": True,
        "verified_label_subset": True,
        "alpha": args.alpha,
        "train_rows": int(len(y)),
        "train_macro_f1": float(f1_score(y, train_pred, average="macro")),
        "train_confusion_matrix": confusion_matrix(y, train_pred, labels=[0, 1, 2]).tolist(),
        "per_class": report,
        "head_path": str(head_path),
        "ridge_parameters": str(ridge_path),
    }
    summary_path = args.output_dir / "verified_ridge_summary.json"
    summary_path.write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    print(json.dumps(outcome, indent=2))
    print(f"Saved ridge head to {head_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
