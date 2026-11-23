"""Run honest Stage 1 E0 nested-CV baseline experiments."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score

PIPELINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))

import config
from experiment_protocol import (
    SEEDS,
    binary_alert_metrics,
    bootstrap_speaker_rate_ci,
    choose_binary_threshold,
    nested_splits,
)
from experiment_logging import ExperimentLogger


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-file", type=Path, default=config.OUTPUT_SPLITS)
    parser.add_argument("--cached-dir", type=Path, default=config.OUTPUT_DIR / "cached_embeddings")
    parser.add_argument("--window-mode", choices=["full", "center-3s"], default="center-3s")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR / "stage1_improvement")
    parser.add_argument(
        "--verified-audit-csv",
        type=Path,
        default=None,
        help="Optional per-clip label audit CSV; rows marked exclude_for_verified_eval are removed.",
    )
    return parser.parse_args()


def load_cached_fold(cached_dir: Path, fold: int, excluded_paths: set[str] | None = None):
    npz = cached_dir / f"fold_{fold}.npz"
    if not npz.exists():
        raise FileNotFoundError(npz)
    data = np.load(npz, allow_pickle=True)
    features = np.concatenate([data["mean_embeddings"], data["max_embeddings"]], axis=1).astype(np.float32)
    labels = data["labels"].astype(np.int32)
    groups = data["group_ids"].astype(str)
    filepaths = data["filepaths"].astype(str)
    if excluded_paths:
        keep = np.array([path not in excluded_paths for path in filepaths], dtype=bool)
        features = features[keep]
        labels = labels[keep]
        groups = groups[keep]
    return features, labels, groups


def build_head(feature_dim: int):
    inputs = tf.keras.Input(shape=(feature_dim,), name="feature_input")
    x = tf.keras.layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    return tf.keras.Model(inputs, tf.keras.layers.Dense(3, activation="softmax", dtype="float32")(x))


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.splits_file)
    excluded_paths: set[str] = set()
    if args.verified_audit_csv:
        audit = pd.read_csv(args.verified_audit_csv)
        excluded_paths = set(
            audit.loc[audit["exclude_for_verified_eval"].astype(bool), "filepath"].astype(str)
        )
        df = df[~df["filepath"].astype(str).isin(excluded_paths)].copy()
        print(
            f"Verified-label evaluation: excluded {len(excluded_paths)} ambiguous UrduSpeech rows "
            f"from {len(pd.read_csv(args.splits_file))} manifest rows."
        )
    df = df[df["fold"].astype(str) != "ood"].copy()

    cached_dir = args.cached_dir / "center_3s" if args.window_mode == "center-3s" else args.cached_dir
    if not cached_dir.exists():
        raise FileNotFoundError(f"Cache directory not found: {cached_dir}")

    folds = {}
    for fold in range(5):
        folds[fold] = load_cached_fold(cached_dir, fold, excluded_paths)

    pooled_targets, pooled_preds, pooled_alert_probs, pooled_alerts, pooled_groups = [], [], [], [], []
    fold_records = []
    logger = ExperimentLogger(args.output_dir)

    for seed in SEEDS:
        tf.keras.utils.set_random_seed(seed)
        np.random.seed(seed)
        for rotation in nested_splits(df):
            test_fold = int(rotation["test_fold"])
            val_fold = int(rotation["val_fold"])
            train_folds = rotation["train_folds"]

            train_x = np.concatenate([folds[f][0] for f in train_folds])
            train_y = np.concatenate([folds[f][1] for f in train_folds])
            val_x, val_y, val_groups = folds[val_fold]
            test_x, test_y, test_groups = folds[test_fold]

            model = build_head(train_x.shape[1])
            model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
            model.fit(
                train_x, train_y,
                validation_data=(val_x, val_y),
                epochs=args.epochs,
                batch_size=64,
                class_weight={0: 1.0, 1: 1.0, 2: 1.0},
                callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)],
                verbose=0,
            )

            val_probs = model.predict(val_x, batch_size=64, verbose=0)
            threshold = choose_binary_threshold(val_probs[:, 0], val_y == 0, target_value=0.80)
            test_probs = model.predict(test_x, batch_size=64, verbose=0)
            test_preds = np.argmax(test_probs, axis=1)
            alert_metrics = binary_alert_metrics(test_y, test_probs[:, 0], threshold)
            test_alerts = test_probs[:, 0] >= threshold
            speaker_distress_values = test_y == 0
            speaker_normal_values = test_y == 2

            report = classification_report(test_y, test_preds, target_names=["Distress", "Aggression", "Normal"], output_dict=True, zero_division=0)
            cm = confusion_matrix(test_y, test_preds, labels=[0, 1, 2]).tolist()
            record = {
                "seed": seed,
                "test_fold": test_fold,
                "val_fold": val_fold,
                "distress_threshold_from_val": threshold,
                "macro_f1": float(f1_score(test_y, test_preds, average="macro")),
                "per_class": report,
                "confusion_matrix": cm,
                "alert_metrics": alert_metrics,
                "speaker_bootstrap_ci": {
                    "distress_recall": bootstrap_speaker_rate_ci(
                        (test_alerts & speaker_distress_values).astype(float),
                        speaker_distress_values.astype(float),
                        test_groups,
                        seed=seed,
                    ) if np.any(speaker_distress_values) else None,
                    "normal_false_alarm_rate": bootstrap_speaker_rate_ci(
                        (test_alerts & speaker_normal_values).astype(float),
                        speaker_normal_values.astype(float),
                        test_groups,
                        seed=seed + 100,
                    ) if np.any(speaker_normal_values) else None,
                },
            }
            fold_records.append(record)
            pooled_targets.extend(test_y.tolist())
            pooled_preds.extend(test_preds.tolist())
            pooled_alert_probs.extend(test_probs[:, 0].tolist())
            pooled_alerts.extend(test_alerts.tolist())
            pooled_groups.extend(test_groups.tolist())

    targets = np.array(pooled_targets)
    preds = np.array(pooled_preds)
    alert_probs = np.array(pooled_alert_probs)
    alerts = np.array(pooled_alerts, dtype=bool)
    groups = np.array(pooled_groups)
    report = classification_report(targets, preds, target_names=["Distress", "Aggression", "Normal"], output_dict=True, zero_division=0)
    thresholds = np.array([record["distress_threshold_from_val"] for record in fold_records])
    pooled_alert = alerts
    pooled_speaker_distress = targets == 0
    pooled_speaker_far = pooled_alert & (targets == 2)
    pooled_speaker_normal = targets == 2
    outcome = {
        "public_data_only": True,
        "assault_specific_urdu_phrases_not_covered": True,
        "window_mode": args.window_mode,
        "macro_f1_pooled_seeds_and_folds": float(f1_score(targets, preds, average="macro")),
        "pooled_confusion_matrix": confusion_matrix(targets, preds, labels=[0, 1, 2]).tolist(),
        "per_class": report,
        "fold_records": fold_records,
        "threshold_summary": {
            "mean_validation_threshold": float(np.mean(thresholds)),
            "min_validation_threshold": float(np.min(thresholds)),
            "max_validation_threshold": float(np.max(thresholds)),
            "pooled_alert_metrics_using_each_fold_validation_threshold": {
                "distress_recall": float(np.sum(pooled_alert & (targets == 0)) / max(np.sum(targets == 0), 1)),
                "normal_false_alarm_rate": float(np.sum(pooled_alert & (targets == 2)) / max(np.sum(targets == 2), 1)),
                "alert_rate": float(np.mean(pooled_alert)),
            },
            "speaker_bootstrap_ci": {
                "distress_recall": bootstrap_speaker_rate_ci(
                    (pooled_speaker_recall := (pooled_alert & (targets == 0))).astype(float),
                    (targets == 0).astype(float),
                    groups, seed=11
                ) if np.any(pooled_speaker_distress) else None,
                "normal_false_alarm_rate": bootstrap_speaker_rate_ci(
                    (pooled_speaker_far := (pooled_alert & (targets == 2))).astype(float),
                    (targets == 2).astype(float),
                    groups, seed=111
                ) if np.any(pooled_speaker_normal) else None,
            },
        },
    }

    output_json = args.output_dir / f"E0_{args.window_mode}_nested3way.json"
    output_json.write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    logger.log("E0", {"window_mode": args.window_mode, "epochs": args.epochs, "nested_cv": "3way", "distress_weight": 1.0}, SEEDS, outcome)
    print(json.dumps(outcome, indent=2))
    print(f"Saved {output_json}")


if __name__ == "__main__":
    main()
