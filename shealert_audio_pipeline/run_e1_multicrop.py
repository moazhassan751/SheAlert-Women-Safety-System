"""Run E1 multi-crop training and validation-only crop aggregation selection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score

PIPELINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))

from experiment_logging import ExperimentLogger
from experiment_protocol import SEEDS, nested_splits, choose_binary_threshold, binary_alert_metrics
from run_stage1_improvement import build_head


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached-dir", type=Path, default=PIPELINE_ROOT / "output" / "cached_embeddings" / "multicrop_3s")
    parser.add_argument("--splits-file", type=Path, default=PIPELINE_ROOT / "output" / "splits.csv")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--output-dir", type=Path, default=PIPELINE_ROOT / "output" / "stage1_improvement")
    return parser.parse_args()


def load_fold(path: Path, fold: int):
    data = np.load(path / f"fold_{fold}.npz", allow_pickle=True)
    features = np.concatenate([data["mean_embeddings"], data["max_embeddings"]], axis=2).astype(np.float32)
    return features, data["labels"].astype(np.int32), data["group_ids"].astype(str)


def aggregate(crop_probs: np.ndarray, mode: str) -> np.ndarray:
    if mode == "mean":
        return np.mean(crop_probs, axis=1)
    if mode == "max":
        return np.max(crop_probs, axis=1)
    return (np.mean(crop_probs, axis=1) + np.max(crop_probs, axis=1)) / 2.0


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.splits_file)
    df = df[df["fold"].astype(str) != "ood"]
    folds = {fold: load_fold(args.cached_dir, fold) for fold in range(5)}
    records = []
    pooled_true, pooled_pred, pooled_alert_probs, pooled_alert = [], [], [], []

    for seed in SEEDS:
        tf.keras.utils.set_random_seed(seed)
        for rotation in nested_splits(df):
            test_fold, val_fold = int(rotation["test_fold"]), int(rotation["val_fold"])
            train_folds = rotation["train_folds"]
            train_x = np.concatenate([folds[f][0] for f in train_folds], axis=0)
            train_y = np.concatenate([folds[f][1] for f in train_folds])
            val_x, val_y, _ = folds[val_fold]
            test_x, test_y, _ = folds[test_fold]
            model = build_head(train_x.shape[-1])
            model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
            model.fit(
                train_x.reshape((-1, train_x.shape[-1])),
                np.repeat(train_y, train_x.shape[1]),
                validation_data=(val_x.reshape((-1, val_x.shape[-1])), np.repeat(val_y, val_x.shape[1])),
                epochs=args.epochs,
                batch_size=64,
                callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)],
                verbose=0,
            )
            val_crop_probs = model.predict(val_x.reshape((-1, val_x.shape[-1])), batch_size=64, verbose=0).reshape((len(val_y), val_x.shape[1], 3))
            test_crop_probs = model.predict(test_x.reshape((-1, test_x.shape[-1])), batch_size=64, verbose=0).reshape((len(test_y), test_x.shape[1], 3))
            best_mode, best_f1 = None, -1.0
            for mode in ("mean", "max", "mean_max"):
                candidate = np.argmax(aggregate(val_crop_probs, mode), axis=1)
                score = f1_score(val_y, candidate, average="macro")
                if score > best_f1:
                    best_mode, best_f1 = mode, float(score)
            test_probs = aggregate(test_crop_probs, best_mode)
            test_preds = np.argmax(test_probs, axis=1)
            val_probs = aggregate(val_crop_probs, best_mode)
            threshold = choose_binary_threshold(val_probs[:, 0], val_y == 0, target_value=0.80)
            alert_metrics = binary_alert_metrics(test_y, test_probs[:, 0], threshold)
            records.append({
                "seed": seed,
                "test_fold": test_fold,
                "val_fold": val_fold,
                "selected_aggregation": best_mode,
                "validation_macro_f1": best_f1,
                "test_macro_f1": float(f1_score(test_y, test_preds, average="macro")),
                "per_class": classification_report(test_y, test_preds, target_names=["Distress", "Aggression", "Normal"], output_dict=True, zero_division=0),
                "confusion_matrix": confusion_matrix(test_y, test_preds, labels=[0, 1, 2]).tolist(),
                "distress_threshold_from_val": threshold,
                "alert_metrics": alert_metrics,
            })
            pooled_true.extend(test_y.tolist())
            pooled_pred.extend(test_preds.tolist())
            pooled_alert_probs.extend(test_probs[:, 0].tolist())
            pooled_alert.extend((test_probs[:, 0] >= threshold).tolist())

    outcome = {
        "public_data_only": True,
        "assault_specific_urdu_phrases_not_covered": True,
        "crops_per_clip": 5,
        "records": records,
        "pooled_macro_f1": float(f1_score(pooled_true, pooled_pred, average="macro")),
        "pooled_confusion_matrix": confusion_matrix(pooled_true, pooled_pred, labels=[0, 1, 2]).tolist(),
        "pooled_alert_metrics_using_each_fold_validation_threshold": {
            "distress_recall": float(np.sum(np.asarray(pooled_alert) & (np.asarray(pooled_true) == 0)) / max(np.sum(np.asarray(pooled_true) == 0), 1)),
            "normal_false_alarm_rate": float(np.sum(np.asarray(pooled_alert) & (np.asarray(pooled_true) == 2)) / max(np.sum(np.asarray(pooled_true) == 2), 1)),
            "alert_rate": float(np.mean(pooled_alert)),
        },
    }
    output = args.output_dir / "E1_multicrop_nested3way.json"
    output.write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    ExperimentLogger(args.output_dir).log("E1", {"crops": 5, "aggregation": "validation-selected"}, SEEDS, outcome)
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
