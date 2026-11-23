"""E3 public-noise waveform augmentation nested-CV experiment."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score

PIPELINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))

import config
from experiment_protocol import SEEDS, nested_splits
from experiment_logging import ExperimentLogger


def load(cache_dir: Path):
    folds = {}
    for fold in range(5):
        data = np.load(cache_dir / f"fold_{fold}.npz", allow_pickle=True)
        folds[fold] = (
            np.concatenate([data["mean_embeddings"], data["max_embeddings"]], axis=1).astype(np.float32),
            data["labels"].astype(np.int32),
            data["group_ids"].astype(str),
        )
    return folds


def build(feature_dim: int):
    inp = tf.keras.Input(shape=(feature_dim,))
    x = tf.keras.layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(inp)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    out = tf.keras.layers.Dense(3, activation="softmax", dtype="float32")(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    return model


def main():
    center = load(config.OUTPUT_DIR / "cached_embeddings" / "center_3s")
    augmented = load(config.OUTPUT_DIR / "cached_embeddings" / "augmented_3s")
    df = pd.read_csv(config.OUTPUT_SPLITS)
    df = df[df["fold"].astype(str) != "ood"]
    records = []
    pooled_true, pooled_pred = [], []

    for seed in SEEDS:
        tf.keras.utils.set_random_seed(seed)
        for rotation in nested_splits(df):
            test_fold, val_fold = int(rotation["test_fold"]), int(rotation["val_fold"])
            train_folds = rotation["train_folds"]
            X_train = np.concatenate([augmented[f][0] for f in train_folds])
            y_train = np.concatenate([augmented[f][1] for f in train_folds])
            X_val, y_val, _ = center[val_fold]
            X_test, y_test, _ = center[test_fold]
            model = build(X_train.shape[1])
            model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=12, batch_size=64,
                      callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)], verbose=0)
            pred = np.argmax(model.predict(X_test, batch_size=64, verbose=0), axis=1)
            score = f1_score(y_test, pred, average="macro")
            records.append({"seed": seed, "test_fold": test_fold, "val_fold": val_fold, "macro_f1": float(score), "confusion_matrix": confusion_matrix(y_test, pred, labels=[0,1,2]).tolist()})
            pooled_true.extend(y_test.tolist())
            pooled_pred.extend(pred.tolist())

    fold_scores = [r["macro_f1"] for r in records]
    outcome = {
        "public_data_only": True,
        "assault_specific_urdu_phrases_not_covered": True,
        "noise_sources": ["ESC-50", "UrbanSound8K"],
        "snr_db_range": [0, 20],
        "training_only": True,
        "mean_macro_f1": float(np.mean(fold_scores)),
        "std_macro_f1": float(np.std(fold_scores)),
        "pooled_macro_f1": float(f1_score(pooled_true, pooled_pred, average="macro")),
        "pooled_confusion_matrix": confusion_matrix(pooled_true, pooled_pred, labels=[0,1,2]).tolist(),
        "per_class": classification_report(pooled_true, pooled_pred, target_names=["Distress","Aggression","Normal"], output_dict=True, zero_division=0),
        "records": records,
    }
    out = config.OUTPUT_DIR / "stage1_improvement" / "E3_augmented_nested3way.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    ExperimentLogger(out.parent).log("E3", {"noise_sources":["ESC-50","UrbanSound8K"],"snr":[0,20],"training_only":True}, SEEDS, outcome)
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
