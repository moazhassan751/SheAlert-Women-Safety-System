"""Run Stage 1 E2 label cleaning, E4 head/loss, and E5 source experiments."""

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

import config
from experiment_protocol import SEEDS, nested_splits
from experiment_logging import ExperimentLogger


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached-dir", type=Path, default=config.OUTPUT_DIR / "cached_embeddings" / "center_3s")
    parser.add_argument("--splits-file", type=Path, default=config.OUTPUT_SPLITS)
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR / "stage1_improvement")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--phase", choices=["E2", "E4", "E5", "all"], default="all")
    return parser.parse_args()


def load_folds(cached_dir: Path):
    folds = {}
    for fold in range(5):
        data = np.load(cached_dir / f"fold_{fold}.npz", allow_pickle=True)
        folds[fold] = (
            np.concatenate([data["mean_embeddings"], data["max_embeddings"]], axis=1).astype(np.float32),
            data["labels"].astype(np.int32),
            data["group_ids"].astype(str),
            data["filepaths"].astype(str),
            data["source_datasets"].astype(str),
        )
    return folds


def source_balanced_weights(sources) -> np.ndarray:
    """Inverse source-frequency weights rescaled to mean 1.

    Bug fix (CODE_REVIEW issue 3): the old map len(counts)/count gave a mean weight of 0.006,
    so Keras effectively trained E5 with a ~160x smaller learning signal. Old E5 results are invalid.
    """
    sources = np.asarray(sources)
    names, counts = np.unique(sources, return_counts=True)
    per_source = {name: 1.0 / count for name, count in zip(names, counts)}
    weights = np.asarray([per_source[s] for s in sources], dtype=np.float64)
    return (weights / weights.mean()).astype(np.float32)


def build_head(feature_dim: int, loss_name: str = "sparse", l2: float = 1e-4):
    inputs = tf.keras.Input(shape=(feature_dim,),)
    x = tf.keras.layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(l2))(inputs)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(l2))(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(3, activation="softmax", dtype="float32")(x)
    model = tf.keras.Model(inputs, outputs)
    if loss_name == "focal":
        def sparse_focal(y_true, y_pred):
            y_true_flat = tf.reshape(tf.cast(y_true, tf.int32), (-1,))
            y_true_onehot = tf.one_hot(y_true_flat, 3)
            probs = tf.clip_by_value(y_pred, 1e-7, 1.0)
            loss = -tf.reduce_sum(y_true_onehot * tf.pow(1.0 - probs, 2.0) * tf.math.log(probs), axis=-1)
            return loss
        loss = sparse_focal
    else:
        loss = tf.keras.losses.SparseCategoricalCrossentropy()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss)
    return model


def run_variant(df: pd.DataFrame, folds, variant: str, seed: int, epochs: int, cleaning: str = "baseline", source_weights: bool = False):
    macro_scores, records = [], []
    pooled_true, pooled_pred = [], []
    suspect = set(pd.read_csv(PIPELINE_ROOT / "label_check" / "suspect_rows.csv", usecols=["clip_filename"])["clip_filename"])
    multi = set(pd.read_csv(PIPELINE_ROOT / "label_check" / "multi_match_rows.csv", usecols=["clip_filename"])["clip_filename"])

    tf.keras.utils.set_random_seed(seed)
    for rotation in nested_splits(df):
        test_fold, val_fold = int(rotation["test_fold"]), int(rotation["val_fold"])
        train_folds = rotation["train_folds"]
        train_parts = [folds[f] for f in train_folds]
        X_train = np.concatenate([p[0] for p in train_parts])
        y_train = np.concatenate([p[1] for p in train_parts])
        paths_train = np.concatenate([p[3] for p in train_parts])
        sources_train = np.concatenate([p[4] for p in train_parts])

        if cleaning != "baseline":
            keep = np.ones(len(y_train), dtype=bool)
            for i, path in enumerate(paths_train):
                filename = Path(str(path).replace("\\", "/")).name
                if filename in suspect or filename in multi:
                    if cleaning == "drop":
                        keep[i] = False
                    elif cleaning == "relabel_anxious" and filename in suspect:
                        y_train[i] = 2
            X_train, y_train = X_train[keep], y_train[keep]

        X_val, y_val, _, _, _ = folds[val_fold]
        X_test, y_test, _, _, _ = folds[test_fold]
        model = build_head(X_train.shape[1], loss_name="focal" if variant == "focal" else "sparse", l2=1e-3 if variant == "weight_decay" else 1e-4)
        class_weight = {0: 1.0, 1: 1.0, 2: 1.0}
        sample_weight = None
        if variant == "distress_weight":
            class_weight = {0: 1.0, 1: 1.0, 2: 1.0}
            sample_weight = np.ones(len(y_train), dtype=np.float32)
            sample_weight[y_train == 0] = 1.0
        if source_weights:
            sample_weight = source_balanced_weights(sources_train)

        fit_args = dict(validation_data=(X_val, y_val), epochs=epochs, batch_size=64, callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)], verbose=0)
        if source_weights:
            model.fit(X_train, y_train, sample_weight=sample_weight, **fit_args)
        else:
            model.fit(X_train, y_train, **fit_args)
        preds = np.argmax(model.predict(X_test, batch_size=64, verbose=0), axis=1)
        score = f1_score(y_test, preds, average="macro")
        macro_scores.append(float(score))
        records.append({"seed": seed, "test_fold": test_fold, "val_fold": val_fold, "macro_f1": float(score), "confusion_matrix": confusion_matrix(y_test, preds, labels=[0, 1, 2]).tolist()})
        pooled_true.extend(y_test.tolist())
        pooled_pred.extend(preds.tolist())

    return {
        "variant": variant,
        "mean_macro_f1": float(np.mean(macro_scores)),
        "std_macro_f1": float(np.std(macro_scores)),
        "pooled_macro_f1": float(f1_score(pooled_true, pooled_pred, average="macro")),
        "pooled_confusion_matrix": confusion_matrix(pooled_true, pooled_pred, labels=[0, 1, 2]).tolist(),
        "per_class": classification_report(pooled_true, pooled_pred, target_names=["Distress", "Aggression", "Normal"], output_dict=True, zero_division=0),
        "fold_records": records,
    }


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.splits_file)
    df = df[df["fold"].astype(str) != "ood"]
    folds = load_folds(args.cached_dir)
    logger = ExperimentLogger(args.output_dir)
    result = {"public_data_only": True, "assault_specific_urdu_phrases_not_covered": True}

    if args.phase in ("E2", "all"):
        variants = {}
        for cleaning in ("baseline", "relabel_anxious", "drop"):
            variants[cleaning] = [run_variant(df, folds, cleaning, seed, args.epochs, cleaning=cleaning) for seed in SEEDS]
        result["E2"] = variants
        logger.log("E2", {"cleaning": list(variants)}, SEEDS, variants)

    if args.phase in ("E4", "all"):
        variants = {}
        for variant in ("baseline", "focal", "weight_decay"):
            variants[variant] = [run_variant(df, folds, variant, seed, args.epochs) for seed in SEEDS]
        result["E4"] = variants
        logger.log("E4", {"variants": list(variants)}, SEEDS, variants)

    if args.phase in ("E5", "all"):
        result["E5"] = {
            "balanced_source_weights": [run_variant(df, folds, "source_balance", seed, args.epochs, source_weights=True) for seed in SEEDS],
        }
        logger.log("E5", {"balanced_source_weights": True}, SEEDS, result["E5"])

    out = args.output_dir / "E2_E4_E5_nested3way.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
