"""Compare cheap classifiers on cached verified center-crop YAMNet features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier

PIPELINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))

from experiment_protocol import SEEDS, nested_splits


def load_fold(cached_dir: Path, fold: int, excluded: set[str]):
    data = np.load(cached_dir / f"fold_{fold}.npz", allow_pickle=True)
    paths = data["filepaths"].astype(str)
    keep = np.array([path not in excluded for path in paths], dtype=bool)
    features = np.concatenate([data["mean_embeddings"], data["max_embeddings"]], axis=1)[keep]
    labels = data["labels"].astype(np.int32)[keep]
    return features.astype(np.float32), labels


def build_variant(name: str, seed: int, c_value: float):
    if name == "logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c_value,
                class_weight="balanced",
                max_iter=100,
                tol=1e-3,
                random_state=seed,
                solver="saga",
            ),
        )
    if name == "ridge":
        return make_pipeline(
            StandardScaler(),
            RidgeClassifier(alpha=c_value),
        )
    if name == "lda_shrinkage":
        return make_pipeline(
            StandardScaler(),
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        )
    raise ValueError(name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-file", type=Path, default=PIPELINE_ROOT / "output" / "verified_splits.csv")
    parser.add_argument("--cached-dir", type=Path, default=PIPELINE_ROOT / "output" / "cached_embeddings" / "center_3s")
    parser.add_argument("--audit-csv", type=Path, default=PIPELINE_ROOT / "output" / "label_assignment_audit.csv")
    parser.add_argument("--output", type=Path, default=PIPELINE_ROOT / "output" / "verified_head_variants.json")
    args = parser.parse_args()

    df = pd.read_csv(args.splits_file)
    df = df[df["fold"].astype(str) != "ood"].copy()
    audit = pd.read_csv(args.audit_csv)
    excluded = set(audit.loc[audit["exclude_for_verified_eval"].astype(bool), "filepath"].astype(str))
    folds = {fold: load_fold(args.cached_dir, fold, excluded) for fold in range(5)}

    variants = ("ridge", "lda_shrinkage")
    records = {name: [] for name in variants}
    pooled = {name: {"targets": [], "preds": []} for name in variants}

    for name in variants:
        for seed in SEEDS:
            for rotation in nested_splits(df):
                test_fold = int(rotation["test_fold"])
                val_fold = int(rotation["val_fold"])
                train_folds = rotation["train_folds"]

                train_x = np.concatenate([folds[f][0] for f in train_folds])
                train_y = np.concatenate([folds[f][1] for f in train_folds])
                val_x, val_y = folds[val_fold]
                test_x, test_y = folds[test_fold]

                if name == "logistic":
                    candidates = [(0.01,), (0.1,), (1.0,)]
                elif name == "ridge":
                    candidates = [(0.1,), (1.0,), (10.0,)]
                else:
                    candidates = [(None,)]
                best_model = None
                best_score = -1.0
                for (parameter,) in candidates:
                    model = build_variant(name, seed, parameter or 1.0)
                    model.fit(train_x, train_y)
                    val_pred = model.predict(val_x)
                    score = float(f1_score(val_y, val_pred, average="macro"))
                    if score > best_score:
                        best_score = score
                        best_model = model

                test_pred = best_model.predict(test_x)
                test_score = float(f1_score(test_y, test_pred, average="macro"))
                records[name].append({
                    "seed": seed,
                    "test_fold": test_fold,
                    "val_fold": val_fold,
                    "validation_macro_f1": best_score,
                    "test_macro_f1": test_score,
                    "confusion_matrix": confusion_matrix(test_y, test_pred, labels=[0, 1, 2]).tolist(),
                })
                pooled[name]["targets"].extend(test_y.tolist())
                pooled[name]["preds"].extend(test_pred.tolist())

    outcome = {"public_data_only": True, "verified_label_subset": True, "variants": {}}
    for name in variants:
        targets = np.asarray(pooled[name]["targets"])
        preds = np.asarray(pooled[name]["preds"])
        scores = np.asarray([r["test_macro_f1"] for r in records[name]])
        outcome["variants"][name] = {
            "fold_seed_mean_macro_f1": float(scores.mean()),
            "fold_seed_std_macro_f1": float(scores.std()),
            "pooled_macro_f1": float(f1_score(targets, preds, average="macro")),
            "pooled_confusion_matrix": confusion_matrix(targets, preds, labels=[0, 1, 2]).tolist(),
            "per_class": classification_report(
                targets, preds, target_names=["Distress", "Aggression", "Normal"],
                output_dict=True, zero_division=0,
            ),
            "records": records[name],
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    print(json.dumps(outcome, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
