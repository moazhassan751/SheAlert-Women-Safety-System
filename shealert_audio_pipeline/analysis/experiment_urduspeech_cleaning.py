"""SheAlert UrduSpeech Label Disambiguation & Cleaning Experiment.

Empirically tests the hypothesis that machine-keyword label noise in UrduSpeech
(specifically 221 "anxious-only", 83 "threat-only", and 43 multi-class keyword clips)
poisons the acoustic boundary between Normal and Distress/Aggression, causing
low Distress recall on Urdu speech (46.56% on UrduSpeech, 37.80% on UrduSER).

Compares 3 experimental treatments across all 5 frozen folds using identical
MLP head architecture, class weights (w_Distress = 1.2), and dual 2048-dim embeddings:
  - Condition 1 (Status Quo Baseline): All 22,291 clips with original labels.
  - Condition 2 (Drop Noisy Rows): 345 ambiguous/anxious-only clips dropped.
  - Condition 3 (Re-label Anxious to Normal): 221 "anxious-only" clips re-mapped
    to Normal (conversational worry is acoustically normal), and 126 multi/threat rows dropped.

Evaluates:
  - Pooled macro-F1
  - Per-source Distress Recall: urduspeech, urduser, audioset_scream, semour, cremad
  - Per-source Aggression Recall: urduspeech, urduser, ravdess
  - Normal Speech False Threat Alarm rate
"""

import sys
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import f1_score, recall_score, confusion_matrix

# Add parent directory
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from models.yamnet_classifier import build_classifier_head, LABEL_TO_INDEX, INDEX_TO_LABEL, NUM_CLASSES

SEED = 42
tf.keras.utils.set_random_seed(SEED)


def load_all_folds(cached_dir: Path) -> List[Dict[str, Any]]:
    """Loads all 5 cached fold npz archives into memory."""
    folds = []
    for k in range(5):
        npz_path = cached_dir / f"fold_{k}.npz"
        data = np.load(npz_path, allow_pickle=True)
        mean_embs = data["mean_embeddings"]
        max_embs = data["max_embeddings"]
        features = np.concatenate([mean_embs, max_embs], axis=1).astype(np.float32)
        labels = data["labels"].astype(np.int32)
        filepaths = [str(p) for p in data["filepaths"]]
        sources = [str(s) for s in data["source_datasets"]]
        filenames = [Path(p).name for p in filepaths]

        folds.append({
            "fold_idx": k,
            "features": features,
            "labels": labels,
            "filepaths": filepaths,
            "sources": sources,
            "filenames": filenames,
        })
    return folds


def train_and_eval_head(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    epochs: int = 35,
    batch_size: int = 64,
    distress_weight: float = 1.2,
) -> np.ndarray:
    """Trains the MLP head on train set and returns predicted class probabilities on val set."""
    # Compute class weights
    classes, counts = np.unique(train_y, return_counts=True)
    total_samples = len(train_y)
    weights_dict = {
        cls: (total_samples / (NUM_CLASSES * count)) for cls, count in zip(classes, counts)
    }
    weights_dict[LABEL_TO_INDEX["Distress"]] *= distress_weight

    head = build_classifier_head(embedding_dim=2048, num_classes=NUM_CLASSES)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    head.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=7, restore_best_weights=True, verbose=0
    )

    head.fit(
        train_x,
        train_y,
        validation_data=(val_x, val_y),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=weights_dict,
        callbacks=[early_stop],
        verbose=0,
    )

    probs = head.predict(val_x, batch_size=batch_size, verbose=0)
    return probs


def run_experiment(
    condition_name: str,
    folds_data: List[Dict[str, Any]],
    problematic_filenames: set,
    anxious_only_filenames: set,
    treatment: str,  # "baseline", "drop_all", "relabel_anxious"
) -> Dict[str, Any]:
    """Runs 5-fold cross-validation under the specified treatment."""
    print(f"\n{'='*70}\nRunning Condition: {condition_name}\n{'='*70}")

    all_val_preds = []
    all_val_targets = []
    all_val_sources = []
    all_val_filenames = []

    for fold_idx in range(5):
        # Prepare Training Set
        train_feats_list = []
        train_labels_list = []

        for k in range(5):
            if k == fold_idx:
                continue
            fd = folds_data[k]
            f_x = fd["features"]
            f_y = fd["labels"].copy()
            f_names = fd["filenames"]

            if treatment == "baseline":
                train_feats_list.append(f_x)
                train_labels_list.append(f_y)
            elif treatment == "drop_all":
                keep_mask = np.array([name not in problematic_filenames for name in f_names])
                train_feats_list.append(f_x[keep_mask])
                train_labels_list.append(f_y[keep_mask])
            elif treatment == "relabel_anxious":
                # Re-label anxious-only to Normal (idx 2), drop other multi/threat problematic
                keep_indices = []
                for idx, name in enumerate(f_names):
                    if name in anxious_only_filenames:
                        f_y[idx] = LABEL_TO_INDEX["Normal"]  # Re-label to Normal
                        keep_indices.append(idx)
                    elif name in problematic_filenames:
                        # Drop multi-match or threat-only
                        continue
                    else:
                        keep_indices.append(idx)
                train_feats_list.append(f_x[keep_indices])
                train_labels_list.append(f_y[keep_indices])

        train_x = np.concatenate(train_feats_list, axis=0)
        train_y = np.concatenate(train_labels_list, axis=0)

        # Validation set (evaluates on the same fold)
        val_fd = folds_data[fold_idx]
        val_x = val_fd["features"]
        val_y = val_fd["labels"].copy()
        val_names = val_fd["filenames"]
        val_srcs = val_fd["sources"]

        if treatment == "drop_all":
            # Test on clean validation set (drop ambiguous)
            keep_val = np.array([name not in problematic_filenames for name in val_names])
            val_x = val_x[keep_val]
            val_y = val_y[keep_val]
            val_srcs = [val_srcs[i] for i in range(len(val_srcs)) if keep_val[i]]
            val_names = [val_names[i] for i in range(len(val_names)) if keep_val[i]]
        elif treatment == "relabel_anxious":
            # In validation, test with anxious re-labeled to Normal
            keep_val = []
            for idx, name in enumerate(val_names):
                if name in anxious_only_filenames:
                    val_y[idx] = LABEL_TO_INDEX["Normal"]
                    keep_val.append(idx)
                elif name in problematic_filenames:
                    continue
                else:
                    keep_val.append(idx)
            val_x = val_x[keep_val]
            val_y = val_y[keep_val]
            val_srcs = [val_srcs[i] for i in keep_val]
            val_names = [val_names[i] for i in keep_val]

        # Train and Predict
        probs = train_and_eval_head(train_x, train_y, val_x, val_y)
        preds = np.argmax(probs, axis=1)

        all_val_preds.extend(preds)
        all_val_targets.extend(val_y)
        all_val_sources.extend(val_srcs)
        all_val_filenames.extend(val_names)

        macro_f1_fold = f1_score(val_y, preds, average="macro") * 100.0
        print(f"  Fold {fold_idx}: Macro F1 = {macro_f1_fold:.2f}% (N_train={len(train_x)}, N_val={len(val_x)})")

    # Aggregate Metrics
    targets = np.array(all_val_targets)
    preds = np.array(all_val_preds)
    sources = np.array(all_val_sources)

    pooled_macro_f1 = f1_score(targets, preds, average="macro") * 100.0
    distress_idx = LABEL_TO_INDEX["Distress"]
    aggression_idx = LABEL_TO_INDEX["Aggression"]
    normal_idx = LABEL_TO_INDEX["Normal"]

    # Pooled Recalls
    pooled_distress_rec = recall_score(targets == distress_idx, preds == distress_idx) * 100.0
    pooled_aggr_rec = recall_score(targets == aggression_idx, preds == aggression_idx) * 100.0

    # Per-Source Metrics
    def source_recall(src_name: str, class_idx: int) -> float:
        mask = (sources == src_name) & (targets == class_idx)
        if np.sum(mask) == 0:
            return 0.0
        return float(np.mean(preds[mask] == class_idx) * 100.0)

    urduspeech_distress = source_recall("urduspeech", distress_idx)
    urduspeech_aggr = source_recall("urduspeech", aggression_idx)
    urduser_distress = source_recall("urduser", distress_idx)
    urduser_aggr = source_recall("urduser", aggression_idx)
    scream_distress = source_recall("audioset_scream", distress_idx)
    semour_distress = source_recall("semour", distress_idx)
    cremad_distress = source_recall("cremad", distress_idx)

    # Speech Normal False Alarm Rate (Normal predicted as Distress or Aggression)
    speech_normal_mask = (targets == normal_idx) & (~np.isin(sources, ["urbansound8k", "esc50"]))
    speech_normal_fa = float(np.mean(preds[speech_normal_mask] != normal_idx) * 100.0)

    metrics = {
        "condition": condition_name,
        "pooled_macro_f1": pooled_macro_f1,
        "pooled_distress_rec": pooled_distress_rec,
        "pooled_aggr_rec": pooled_aggr_rec,
        "urduspeech_distress_rec": urduspeech_distress,
        "urduspeech_aggr_rec": urduspeech_aggr,
        "urduser_distress_rec": urduser_distress,
        "urduser_aggr_rec": urduser_aggr,
        "audioset_scream_distress_rec": scream_distress,
        "semour_distress_rec": semour_distress,
        "cremad_distress_rec": cremad_distress,
        "speech_normal_fa": speech_normal_fa,
    }
    return metrics


def main():
    cached_dir = config.OUTPUT_DIR / "cached_embeddings"
    if not (cached_dir / "fold_0.npz").exists():
        print(f"Error: Cached embeddings not found in {cached_dir}")
        return

    # Load suspect and multi-match lists
    df_sus = pd.read_csv("label_check/suspect_rows.csv")
    df_multi = pd.read_csv("label_check/multi_match_rows.csv")

    anxious_only_filenames = set(df_sus[df_sus["suspect_reason"] == "distress_only_anxious"]["clip_filename"])
    threat_only_filenames = set(df_sus[df_sus["suspect_reason"] == "aggression_only_threat"]["clip_filename"])
    multi_filenames = set(df_multi["clip_filename"])

    all_problematic_filenames = anxious_only_filenames.union(threat_only_filenames).union(multi_filenames)
    print(f"Problematic filenames loaded: {len(all_problematic_filenames)}")
    print(f"  - Anxious-only (mild worry): {len(anxious_only_filenames)}")
    print(f"  - Threat-only: {len(threat_only_filenames)}")
    print(f"  - Multi-class match: {len(multi_filenames)}")

    print("\nLoading cached 5-fold embeddings...")
    folds_data = load_all_folds(cached_dir)
    print(f"Loaded 5 folds successfully. Total clips: {sum(len(f['labels']) for f in folds_data)}")

    # 1. Condition 1: Baseline Status Quo
    res_base = run_experiment("Condition 1: Status Quo Baseline", folds_data, all_problematic_filenames, anxious_only_filenames, "baseline")

    # 2. Condition 2: Drop All 345 Noisy Rows
    res_drop = run_experiment("Condition 2: Drop All 345 Ambiguous Rows", folds_data, all_problematic_filenames, anxious_only_filenames, "drop_all")

    # 3. Condition 3: Re-label Anxious-Only to Normal & Drop Remaining Ambiguous
    res_relabel = run_experiment("Condition 3: Re-label Anxious to Normal & Drop Conflicts", folds_data, all_problematic_filenames, anxious_only_filenames, "relabel_anxious")

    # Print Comparative Results Table
    results = [res_base, res_drop, res_relabel]
    df_res = pd.DataFrame(results)

    print("\n" + "=" * 90)
    print("EXPERIMENTAL RESULTS: IMPACT OF URDUSPEECH LABEL CLEANING (5-FOLD CV)")
    print("=" * 90)

    header = f"{'Metric':<35} | {'Condition 1 (Baseline)':<20} | {'Condition 2 (Drop)':<20} | {'Condition 3 (Re-label)':<20}"
    print(header)
    print("-" * len(header))

    metrics_to_show = [
        ("Pooled Macro F1 (%)", "pooled_macro_f1"),
        ("Pooled Distress Recall (%)", "pooled_distress_rec"),
        ("UrduSpeech Distress Recall (%)", "urduspeech_distress_rec"),
        ("UrduSpeech Aggression Recall (%)", "urduspeech_aggr_rec"),
        ("UrduSER Distress Recall (%)", "urduser_distress_rec"),
        ("UrduSER Aggression Recall (%)", "urduser_aggr_rec"),
        ("AudioSet Scream Distress Rec (%)", "audioset_scream_distress_rec"),
        ("SEMOUR Distress Recall (%)", "semour_distress_rec"),
        ("CREMA-D Distress Recall (%)", "cremad_distress_rec"),
        ("Speech Normal False Alarm (%)", "speech_normal_fa"),
    ]

    for label_str, key in metrics_to_show:
        v1 = df_res.loc[0, key]
        v2 = df_res.loc[1, key]
        v3 = df_res.loc[2, key]
        d2 = v2 - v1
        d3 = v3 - v1
        s1 = f"{v1:6.2f}%"
        s2 = f"{v2:6.2f}% ({d2:+5.2f}%)"
        s3 = f"{v3:6.2f}% ({d3:+5.2f}%)"
        print(f"{label_str:<35} | {s1:<20} | {s2:<20} | {s3:<20}")

    print("=" * 90)

    out_csv = Path("stage1_verification/urduspeech_cleaning_experiment.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"\nSaved experimental results to: {out_csv}")


if __name__ == "__main__":
    main()
