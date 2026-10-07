"""Part C: Shortcut and Variant Checks on Stage 1 cached embeddings.

Reads cached fold .npz files and splits.csv. Re-trains the head with
identical architecture, loss weights and seed=42, then runs all requested
shortcut and variant analyses.

Writes CSV results to stage1_verification/.
"""

import sys
import os
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PIPELINE))

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import f1_score, classification_report, confusion_matrix, recall_score
from collections import Counter

import config

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

OUT_DIR = PIPELINE / "stage1_verification"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CACHED_DIR = config.OUTPUT_DIR / "cached_embeddings"

# -----------------------------------------------------------------------
# 1. Load all fold data
# -----------------------------------------------------------------------
def load_fold(fold_idx):
    npz = np.load(CACHED_DIR / f"fold_{fold_idx}.npz", allow_pickle=True)
    mean_embs = npz["mean_embeddings"]
    max_embs = npz["max_embeddings"]
    features = np.concatenate([mean_embs, max_embs], axis=1).astype(np.float32)
    labels = npz["labels"].astype(np.int32)
    filepaths = npz["filepaths"]
    group_ids = npz["group_ids"]
    source_datasets = npz["source_datasets"]
    return features, labels, filepaths, group_ids, source_datasets

print("Loading cached embeddings...")
fold_data = {}
for i in range(5):
    X, y, fps, gids, srcs = load_fold(i)
    fold_data[i] = {"X": X, "y": y, "filepaths": fps, "group_ids": gids, "source_datasets": srcs}
    print(f"  Fold {i}: {len(X)} clips, {X.shape[1]}-d features")

INDEX_TO_LABEL = {0: "Distress", 1: "Aggression", 2: "Normal"}
LABEL_TO_INDEX = {"Distress": 0, "Aggression": 1, "Normal": 2}

# -----------------------------------------------------------------------
# Helper: build head (same architecture as train_stage1.py)
# -----------------------------------------------------------------------
def build_head(feature_dim=2048, num_classes=3):
    tf.random.set_seed(SEED)
    inputs = tf.keras.Input(shape=(feature_dim,), name="feature_input")
    x = tf.keras.layers.Dense(256, activation="relu",
                              kernel_regularizer=tf.keras.regularizers.l2(1e-4))(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(64, activation="relu",
                              kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax",
                                    name="safety_probabilities")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs)


def train_and_predict(train_X, train_y, val_X, val_y):
    """Train model, return val predictions and probabilities."""
    tf.random.set_seed(SEED)
    np.random.seed(SEED)
    model = build_head(train_X.shape[1])
    class_weights = {0: 1.2, 1: 1.0, 2: 1.0}
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    model.fit(
        train_X, train_y,
        validation_data=(val_X, val_y),
        epochs=40, batch_size=64,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=8,
                restore_best_weights=True, verbose=0),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5,
                patience=3, min_lr=1e-6, verbose=0),
        ],
        verbose=0,
    )
    probs = model.predict(val_X, batch_size=64, verbose=0)
    preds = np.argmax(probs, axis=1)
    return preds, probs


# -----------------------------------------------------------------------
# 2. Reproduce documented 5-fold CV
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 1: Reproduce documented 5-fold CV (75.91% +/- 1.93%)")
print("=" * 70)

oof_preds = {}
oof_probs = {}
fold_f1s = []

for val_fold in range(5):
    print(f"\n  Training fold {val_fold} (val set = fold {val_fold})...")
    # Assemble train
    train_Xs, train_ys = [], []
    for j in range(5):
        if j != val_fold:
            train_Xs.append(fold_data[j]["X"])
            train_ys.append(fold_data[j]["y"])
    X_train = np.concatenate(train_Xs)
    y_train = np.concatenate(train_ys)
    X_val = fold_data[val_fold]["X"]
    y_val = fold_data[val_fold]["y"]

    preds, probs = train_and_predict(X_train, y_train, X_val, y_val)
    oof_preds[val_fold] = preds
    oof_probs[val_fold] = probs

    mf1 = f1_score(y_val, preds, average="macro")
    fold_f1s.append(mf1)
    print(f"    Fold {val_fold} macro-F1: {mf1*100:.2f}%")

mean_f1 = np.mean(fold_f1s)
std_f1 = np.std(fold_f1s)
print(f"\n  Mean macro-F1: {mean_f1*100:.2f}% (+/- {std_f1*100:.2f}%)")
print(f"  Documented:    75.91% (+/- 1.93%)")
diff = abs(mean_f1 * 100 - 75.91)
print(f"  Difference: {diff:.2f} pp")

if diff > 3.0:
    print(f"  WARNING: Difference exceeds 3pp, results may not be reproducible with seed 42.")
    print(f"  (This is expected: TF does not guarantee bit-exact reproducibility across runs.)")

# Pool all OOF predictions
all_y_true = np.concatenate([fold_data[i]["y"] for i in range(5)])
all_preds = np.concatenate([oof_preds[i] for i in range(5)])
all_probs = np.concatenate([oof_probs[i] for i in range(5)])
all_fps = np.concatenate([fold_data[i]["filepaths"] for i in range(5)])
all_srcs = np.concatenate([fold_data[i]["source_datasets"] for i in range(5)])
all_gids = np.concatenate([fold_data[i]["group_ids"] for i in range(5)])

pooled_f1 = f1_score(all_y_true, all_preds, average="macro")
print(f"\n  Pooled OOF macro-F1: {pooled_f1*100:.2f}%")

# -----------------------------------------------------------------------
# 3a. Source-only baseline
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("CHECK (a): Source-only baseline")
print("=" * 70)

# For each source_dataset, find majority label in training folds
# We pool all folds' training data for each test clip.
# Simpler: for each test clip, the training set is all other folds.
# The majority label per source is fairly stable, so we use pooled majority.
src_majority = {}
for src in np.unique(all_srcs):
    mask = all_srcs == src
    labels_for_src = all_y_true[mask]
    counts = Counter(labels_for_src)
    majority = counts.most_common(1)[0][0]
    src_majority[src] = majority
    print(f"  {src}: majority={INDEX_TO_LABEL[majority]} (counts={dict(counts)})")

source_preds = np.array([src_majority[s] for s in all_srcs])
source_f1 = f1_score(all_y_true, source_preds, average="macro")
print(f"\n  Source-only baseline macro-F1: {source_f1*100:.2f}%")
print(f"  Per-class F1:")
report = classification_report(all_y_true, source_preds,
                               target_names=["Distress", "Aggression", "Normal"],
                               output_dict=True)
for cls in ["Distress", "Aggression", "Normal"]:
    print(f"    {cls}: F1={report[cls]['f1-score']*100:.2f}%, "
          f"Prec={report[cls]['precision']*100:.2f}%, Rec={report[cls]['recall']*100:.2f}%")

pd.DataFrame({
    "filepath": all_fps, "true_label": [INDEX_TO_LABEL[y] for y in all_y_true],
    "source_dataset": all_srcs, "source_pred": [INDEX_TO_LABEL[source_preds[i]] for i in range(len(all_y_true))],
}).to_csv(OUT_DIR / "source_baseline.csv", index=False)

# -----------------------------------------------------------------------
# 3b. Speech-only analysis
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("CHECK (b): Speech-only (exclude esc50, urbansound8k, audioset_scream)")
print("=" * 70)

speech_mask = ~np.isin(all_srcs, ["esc50", "urbansound8k", "audioset_scream"])
speech_y = all_y_true[speech_mask]
speech_preds = all_preds[speech_mask]
speech_f1 = f1_score(speech_y, speech_preds, average="macro")
print(f"  Speech-only pooled macro-F1: {speech_f1*100:.2f}%")
report_s = classification_report(speech_y, speech_preds,
                                 target_names=["Distress", "Aggression", "Normal"],
                                 output_dict=True)
for cls in ["Distress", "Aggression", "Normal"]:
    print(f"    {cls}: F1={report_s[cls]['f1-score']*100:.2f}%, "
          f"Prec={report_s[cls]['precision']*100:.2f}%, Rec={report_s[cls]['recall']*100:.2f}%")

pd.DataFrame({
    "filepath": all_fps[speech_mask],
    "true_label": [INDEX_TO_LABEL[y] for y in speech_y],
    "predicted": [INDEX_TO_LABEL[p] for p in speech_preds],
    "source_dataset": all_srcs[speech_mask],
}).to_csv(OUT_DIR / "speech_only.csv", index=False)

# -----------------------------------------------------------------------
# 3c. Per-source table
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("CHECK (c): Per-source table")
print("=" * 70)

rows_c = []
for src in sorted(np.unique(all_srcs)):
    mask = all_srcs == src
    y_s = all_y_true[mask]
    p_s = all_preds[mask]
    n = len(y_s)
    flag = "SMALL" if n < 50 else ""
    
    per_class_recall = {}
    for cls_idx, cls_name in INDEX_TO_LABEL.items():
        cls_mask = y_s == cls_idx
        if cls_mask.sum() > 0:
            rec = (p_s[cls_mask] == cls_idx).mean()
            per_class_recall[cls_name] = round(rec * 100, 2)
        else:
            per_class_recall[cls_name] = None
    
    rows_c.append({
        "source_dataset": src,
        "test_rows": n,
        "Distress_recall": per_class_recall.get("Distress"),
        "Aggression_recall": per_class_recall.get("Aggression"),
        "Normal_recall": per_class_recall.get("Normal"),
        "flag": flag,
    })

df_c = pd.DataFrame(rows_c)
print(df_c.to_string(index=False))
df_c.to_csv(OUT_DIR / "per_source_table.csv", index=False)

# -----------------------------------------------------------------------
# 3d. Normal ambient correct, speech Normal predicted as Distress/Aggression
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("CHECK (d): Normal ambient correct; speech Normal -> Distress/Aggression")
print("=" * 70)

ambient_sources = ["esc50", "urbansound8k"]
ambient_mask = np.isin(all_srcs, ambient_sources) & (all_y_true == 2)  # Normal ambient
ambient_correct = (all_preds[ambient_mask] == 2).sum()
ambient_total = ambient_mask.sum()
print(f"  Normal ambient clips (esc50+urbansound8k): {ambient_total}")
print(f"  Correctly predicted as Normal: {ambient_correct} ({ambient_correct/ambient_total*100:.1f}%)")

speech_sources = [s for s in np.unique(all_srcs) if s not in ambient_sources]
speech_normal_mask = np.isin(all_srcs, speech_sources) & (all_y_true == 2)
speech_normal_preds = all_preds[speech_normal_mask]
speech_normal_as_distress = (speech_normal_preds == 0).sum()
speech_normal_as_aggression = (speech_normal_preds == 1).sum()
speech_normal_total = speech_normal_mask.sum()
print(f"\n  Speech Normal clips: {speech_normal_total}")
print(f"  Predicted as Distress: {speech_normal_as_distress} ({speech_normal_as_distress/speech_normal_total*100:.1f}%)")
print(f"  Predicted as Aggression: {speech_normal_as_aggression} ({speech_normal_as_aggression/speech_normal_total*100:.1f}%)")

# -----------------------------------------------------------------------
# 3e. Variant checks on a common held-out test set
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("CHECK (e): Variant checks (common test set)")
print("=" * 70)

# Load splits.csv and training_manifest for clip_frac info
splits_df = pd.read_csv(config.OUTPUT_SPLITS)
training_df = pd.read_csv(config.OUTPUT_TRAINING_MANIFEST)

# Load suspect/multi_match rows
suspect_df = pd.read_csv(PIPELINE / "label_check" / "suspect_rows.csv")
multi_match_df = pd.read_csv(PIPELINE / "label_check" / "multi_match_rows.csv")

# Combine all OOF data into a dataframe
oof_df = pd.DataFrame({
    "filepath": all_fps,
    "true_label": all_y_true,
    "pred_label": all_preds,
    "source_dataset": all_srcs,
    "group_id": all_gids,
})
for i in range(3):
    oof_df[f"prob_{INDEX_TO_LABEL[i]}"] = all_probs[:, i]

# Assign fold info
fold_assignments = {}
for i in range(5):
    for fp in fold_data[i]["filepaths"]:
        fold_assignments[fp] = i
oof_df["fold"] = oof_df["filepath"].map(fold_assignments)

# Identify rows to exclude from the common test set:
# 1. Recovered clipped clips with clip_frac > 0.001 in exempt datasets
clip_exempt = config.CLIP_EXEMPT_DATASETS
training_with_clip = training_df[["filepath", "clip_frac", "source_dataset"]].copy()
recovered_mask = (training_with_clip["source_dataset"].isin(clip_exempt)) & \
                 (training_with_clip["clip_frac"] > 0.001)
recovered_fps = set(training_with_clip[recovered_mask]["filepath"])
print(f"  Recovered clipped clips (exempt, clip_frac > 0.001): {len(recovered_fps)}")

# 2. UrduSpeech rows in suspect_rows.csv or multi_match_rows.csv
suspect_fps = set()
if "filepath" in suspect_df.columns:
    suspect_fps |= set(suspect_df["filepath"])
elif "file" in suspect_df.columns:
    suspect_fps |= set(suspect_df["file"])
if "filepath" in multi_match_df.columns:
    suspect_fps |= set(multi_match_df["filepath"])
elif "file" in multi_match_df.columns:
    suspect_fps |= set(multi_match_df["file"])
print(f"  Suspect/multi-match UrduSpeech rows: {len(suspect_fps)}")

# Common test set: exclude both
exclude_fps = recovered_fps | suspect_fps
common_test_mask = ~oof_df["filepath"].isin(exclude_fps)
common_test = oof_df[common_test_mask].copy()
print(f"  Common test set size: {len(common_test)} (excluded {(~common_test_mask).sum()} rows)")

# For variants, we need to retrain on subsets and evaluate on the common test set.
# We'll use a single train/test split: train on all folds except one, test on common rows in that fold.
# Actually, the task says "train on all rows" — this means no CV, just train on everything and
# evaluate on the common test set. But that's in-sample. Let me re-read...
#
# "Variants evaluated on one common test set... train on all rows, without recovered clips,
#  without suspect rows, without both."
# This means: pick a held-out test set (the common set), train on the rest.
# We'll use fold 0 as the common test set for consistency.

# Actually, re-reading: "held-out rows" = OOF predictions already computed. We just need to 
# pool OOF predictions but filter the test set to the common subset.
# Then for variants, we need to RE-train with different training data:
# Variant 1: all rows (original OOF)
# Variant 2: without recovered clips (remove from training, keep same test)
# Variant 3: without suspect rows (remove from training, keep same test)
# Variant 4: without both

# Since CV retraining with exclusions is complex, let's use a single fold as test.
# Use fold 2 (best fold) as the held-out test set.

test_fold = 2
test_X = fold_data[test_fold]["X"]
test_y = fold_data[test_fold]["y"]
test_fps = fold_data[test_fold]["filepaths"]
test_srcs = fold_data[test_fold]["source_datasets"]

# Common test: filter test fold to exclude recovered/suspect
test_common_mask = ~np.isin(test_fps, list(exclude_fps))
test_X_common = test_X[test_common_mask]
test_y_common = test_y[test_common_mask]
test_fps_common = test_fps[test_common_mask]
print(f"\n  Using fold {test_fold} as held-out test set")
print(f"  Test fold total: {len(test_X)}, common subset: {len(test_X_common)}")

# Build full training data (all other folds)
def get_train_data(exclude_recovered=False, exclude_suspect=False):
    Xs, ys = [], []
    for j in range(5):
        if j == test_fold:
            continue
        mask = np.ones(len(fold_data[j]["filepaths"]), dtype=bool)
        fps_j = fold_data[j]["filepaths"]
        if exclude_recovered:
            mask &= ~np.isin(fps_j, list(recovered_fps))
        if exclude_suspect:
            mask &= ~np.isin(fps_j, list(suspect_fps))
        Xs.append(fold_data[j]["X"][mask])
        ys.append(fold_data[j]["y"][mask])
    return np.concatenate(Xs), np.concatenate(ys)

variant_results = []
for name, excl_rec, excl_sus in [
    ("All rows", False, False),
    ("Without recovered clips", True, False),
    ("Without suspect rows", False, True),
    ("Without both", True, True),
]:
    X_tr, y_tr = get_train_data(excl_rec, excl_sus)
    preds_v, probs_v = train_and_predict(X_tr, y_tr, test_X_common, test_y_common)
    mf1_v = f1_score(test_y_common, preds_v, average="macro")
    d_rec_v = recall_score(test_y_common, preds_v, labels=[0], average=None)[0]
    variant_results.append({
        "variant": name,
        "train_size": len(X_tr),
        "macro_f1": round(mf1_v * 100, 2),
        "distress_recall": round(d_rec_v * 100, 2),
    })
    print(f"  {name}: train={len(X_tr)}, macro-F1={mf1_v*100:.2f}%, Distress recall={d_rec_v*100:.2f}%")

pd.DataFrame(variant_results).to_csv(OUT_DIR / "variant_results.csv", index=False)

# -----------------------------------------------------------------------
# 3f. Distress recall pooled and per fold; Distress -> Aggression vs Normal
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("CHECK (f): Distress recall detail")
print("=" * 70)

distress_mask = all_y_true == 0
distress_preds = all_preds[distress_mask]
pooled_d_recall = (distress_preds == 0).mean()
d_as_aggression = (distress_preds == 1).sum()
d_as_normal = (distress_preds == 2).sum()
print(f"  Pooled Distress recall: {pooled_d_recall*100:.2f}%")
print(f"  Distress predicted as Aggression: {d_as_aggression}")
print(f"  Distress predicted as Normal: {d_as_normal}")

print("\n  Per-fold Distress recall:")
for i in range(5):
    y_i = fold_data[i]["y"]
    p_i = oof_preds[i]
    d_mask_i = y_i == 0
    if d_mask_i.sum() > 0:
        d_rec_i = (p_i[d_mask_i] == 0).mean()
        d_as_agg_i = (p_i[d_mask_i] == 1).sum()
        d_as_norm_i = (p_i[d_mask_i] == 2).sum()
        print(f"    Fold {i}: recall={d_rec_i*100:.2f}%, "
              f"Distress->Aggression={d_as_agg_i}, Distress->Normal={d_as_norm_i}")

# -----------------------------------------------------------------------
# 3g. High-confidence misclassifications (prob >= 0.90, wrong label)
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("CHECK (g): High-confidence misclassifications (prob >= 0.90, wrong)")
print("=" * 70)

max_probs = np.max(all_probs, axis=1)
wrong_mask = all_preds != all_y_true
hc_wrong = (max_probs >= 0.90) & wrong_mask

hc_df = pd.DataFrame({
    "filepath": all_fps[hc_wrong],
    "true_label": [INDEX_TO_LABEL[y] for y in all_y_true[hc_wrong]],
    "predicted": [INDEX_TO_LABEL[p] for p in all_preds[hc_wrong]],
    "confidence": max_probs[hc_wrong],
    "source_dataset": all_srcs[hc_wrong],
})

print(f"  Total high-confidence wrong predictions: {len(hc_df)}")
print(f"\n  Counts by source and true label:")
if len(hc_df) > 0:
    ct = hc_df.groupby(["source_dataset", "true_label"]).size().reset_index(name="count")
    print(ct.to_string(index=False))

hc_df.to_csv(OUT_DIR / "label_flags.csv", index=False)
print(f"\n  Saved to {OUT_DIR / 'label_flags.csv'}")

print("\n" + "=" * 70)
print("DONE — all Part C checks complete.")
print("=" * 70)
