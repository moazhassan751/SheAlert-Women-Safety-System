import sys
from pathlib import Path
PIPELINE = Path("F:/SheAlert-Women-Safety-System/shealert_audio_pipeline")
sys.path.insert(0, str(PIPELINE))

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import f1_score, recall_score
import config

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

OUT_DIR = PIPELINE / "stage1_verification"
CACHED_DIR = config.OUTPUT_DIR / "cached_embeddings"

def load_fold(fold_idx):
    npz = np.load(CACHED_DIR / f"fold_{fold_idx}.npz", allow_pickle=True)
    features = np.concatenate([npz["mean_embeddings"], npz["max_embeddings"]], axis=1).astype(np.float32)
    labels = npz["labels"].astype(np.int32)
    filepaths = npz["filepaths"]
    source_datasets = npz["source_datasets"]
    return features, labels, filepaths, source_datasets

fold_data = {}
for i in range(5):
    X, y, fps, srcs = load_fold(i)
    fold_data[i] = {"X": X, "y": y, "filepaths": fps, "source_datasets": srcs}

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

# Identify recovered clipped clips
training_df = pd.read_csv(config.OUTPUT_TRAINING_MANIFEST)
clip_exempt = config.CLIP_EXEMPT_DATASETS
recovered_mask = (training_df["source_dataset"].isin(clip_exempt)) & (training_df["clip_frac"] > 0.001)
recovered_fps = set(training_df[recovered_mask]["filepath"])
print(f"Recovered clipped clips: {len(recovered_fps)}")

# Identify UrduSpeech suspect/multi-match rows by clip_filename
name_to_fp = {Path(p).name: p for p in training_df["filepath"]}
suspect_df = pd.read_csv(PIPELINE / "label_check" / "suspect_rows.csv")
multi_match_df = pd.read_csv(PIPELINE / "label_check" / "multi_match_rows.csv")

suspect_fps = set()
for fn in suspect_df["clip_filename"]:
    if fn in name_to_fp:
        suspect_fps.add(name_to_fp[fn])
for fn in multi_match_df["clip_filename"]:
    if fn in name_to_fp:
        suspect_fps.add(name_to_fp[fn])
print(f"Suspect/multi-match UrduSpeech rows matched in manifest: {len(suspect_fps)}")

exclude_fps = recovered_fps | suspect_fps
print(f"Total excluded from common test set: {len(exclude_fps)}")

test_fold = 2
test_X = fold_data[test_fold]["X"]
test_y = fold_data[test_fold]["y"]
test_fps = fold_data[test_fold]["filepaths"]

test_common_mask = ~np.isin(test_fps, list(exclude_fps))
test_X_common = test_X[test_common_mask]
test_y_common = test_y[test_common_mask]
print(f"Test fold 2 common test size: {len(test_X_common)} (out of {len(test_X)})")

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

df_variants = pd.DataFrame(variant_results)
df_variants.to_csv(OUT_DIR / "variant_results_corrected.csv", index=False)
print("Saved to stage1_verification/variant_results_corrected.csv")
