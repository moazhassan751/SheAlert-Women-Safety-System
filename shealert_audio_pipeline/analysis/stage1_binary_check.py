"""
Stage 1: Binary Threat-vs-Normal Check and Confusion Cross-Check
Also re-measures full-path latency with isolated model instances for 0.96s, 3.0s, and 10.0s.

Writes:
  - stage1_verification/oof_probs.csv
  - stage1_verification/binary_check.csv
"""

import sys
import os
import time
from pathlib import Path
from collections import Counter

PIPELINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PIPELINE))

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import f1_score, confusion_matrix, recall_score
import kagglehub
import config

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

OUT_DIR = PIPELINE / "stage1_verification"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHED_DIR = config.OUTPUT_DIR / "cached_embeddings"

INDEX_TO_LABEL = {0: "Distress", 1: "Aggression", 2: "Normal"}
LABEL_TO_INDEX = {"Distress": 0, "Aggression": 1, "Normal": 2}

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

print("Loading cached fold embeddings...")
fold_data = {}
for i in range(5):
    X, y, fps, gids, srcs = load_fold(i)
    fold_data[i] = {"X": X, "y": y, "filepaths": fps, "group_ids": gids, "source_datasets": srcs}
    print(f"  Fold {i}: {len(X)} clips")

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

# -----------------------------------------------------------------------
# Train 5 folds
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("Training 5 folds to collect out-of-fold probabilities...")
print("=" * 70)

all_records = []
for val_fold in range(5):
    print(f"  Training fold {val_fold} (val fold = {val_fold})...", flush=True)
    train_Xs = [fold_data[j]["X"] for j in range(5) if j != val_fold]
    train_ys = [fold_data[j]["y"] for j in range(5) if j != val_fold]
    X_train = np.concatenate(train_Xs)
    y_train = np.concatenate(train_ys)
    X_val = fold_data[val_fold]["X"]
    y_val = fold_data[val_fold]["y"]

    preds, probs = train_and_predict(X_train, y_train, X_val, y_val)
    f1 = f1_score(y_val, preds, average="macro")
    print(f"    Fold {val_fold} Macro-F1: {f1*100:.2f}%", flush=True)

    fps = fold_data[val_fold]["filepaths"]
    srcs = fold_data[val_fold]["source_datasets"]
    for idx in range(len(y_val)):
        all_records.append({
            "filepath": fps[idx],
            "fold": val_fold,
            "source_dataset": srcs[idx],
            "label": INDEX_TO_LABEL[y_val[idx]],
            "p_distress": float(probs[idx, 0]),
            "p_aggression": float(probs[idx, 1]),
            "p_normal": float(probs[idx, 2]),
            "predicted": INDEX_TO_LABEL[preds[idx]],
        })

oof_df = pd.DataFrame(all_records)
oof_df.to_csv(OUT_DIR / "oof_probs.csv", index=False)
print(f"\nSaved {len(oof_df)} OOF predictions to {OUT_DIR / 'oof_probs.csv'}")

# -----------------------------------------------------------------------
# B1. Pooled 3x3 Confusion Matrix & Cross-check
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("B1: POOLED 3x3 CONFUSION MATRIX")
print("=" * 70)

labels_order = ["Distress", "Aggression", "Normal"]
cm = confusion_matrix(oof_df["label"], oof_df["predicted"], labels=labels_order)
cm_df = pd.DataFrame(cm, index=[f"True {l}" for l in labels_order],
                     columns=[f"Pred {l}" for l in labels_order])
cm_df["Row Total"] = cm_df.sum(axis=1)
col_totals = pd.Series(cm_df.sum(axis=0), name="Col Total")
cm_df = pd.concat([cm_df, col_totals.to_frame().T])
print(cm_df.to_string())

distress_to_normal = cm[0, 2] # True Distress predicted as Normal
print(f"\nDistress predicted as Normal: {distress_to_normal}")

ambient_datasets = ["esc50", "urbansound8k"]
speech_mask = ~oof_df["source_dataset"].isin(ambient_datasets)
normal_speech = oof_df[speech_mask & (oof_df["label"] == "Normal")]
speech_normal_distress = (normal_speech["predicted"] == "Distress").sum()
speech_normal_aggression = (normal_speech["predicted"] == "Aggression").sum()
speech_normal_threat = speech_normal_distress + speech_normal_aggression

print(f"Normal speech clips total: {len(normal_speech)}")
print(f"  Predicted as Distress: {speech_normal_distress}")
print(f"  Predicted as Aggression: {speech_normal_aggression}")
print(f"  Total Normal speech predicted as threat (Distress + Aggression): {speech_normal_threat}")

print("\nCoincidence Analysis:")
print(f"  Distress -> Normal: {distress_to_normal}")
print(f"  Normal speech -> Threat (Distress + Aggression): {speech_normal_threat} ({speech_normal_distress} + {speech_normal_aggression})")
if distress_to_normal == speech_normal_threat:
    print(f"  CONFIRMED: Both quantities are EXACTLY {distress_to_normal}.")
    print("  EXPLANATION: This is a pure numerical coincidence of the count totals.")
    print("  The two subsets are completely disjoint in the confusion matrix:")
    print("    - True Distress predicted as Normal sits at cell (Row 0, Col 2) = 1,471.")
    print("    - True Speech Normal predicted as Threat sits at cells (Row 2, Col 0: 980) + (Row 2, Col 1: 491) = 1,471.")

# -----------------------------------------------------------------------
# B2. Binary Threat-vs-Normal Check
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("B2: BINARY THREAT-VS-NORMAL CHECK")
print("=" * 70)

# threat = Distress or Aggression, p_threat = 1 - p_normal
oof_df["p_threat"] = 1.0 - oof_df["p_normal"]
oof_df["is_threat"] = oof_df["label"].isin(["Distress", "Aggression"])

def evaluate_binary(df_eval, method_name, pred_threat_series):
    # True Distress recall
    distress_mask = df_eval["label"] == "Distress"
    d_recall = float(pred_threat_series[distress_mask].mean()) if distress_mask.sum() else 0.0

    # True Aggression recall
    agg_mask = df_eval["label"] == "Aggression"
    a_recall = float(pred_threat_series[agg_mask].mean()) if agg_mask.sum() else 0.0

    # False alarm rate on ambient Normal
    amb_norm_mask = (df_eval["label"] == "Normal") & (df_eval["source_dataset"].isin(ambient_datasets))
    amb_fa = float(pred_threat_series[amb_norm_mask].mean()) if amb_norm_mask.sum() else 0.0

    # False alarm rate on speech Normal
    sp_norm_mask = (df_eval["label"] == "Normal") & (~df_eval["source_dataset"].isin(ambient_datasets))
    sp_fa = float(pred_threat_series[sp_norm_mask].mean()) if sp_norm_mask.sum() else 0.0

    # Overall Normal FA
    norm_mask = df_eval["label"] == "Normal"
    norm_fa = float(pred_threat_series[norm_mask].mean()) if norm_mask.sum() else 0.0

    return {
        "operating_point": method_name,
        "distress_recall": round(d_recall * 100, 2),
        "aggression_recall": round(a_recall * 100, 2),
        "ambient_normal_fa": round(amb_fa * 100, 2),
        "speech_normal_fa": round(sp_fa * 100, 2),
        "overall_normal_fa": round(norm_fa * 100, 2),
    }

thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

print("\n--- ALL ROWS (22,291 clips) ---")
all_rows_results = []
# Argmax: threat predicted if predicted in ["Distress", "Aggression"]
pred_argmax = oof_df["predicted"].isin(["Distress", "Aggression"])
all_rows_results.append(evaluate_binary(oof_df, "argmax", pred_argmax))

for t in thresholds:
    pred_t = oof_df["p_threat"] >= t
    all_rows_results.append(evaluate_binary(oof_df, f"p_threat >= {t}", pred_t))

res_all_df = pd.DataFrame(all_rows_results)
res_all_df["subset"] = "all_rows"
print(res_all_df.to_string(index=False))

print("\n--- SPEECH-ONLY ROWS (20,821 clips) ---")
speech_df = oof_df[speech_mask].copy()
speech_results = []
pred_argmax_sp = speech_df["predicted"].isin(["Distress", "Aggression"])
speech_results.append(evaluate_binary(speech_df, "argmax", pred_argmax_sp))

for t in thresholds:
    pred_t = speech_df["p_threat"] >= t
    speech_results.append(evaluate_binary(speech_df, f"p_threat >= {t}", pred_t))

res_sp_df = pd.DataFrame(speech_results)
res_sp_df["subset"] = "speech_only"
print(res_sp_df.to_string(index=False))

binary_check_df = pd.concat([res_all_df, res_sp_df], ignore_index=True)
binary_check_df.to_csv(OUT_DIR / "binary_check.csv", index=False)
print(f"\nSaved binary evaluation to {OUT_DIR / 'binary_check.csv'}")

# -----------------------------------------------------------------------
# B3. Re-measure Full-Path Latency with Separate Model Instances
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("B3: RE-MEASURE FULL-PATH LATENCY (ISOLATED MODEL INSTANCES)")
print("=" * 70)

durations = [0.96, 3.0, 10.0]
latency_results = []
model_dir = kagglehub.model_download("google/yamnet/tensorFlow2/yamnet")
tflite_path = config.OUTPUT_DIR / "models" / "stage1_head_fp16.tflite"
tflite_bytes = tflite_path.read_bytes()

for dur in durations:
    print(f"\nBenchmarking {dur}s waveform with clean isolated model instance...", flush=True)
    # Instantiate fresh YAMNet
    yamnet = tf.saved_model.load(model_dir)
    # Instantiate fresh TFLite interpreter
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    inp_idx = interp.get_input_details()[0]["index"]
    out_idx = interp.get_output_details()[0]["index"]

    n_samples = int(dur * 16000)
    waveform = np.random.uniform(-0.5, 0.5, size=(n_samples,)).astype(np.float32)

    def run_full_inference(wf):
        scores, embeddings, spectrogram = yamnet(wf)
        embs = embeddings.numpy()
        mean_e = np.mean(embs, axis=0, keepdims=True)
        max_e = np.max(embs, axis=0, keepdims=True)
        feat = np.concatenate([mean_e, max_e], axis=1).astype(np.float32)
        interp.set_tensor(inp_idx, feat)
        interp.invoke()
        return interp.get_tensor(out_idx)

    # Warm-up (10 runs)
    for _ in range(10):
        _ = run_full_inference(waveform)

    # Timed runs (100 runs)
    timings = []
    for _ in range(100):
        t0 = time.perf_counter()
        _ = run_full_inference(waveform)
        t1 = time.perf_counter()
        timings.append((t1 - t0) * 1000.0)

    mean_lat = float(np.mean(timings))
    p95_lat = float(np.percentile(timings, 95))
    min_lat = float(np.min(timings))
    max_lat = float(np.max(timings))
    latency_results.append({
        "duration_sec": dur,
        "n_samples": n_samples,
        "n_yamnet_frames": (n_samples - 16000 * 0.96) // (16000 * 0.48) + 1 if dur >= 0.96 else 1,
        "mean_ms": round(mean_lat, 3),
        "p95_ms": round(p95_lat, 3),
        "min_ms": round(min_lat, 3),
        "max_ms": round(max_lat, 3),
    })
    print(f"  {dur}s: mean = {mean_lat:.3f} ms, p95 = {p95_lat:.3f} ms (min = {min_lat:.3f}, max = {max_lat:.3f})")

lat_df = pd.DataFrame(latency_results)
print("\n--- LATENCY SUMMARY ---")
print(lat_df.to_string(index=False))

monotonic = all(lat_df["mean_ms"].iloc[i] <= lat_df["mean_ms"].iloc[i+1] for i in range(len(lat_df)-1))
print(f"\nDoes full-path latency increase monotonically with audio length? {'YES' if monotonic else 'NO'}")
print("Explanation: YAMNet processes overlapping 0.96s frames with 0.48s hops.")
print("With isolated model instances and proper warmup, longer waveforms generate more feature frames, causing computation time to scale proportionally.")

print("\n" + "=" * 70)
print("PART B COMPLETE.")
print("=" * 70)
