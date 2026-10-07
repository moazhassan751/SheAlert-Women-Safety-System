import json
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score, precision_score, roc_auc_score

print("=" * 75)
print("SheAlert Enhanced Safety Head: Complete 5-Fold Cross-Validation")
print("=" * 75)

# Load all 5 folds
folds_data = {}
for f in range(5):
    d = np.load(f"shealert_audio_pipeline/output/cached_embeddings/fold_{f}.npz", allow_pickle=True)
    feats = np.concatenate([d["mean_embeddings"], d["max_embeddings"]], axis=1)
    folds_data[f] = {
        "features": feats,
        "labels": d["labels"],
        "source_datasets": d["source_datasets"],
        "filepaths": d["filepaths"],
    }
    print(f"Fold {f}: {len(d['labels'])} clips loaded.")

def build_head():
    inputs = tf.keras.Input(shape=(2048,))
    x = tf.keras.layers.LayerNormalization()(inputs)
    x = tf.keras.layers.Dense(512, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    outputs = tf.keras.layers.Dense(3, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)

fold_metrics = []
oof_probs = []
oof_targets = []
oof_sources = []
oof_folds = []

for val_f in range(5):
    print(f"\n--- Training on Folds {[f for f in range(5) if f != val_f]} | Validating on Fold {val_f} ---")
    train_feats = [folds_data[f]["features"] for f in range(5) if f != val_f]
    train_labels = [folds_data[f]["labels"] for f in range(5) if f != val_f]
    X_train = np.concatenate(train_feats, axis=0)
    y_train = np.concatenate(train_labels, axis=0)

    X_val = folds_data[val_f]["features"]
    y_val = folds_data[val_f]["labels"]

    # Class weights: gentle 1.25x for Distress to boost emergency recall safely
    class_weights = {0: 1.25, 1: 1.0, 2: 1.0}

    model = build_head()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"]
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    ]

    t0 = time.time()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=35,
        batch_size=64,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=0
    )
    train_time = time.time() - t0

    probs = model.predict(X_val, batch_size=256, verbose=0)
    preds = np.argmax(probs, axis=1)

    macro_f1 = f1_score(y_val, preds, average="macro") * 100.0
    recalls = recall_score(y_val, preds, average=None, labels=[0, 1, 2]) * 100.0
    precisions = precision_score(y_val, preds, average=None, labels=[0, 1, 2]) * 100.0
    acc = np.mean(preds == y_val) * 100.0

    print(f"Fold {val_f} in {train_time:.1f}s | Macro F1: {macro_f1:.2f}% | Distress Rec: {recalls[0]:.2f}% | Aggr Rec: {recalls[1]:.2f}% | Norm Rec: {recalls[2]:.2f}% | Acc: {acc:.2f}%")

    fold_metrics.append({
        "fold": val_f,
        "macro_f1": macro_f1,
        "distress_recall": recalls[0],
        "aggression_recall": recalls[1],
        "normal_recall": recalls[2],
        "normal_precision": precisions[2],
        "accuracy": acc,
        "confusion_matrix": confusion_matrix(y_val, preds).tolist(),
    })

    oof_probs.append(probs)
    oof_targets.append(y_val)
    oof_sources.append(folds_data[val_f]["source_datasets"])
    oof_folds.append(np.full(len(y_val), val_f))

oof_probs = np.concatenate(oof_probs, axis=0)
oof_targets = np.concatenate(oof_targets, axis=0)
oof_sources = np.concatenate(oof_sources, axis=0)
oof_folds = np.concatenate(oof_folds, axis=0)
oof_preds = np.argmax(oof_probs, axis=1)

print("\n" + "=" * 75)
print("POOLED 5-FOLD OUT-OF-FOLD EVALUATION RESULTS (N = 22,291 CLIPS)")
print("=" * 75)
print(classification_report(oof_targets, oof_preds, target_names=["Distress", "Aggression", "Normal"], digits=4))

mean_f1 = np.mean([m["macro_f1"] for m in fold_metrics])
std_f1 = np.std([m["macro_f1"] for m in fold_metrics])
mean_dist = np.mean([m["distress_recall"] for m in fold_metrics])
std_dist = np.std([m["distress_recall"] for m in fold_metrics])
mean_aggr = np.mean([m["aggression_recall"] for m in fold_metrics])
std_aggr = np.std([m["aggression_recall"] for m in fold_metrics])
mean_norm_p = np.mean([m["normal_precision"] for m in fold_metrics])
std_norm_p = np.std([m["normal_precision"] for m in fold_metrics])

print(f"5-Fold Macro F1:        {mean_f1:.2f}% (+/- {std_f1:.2f}%)")
print(f"5-Fold Distress Recall: {mean_dist:.2f}% (+/- {std_dist:.2f}%)")
print(f"5-Fold Aggression Recall: {mean_aggr:.2f}% (+/- {std_aggr:.2f}%)")
print(f"5-Fold Normal Precision: {mean_norm_p:.2f}% (+/- {std_norm_p:.2f}%)")

# Per-Source Out-of-Fold Distress Recalls
print("\n--- Per-Source Pooled Distress Recall ---")
for src in np.unique(oof_sources):
    mask = (oof_sources == src) & (oof_targets == 0)
    if np.sum(mask) > 0:
        rec = np.mean(oof_preds[mask] == 0) * 100.0
        print(f"  {src:<20}: {rec:6.2f}% ({np.sum(oof_preds[mask] == 0)} / {np.sum(mask)} clips)")

# Per-Source Pooled Aggression Recalls
print("\n--- Per-Source Pooled Aggression Recall ---")
for src in np.unique(oof_sources):
    mask = (oof_sources == src) & (oof_targets == 1)
    if np.sum(mask) > 0:
        rec = np.mean(oof_preds[mask] == 1) * 100.0
        print(f"  {src:<20}: {rec:6.2f}% ({np.sum(oof_preds[mask] == 1)} / {np.sum(mask)} clips)")

# Speech Normal False Alarm Rate
speech_norm_mask = (oof_targets == 2) & np.isin(oof_sources, ["urduspeech", "urduser", "realworld_urdu"])
speech_norm_fa = np.mean(oof_preds[speech_norm_mask] != 2) * 100.0
print(f"\nSpeech Normal False Alarm Rate: {speech_norm_fa:.2f}% ({np.sum(oof_preds[speech_norm_mask] != 2)} / {np.sum(speech_norm_mask)} clips)")

# Out-of-fold threshold sweep for high safety recall
print("\n--- Out-of-Fold Threshold Sweep for Safety Gating ---")
sweep_results = []
for t_dist in np.arange(0.15, 0.55, 0.05):
    t_preds = []
    for p in oof_probs:
        if p[0] >= t_dist:
            t_preds.append(0)
        elif p[1] >= 0.40:
            t_preds.append(1)
        else:
            t_preds.append(2)
    t_preds = np.array(t_preds)
    d_rec = recall_score(oof_targets, t_preds, labels=[0], average=None)[0] * 100.0
    n_rec = recall_score(oof_targets, t_preds, labels=[2], average=None)[0] * 100.0
    sp_fa = np.mean(t_preds[speech_norm_mask] != 2) * 100.0
    f1_m = f1_score(oof_targets, t_preds, average="macro") * 100.0
    sweep_results.append({
        "threshold": float(t_dist),
        "distress_recall": float(d_rec),
        "speech_normal_fa": float(sp_fa),
        "macro_f1": float(f1_m),
    })
    print(f"  P(Distress) >= {t_dist:.2f} -> Distress Recall: {d_rec:5.2f}% | Speech Normal FAR: {sp_fa:5.2f}% | Macro F1: {f1_m:5.2f}%")

# Save results to output
out_summary = {
    "mean_macro_f1": float(mean_f1),
    "std_macro_f1": float(std_f1),
    "mean_distress_recall": float(mean_dist),
    "std_distress_recall": float(std_dist),
    "mean_aggression_recall": float(mean_aggr),
    "std_aggression_recall": float(std_aggr),
    "mean_normal_precision": float(mean_norm_p),
    "std_normal_precision": float(std_norm_p),
    "speech_normal_fa": float(speech_norm_fa),
    "fold_metrics": fold_metrics,
    "threshold_sweep": sweep_results,
}
with open("shealert_audio_pipeline/output/stage1_metrics/enhanced_5fold_summary.json", "w") as fp:
    json.dump(out_summary, fp, indent=2)

print("\nEnhanced 5-Fold Evaluation Complete. Saved to enhanced_5fold_summary.json.")
