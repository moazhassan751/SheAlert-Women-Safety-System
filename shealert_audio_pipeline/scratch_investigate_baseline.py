import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score, precision_score

PIPELINE_ROOT = Path("f:/SheAlert-Women-Safety-System/shealert_audio_pipeline")
sys.path.insert(0, str(PIPELINE_ROOT))

# 1. Load cached embeddings for Fold 2
data = np.load(PIPELINE_ROOT / "output/cached_embeddings/fold_2.npz", allow_pickle=True)
mean_embs = data["mean_embeddings"]
max_embs = data["max_embeddings"]
labels = data["labels"]
sources = data["source_datasets"]
filepaths = data["filepaths"]
features = np.concatenate([mean_embs, max_embs], axis=1)

print(f"Loaded fold_2.npz: {features.shape[0]} clips, feature shape {features.shape}")

# 2. Load stage1_head_best.keras
head_path = PIPELINE_ROOT / "output/models/stage1_head_best.keras"
model = tf.keras.models.load_model(str(head_path))

# 3. Predict on cached embeddings
probs = model.predict(features, verbose=0)
preds = np.argmax(probs, axis=1)

macro_f1 = f1_score(labels, preds, average="macro") * 100.0
d_rec = recall_score(labels, preds, labels=[0], average=None)[0] * 100.0
a_rec = recall_score(labels, preds, labels=[1], average=None)[0] * 100.0
n_rec = recall_score(labels, preds, labels=[2], average=None)[0] * 100.0
cm = confusion_matrix(labels, preds, labels=[0, 1, 2])

print("\n--- Evaluation of stage1_head_best.keras on Fold 2 CACHED EMBEDDINGS (original labels) ---")
print(f"Total clips: {len(labels)}")
print(f"Macro F1: {macro_f1:.2f}%")
print(f"Distress Recall: {d_rec:.2f}%")
print(f"Aggression Recall: {a_rec:.2f}%")
print(f"Normal Recall: {n_rec:.2f}%")
print(f"Confusion Matrix:\n{cm}")

speech_mask = (labels == 2) & np.isin(sources, ["urduspeech", "urduser", "realworld_urdu"])
if np.sum(speech_mask) > 0:
    speech_fa = np.mean(preds[speech_mask] != 2) * 100.0
    print(f"Speech Normal False Alarm Rate: {speech_fa:.2f}% ({np.sum(preds[speech_mask] != 2)}/{np.sum(speech_mask)})")

# 4. Now what if we apply Condition 3 (drop ambiguous, re-label anxious to normal)?
suspect_path = PIPELINE_ROOT / "label_check/suspect_rows.csv"
multi_path = PIPELINE_ROOT / "label_check/multi_match_rows.csv"
import pandas as pd

if suspect_path.exists() and multi_path.exists():
    df_sus = pd.read_csv(suspect_path)
    df_multi = pd.read_csv(multi_path)
    anxious_only = set(df_sus[df_sus["suspect_reason"] == "distress_only_anxious"]["clip_filename"])
    threat_only = set(df_sus[df_sus["suspect_reason"] == "aggression_only_threat"]["clip_filename"])
    multi_only = set(df_multi["clip_filename"])
    drop_set = threat_only.union(multi_only)
    
    keep_indices = []
    c3_labels = []
    for i, fp in enumerate(filepaths):
        fn = Path(fp).name
        if fn in drop_set:
            continue
        keep_indices.append(i)
        lbl = labels[i]
        if fn in anxious_only:
            lbl = 2 # re-labeled to Normal
        c3_labels.append(lbl)
    
    c3_features = features[keep_indices]
    c3_labels = np.array(c3_labels)
    c3_sources = sources[keep_indices]
    
    c3_probs = model.predict(c3_features, verbose=0)
    c3_preds = np.argmax(c3_probs, axis=1)
    
    c3_f1 = f1_score(c3_labels, c3_preds, average="macro") * 100.0
    c3_d = recall_score(c3_labels, c3_preds, labels=[0], average=None)[0] * 100.0
    c3_a = recall_score(c3_labels, c3_preds, labels=[1], average=None)[0] * 100.0
    c3_n = recall_score(c3_labels, c3_preds, labels=[2], average=None)[0] * 100.0
    c3_cm = confusion_matrix(c3_labels, c3_preds, labels=[0, 1, 2])
    
    print("\n--- Evaluation of stage1_head_best.keras on Fold 2 CACHED EMBEDDINGS (Condition 3 labels) ---")
    print(f"Total clips: {len(c3_labels)}")
    print(f"Macro F1: {c3_f1:.2f}%")
    print(f"Distress Recall: {c3_d:.2f}%")
    print(f"Aggression Recall: {c3_a:.2f}%")
    print(f"Normal Recall: {c3_n:.2f}%")
    print(f"Confusion Matrix:\n{c3_cm}")
    
    c3_speech_mask = (c3_labels == 2) & np.isin(c3_sources, ["urduspeech", "urduser", "realworld_urdu"])
    if np.sum(c3_speech_mask) > 0:
        c3_speech_fa = np.mean(c3_preds[c3_speech_mask] != 2) * 100.0
        print(f"Speech Normal False Alarm Rate: {c3_speech_fa:.2f}% ({np.sum(c3_preds[c3_speech_mask] != 2)}/{np.sum(c3_speech_mask)})")
