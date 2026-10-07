import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix, f1_score, recall_score, precision_score

PIPELINE_ROOT = Path("f:/SheAlert-Women-Safety-System/shealert_audio_pipeline")
sys.path.insert(0, str(PIPELINE_ROOT))

import config
from utils import resolve_relative_path
from models.yamnet_classifier import load_yamnet_backbone, LABEL_TO_INDEX
from train_stage1_e2e import load_audio_waveform, get_problematic_filenames, prepare_datasets

# 1. Load splits and Condition 3 label rules (same as train_stage1_e2e.py)
splits_df = pd.read_csv(PIPELINE_ROOT / "output/splits.csv")
anxious_only, drop_set = get_problematic_filenames()
train_recs, val_recs = prepare_datasets(splits_df, "2", anxious_only, drop_set)
print(f"Validation clips in Fold 2 (Condition 3): {len(val_recs)}")

# Load frozen YAMNet and head
print("Loading baseline model...")
yamnet_base = load_yamnet_backbone()
head_base = tf.keras.models.load_model(str(PIPELINE_ROOT / "output/models/stage1_head_best.keras"))

# Load fine-tuned YAMNet and head
print("Loading fine-tuned model...")
yamnet_ft = load_yamnet_backbone()
ft_weights_path = PIPELINE_ROOT / "stage1_verification/e2e_anchor_fold2/fine_tuned_yamnet_weights.npz"
if ft_weights_path.exists():
    y = yamnet_ft._yamnet
    target_vars = [v for v in y.variables if "layer14" in v.name or "layer13" in v.name]
    trainable = [v for v in target_vars if "kernel" in v.name or "beta" in v.name]
    weights = np.load(str(ft_weights_path))
    for i, v in enumerate(trainable):
        v.assign(weights[f"w_{i}"])
    print("Fine-tuned YAMNet weights assigned.")
head_ft = tf.keras.models.load_model(str(PIPELINE_ROOT / "stage1_verification/e2e_anchor_fold2/fine_tuned_head_best.keras"))

@tf.function(input_signature=[tf.TensorSpec(shape=[48000], dtype=tf.float32)])
def eval_base(wav):
    _, embs, _ = yamnet_base(wav)
    mean_emb = tf.reduce_mean(embs, axis=0)
    max_emb = tf.reduce_max(embs, axis=0)
    dual_emb = tf.expand_dims(tf.concat([mean_emb, max_emb], axis=0), 0)
    return head_base(dual_emb, training=False)[0]

@tf.function(input_signature=[tf.TensorSpec(shape=[48000], dtype=tf.float32)])
def eval_ft(wav):
    _, embs, _ = yamnet_ft(wav)
    mean_emb = tf.reduce_mean(embs, axis=0)
    max_emb = tf.reduce_max(embs, axis=0)
    dual_emb = tf.expand_dims(tf.concat([mean_emb, max_emb], axis=0), 0)
    return head_ft(dual_emb, training=False)[0]

print("Evaluating both models on Fold 2 validation set...")
targets = []
sources = []
base_probs = []
ft_probs = []

for idx, rec in enumerate(val_recs):
    abs_p = resolve_relative_path(rec["filepath"])
    if not abs_p.exists():
        continue
    wav = load_audio_waveform(abs_p)
    wav_t = tf.constant(wav, dtype=tf.float32)
    
    bp = eval_base(wav_t).numpy()
    fp = eval_ft(wav_t).numpy()
    
    targets.append(rec["label_idx"])
    sources.append(rec["source_dataset"])
    base_probs.append(bp)
    ft_probs.append(fp)
    if (idx + 1) % 500 == 0:
        print(f"  {idx+1}/{len(val_recs)} clips processed...")

targets = np.array(targets)
sources = np.array(sources)
base_probs = np.array(base_probs)
ft_probs = np.array(ft_probs)

print(f"Successfully processed {len(targets)} clips.")

# Save evaluation arrays for fast analysis
np.savez_compressed(
    PIPELINE_ROOT / "stage1_verification/e2e_anchor_fold2/matched_far_eval.npz",
    targets=targets,
    sources=sources,
    base_probs=base_probs,
    ft_probs=ft_probs,
)
print("Saved matched_far_eval.npz.")
