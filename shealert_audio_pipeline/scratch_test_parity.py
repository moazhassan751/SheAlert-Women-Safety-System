import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

PIPELINE_ROOT = Path("f:/SheAlert-Women-Safety-System/shealert_audio_pipeline")
sys.path.insert(0, str(PIPELINE_ROOT))

import config
from utils import resolve_relative_path
from models.yamnet_classifier import load_yamnet_backbone
from train_stage1_e2e import load_audio_waveform

# 1. Load Keras model components
head_path = PIPELINE_ROOT / "stage1_verification/e2e_anchor_fold2/fine_tuned_head_best.keras"
yamnet_weights_path = PIPELINE_ROOT / "stage1_verification/e2e_anchor_fold2/fine_tuned_yamnet_weights.npz"
tflite_path = PIPELINE_ROOT / "output/models/stage1_e2e_raw_fp16.tflite"

print(f"Loading Keras head from: {head_path}")
head = tf.keras.models.load_model(str(head_path))

print(f"Loading YAMNet backbone...")
yamnet = load_yamnet_backbone()
if yamnet_weights_path.exists():
    y = yamnet._yamnet
    target_vars = [v for v in y.variables if "layer14" in v.name or "layer13" in v.name]
    yamnet_trainable = [v for v in target_vars if "kernel" in v.name or "beta" in v.name]
    best_weights = np.load(str(yamnet_weights_path))
    for i, v in enumerate(yamnet_trainable):
        v.assign(best_weights[f"w_{i}"])
    print(f"Loaded {len(yamnet_trainable)} fine-tuned weights into YAMNet.")

@tf.function(input_signature=[tf.TensorSpec(shape=[48000], dtype=tf.float32)])
def keras_step(wav):
    _, embs, _ = yamnet(wav)
    mean_emb = tf.reduce_mean(embs, axis=0)
    max_emb = tf.reduce_max(embs, axis=0)
    dual_emb = tf.expand_dims(tf.concat([mean_emb, max_emb], axis=0), 0)
    return head(dual_emb, training=False)[0]

# 2. Load TFLite
print(f"Loading TFLite from: {tflite_path}")
interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
interpreter.allocate_tensors()
in_idx = interpreter.get_input_details()[0]["index"]
out_idx = interpreter.get_output_details()[0]["index"]

print(f"TFLite input details: {interpreter.get_input_details()}")
print(f"TFLite output details: {interpreter.get_output_details()}")

# 3. Test on RealWorld-Urdu (77 clips)
splits_df = pd.read_csv(PIPELINE_ROOT / "output/splits.csv")
ood_df = splits_df[splits_df["fold"] == "ood"]

print(f"\nEvaluating on {len(ood_df)} real audio clips...")
diffs = []
keras_all = []
tflite_all = []

for idx, row in ood_df.iterrows():
    abs_p = resolve_relative_path(row["filepath"])
    wav = load_audio_waveform(abs_p)
    
    k_out = keras_step(tf.constant(wav, dtype=tf.float32)).numpy()
    
    interpreter.set_tensor(in_idx, wav)
    interpreter.invoke()
    t_out = interpreter.get_tensor(out_idx)
    if t_out.ndim > 1:
        t_out = t_out[0]
        
    diff = np.abs(k_out - t_out)
    diffs.append(diff)
    keras_all.append(k_out)
    tflite_all.append(t_out)

diffs = np.array(diffs)
keras_all = np.array(keras_all)
tflite_all = np.array(tflite_all)

max_abs_diff = np.max(diffs)
mean_abs_diff = np.mean(diffs)
print(f"\n--- Results across {len(ood_df)} clips ---")
print(f"Max absolute difference : {max_abs_diff:.10f}")
print(f"Mean absolute difference: {mean_abs_diff:.10f}")
print(f"Are Keras and TFLite outputs bitwise identical? {np.array_equal(keras_all, tflite_all)}")

# Check predictions agreement
k_preds = np.argmax(keras_all, axis=1)
t_preds = np.argmax(tflite_all, axis=1)
match_rate = np.mean(k_preds == t_preds) * 100.0
print(f"Predicted class agreement: {match_rate:.2f}% ({np.sum(k_preds == t_preds)}/{len(k_preds)})")

# Print first 5 comparisons
for i in range(5):
    print(f"Clip {i}:")
    print(f"  Keras : {keras_all[i]}")
    print(f"  TFLite: {tflite_all[i]}")
    print(f"  Diff  : {diffs[i]}")
