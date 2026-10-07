"""SheAlert TFLite FP16 Numerical Parity Verification Engine.

Performs an honest, reproducible parity comparison between:
1. Python Keras computational graph
2. Exported FP16 TFLite binary (stage1_e2e_raw_fp16.tflite)
3. Exported FP32 TFLite binary (stage1_e2e_raw_fp32.tflite)

Evaluated across real audio clips from the held-out validation set.
"""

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

def test_parity(num_clips: int = 100):
    print("=" * 80)
    print("SHEALERT TFLITE FP16 & FP32 NUMERICAL PARITY AUDIT")
    print("=" * 80)
    
    # 1. Load Keras fine-tuned model
    head_path = PIPELINE_ROOT / "stage1_verification/e2e_anchor_fold2/fine_tuned_head_best.keras"
    yamnet_weights_path = PIPELINE_ROOT / "stage1_verification/e2e_anchor_fold2/fine_tuned_yamnet_weights.npz"
    fp16_path = PIPELINE_ROOT / "output/models/stage1_e2e_raw_fp16.tflite"
    fp32_path = PIPELINE_ROOT / "output/models/stage1_e2e_raw_fp32.tflite"
    
    print(f"Loading Keras head: {head_path.name}")
    head = tf.keras.models.load_model(str(head_path))
    
    print("Loading YAMNet backbone...")
    yamnet = load_yamnet_backbone()
    if yamnet_weights_path.exists():
        y = yamnet._yamnet
        target_vars = [v for v in y.variables if "layer14" in v.name or "layer13" in v.name]
        trainable = [v for v in target_vars if "kernel" in v.name or "beta" in v.name]
        weights = np.load(str(yamnet_weights_path))
        for i, v in enumerate(trainable):
            v.assign(weights[f"w_{i}"])
        print(f"Assigned {len(trainable)} fine-tuned weights.")
        
    @tf.function(input_signature=[tf.TensorSpec(shape=[48000], dtype=tf.float32)])
    def keras_predict(wav):
        _, embs, _ = yamnet(wav)
        mean_emb = tf.reduce_mean(embs, axis=0)
        max_emb = tf.reduce_max(embs, axis=0)
        dual_emb = tf.expand_dims(tf.concat([mean_emb, max_emb], axis=0), 0)
        return head(dual_emb, training=False)[0]
        
    # 2. Setup TFLite Interpreters
    interp_fp16 = tf.lite.Interpreter(model_path=str(fp16_path))
    interp_fp16.allocate_tensors()
    in_16 = interp_fp16.get_input_details()[0]["index"]
    out_16 = interp_fp16.get_output_details()[0]["index"]
    
    interp_fp32 = tf.lite.Interpreter(model_path=str(fp32_path))
    interp_fp32.allocate_tensors()
    in_32 = interp_fp32.get_input_details()[0]["index"]
    out_32 = interp_fp32.get_output_details()[0]["index"]
    
    # 3. Select real audio clips from Fold 2
    splits_df = pd.read_csv(PIPELINE_ROOT / "output/splits.csv")
    f2_df = splits_df[splits_df["fold"] == "2"].sample(n=num_clips, random_state=42)
    
    k_probs = []
    t16_probs = []
    t32_probs = []
    
    print(f"\nEvaluating numerical parity across {len(f2_df)} real audio clips...")
    for idx, (_, row) in enumerate(f2_df.iterrows()):
        p = resolve_relative_path(row["filepath"])
        wav = load_audio_waveform(p)
        
        # Keras
        kp = keras_predict(tf.constant(wav, dtype=tf.float32)).numpy()
        k_probs.append(kp)
        
        # FP16 TFLite
        interp_fp16.set_tensor(in_16, wav)
        interp_fp16.invoke()
        out16 = interp_fp16.get_tensor(out_16).reshape(-1)
        t16_probs.append(out16)
        
        # FP32 TFLite
        interp_fp32.set_tensor(in_32, wav)
        interp_fp32.invoke()
        out32 = interp_fp32.get_tensor(out_32).reshape(-1)
        t32_probs.append(out32)
        
    k_probs = np.array(k_probs)
    t16_probs = np.array(t16_probs)
    t32_probs = np.array(t32_probs)
    
    # Compute metrics for FP16
    diff_fp16 = np.abs(k_probs - t16_probs)
    max_ad_16 = float(np.max(diff_fp16))
    mean_ad_16 = float(np.mean(diff_fp16))
    
    # Compute metrics for FP32
    diff_fp32 = np.abs(k_probs - t32_probs)
    max_ad_32 = float(np.max(diff_fp32))
    mean_ad_32 = float(np.mean(diff_fp32))
    
    # Class agreement
    k_class = np.argmax(k_probs, axis=1)
    t16_class = np.argmax(t16_probs, axis=1)
    t32_class = np.argmax(t32_probs, axis=1)
    
    agree_16 = float(np.mean(k_class == t16_class) * 100.0)
    agree_32 = float(np.mean(k_class == t32_class) * 100.0)
    
    # Non-saturated clips analysis
    non_saturated_mask = (k_probs[:, 0] > 0.01) & (k_probs[:, 0] < 0.99)
    n_non_sat = int(np.sum(non_saturated_mask))
    
    print("\n--- RESULTS SUMMARY ---")
    print(f"Evaluated clips: {len(f2_df)}")
    print(f"Non-saturated clips (0.01 < P(Distress) < 0.99): {n_non_sat}/{len(f2_df)} ({n_non_sat/len(f2_df)*100:.1f}%)")
    
    print("\n1. FP16 TFLite Parity vs Keras:")
    print(f"   * Maximum Absolute Difference : {max_ad_16:.10f}")
    print(f"   * Mean Absolute Difference    : {mean_ad_16:.10f}")
    print(f"   * Predicted Class Agreement   : {agree_16:.2f}%")
    print(f"   * Bitwise Identical           : {np.array_equal(k_probs, t16_probs)}")
    
    print("\n2. FP32 TFLite Parity vs Keras:")
    print(f"   * Maximum Absolute Difference : {max_ad_32:.10f}")
    print(f"   * Mean Absolute Difference    : {mean_ad_32:.10f}")
    print(f"   * Predicted Class Agreement   : {agree_32:.2f}%")
    print(f"   * Bitwise Identical           : {np.array_equal(k_probs, t32_probs)}")
    
    if n_non_sat > 0:
        ns_diff_16 = diff_fp16[non_saturated_mask]
        print(f"\n3. Parity on Non-Saturated Clips (N={n_non_sat}):")
        print(f"   * Max Abs Diff (FP16): {np.max(ns_diff_16):.10f}")
        print(f"   * Mean Abs Diff (FP16): {np.mean(ns_diff_16):.10f}")
        for idx in np.where(non_saturated_mask)[0][:5]:
            print(f"   Clip {idx}:")
            print(f"     Keras : {k_probs[idx]}")
            print(f"     TFLite: {t16_probs[idx]}")
            print(f"     Diff  : {diff_fp16[idx]}")
    else:
        print("\nNote: Almost all clips had saturated outputs (near 0 or 1), which makes differences round to 0.")

    # Save parity report
    parity_summary = {
        "num_clips": len(f2_df),
        "fp16": {
            "max_abs_diff": max_ad_16,
            "mean_abs_diff": mean_ad_16,
            "class_agreement_pct": agree_16,
            "bitwise_identical": bool(np.array_equal(k_probs, t16_probs)),
        },
        "fp32": {
            "max_abs_diff": max_ad_32,
            "mean_abs_diff": mean_ad_32,
            "class_agreement_pct": agree_32,
            "bitwise_identical": bool(np.array_equal(k_probs, t32_probs)),
        },
        "non_saturated_count": n_non_sat,
    }
    
    import json
    out_json = PIPELINE_ROOT / "output/stage1_metrics/tflite_real_parity_audit.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(parity_summary, f, indent=2)
    print(f"\nSaved parity audit to: {out_json}")
    
    return parity_summary

if __name__ == "__main__":
    test_parity()
