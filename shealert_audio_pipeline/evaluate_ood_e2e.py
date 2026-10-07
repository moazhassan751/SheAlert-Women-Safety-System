"""SheAlert Out-Of-Distribution (OOD) Evaluation Engine for Fine-Tuned End-to-End Model (FR-4.4, LM-5).

Evaluates the fine-tuned YAMNet model and exported standalone FP16 TFLite binary
on the held-out RealWorld-Urdu benchmark (77 unconstrained smartphone recordings)
to quantify zero-shot cross-corpus domain resilience and real-world Urdu generalization.
"""

import sys
import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Ensure pipeline root is in sys.path
PIPELINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))

import config
from utils import resolve_relative_path
from models.yamnet_classifier import load_yamnet_backbone, LABEL_TO_INDEX, INDEX_TO_LABEL, NUM_CLASSES
from train_stage1_e2e import load_audio_waveform


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Fine-Tuned E2E Model & TFLite on OOD RealWorld-Urdu.")
    parser.add_argument(
        "--splits-file",
        type=Path,
        default=config.OUTPUT_DIR / "splits.csv",
        help="Path to splits.csv containing OOD partition.",
    )
    parser.add_argument(
        "--head-path",
        type=Path,
        default=PIPELINE_ROOT / "stage1_verification" / "e2e_anchor_fold2" / "fine_tuned_head_best.keras",
        help="Path to fine-tuned Keras head checkpoint.",
    )
    parser.add_argument(
        "--yamnet-weights",
        type=Path,
        default=PIPELINE_ROOT / "stage1_verification" / "e2e_anchor_fold2" / "fine_tuned_yamnet_weights.npz",
        help="Path to fine-tuned YAMNet backbone weights (.npz).",
    )
    parser.add_argument(
        "--tflite-path",
        type=Path,
        default=config.OUTPUT_DIR / "models" / "stage1_e2e_raw_fp16.tflite",
        help="Path to standalone FP16 TFLite model.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUTPUT_DIR / "stage1_metrics",
        help="Directory to save OOD evaluation reports.",
    )
    return parser.parse_args()


def evaluate_tflite(tflite_path: Path, waveforms: List[np.ndarray]) -> np.ndarray:
    """Runs inference across raw waveforms using TFLite Interpreter."""
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_idx = interpreter.get_input_details()[0]["index"]
    out_idx = interpreter.get_output_details()[0]["index"]

    all_probs = []
    for wav in waveforms:
        interpreter.set_tensor(in_idx, wav)
        interpreter.invoke()
        probs = interpreter.get_tensor(out_idx)
        if probs.ndim > 1:
            probs = probs[0]
        all_probs.append(probs)
    return np.array(all_probs)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("SheAlert Out-Of-Distribution (OOD) Benchmark: RealWorld-Urdu (77 clips)")
    print("=" * 75)

    # 1. Load OOD clips from splits.csv
    df = pd.read_csv(args.splits_file)
    ood_df = df[df["fold"] == "ood"].copy()
    print(f"Loaded OOD partition: {len(ood_df)} clips.")

    waveforms = []
    targets = []
    valid_records = []

    for _, row in ood_df.iterrows():
        abs_p = resolve_relative_path(row["filepath"])
        if not abs_p.exists():
            continue
        try:
            wav = load_audio_waveform(abs_p)
            waveforms.append(wav)
            targets.append(LABEL_TO_INDEX[row["label"]])
            valid_records.append(row.to_dict())
        except Exception as e:
            print(f"Warning: Failed loading {abs_p}: {e}")

    targets = np.array(targets)
    print(f"Successfully loaded and standardized {len(waveforms)} raw audio waveforms (16 kHz, 3.0s).")

    # 2. Evaluate Fine-Tuned Keras End-to-End Model
    print("\n[1/2] Evaluating Fine-Tuned Keras End-to-End Model...")
    yamnet = load_yamnet_backbone()
    if args.yamnet_weights.exists():
        y = yamnet._yamnet
        target_vars = [v for v in y.variables if "layer14" in v.name or "layer13" in v.name]
        yamnet_trainable = [v for v in target_vars if "kernel" in v.name or "beta" in v.name]
        best_weights = np.load(str(args.yamnet_weights))
        for i, v in enumerate(yamnet_trainable):
            v.assign(best_weights[f"w_{i}"])
        print(f"  Applied fine-tuned weights to {len(yamnet_trainable)} backbone tensors.")

    head = tf.keras.models.load_model(str(args.head_path))

    @tf.function(input_signature=[tf.TensorSpec(shape=[48000], dtype=tf.float32)])
    def keras_eval_step(wav):
        _, embs, _ = yamnet(wav)
        mean_emb = tf.reduce_mean(embs, axis=0)
        max_emb = tf.reduce_max(embs, axis=0)
        dual_emb = tf.expand_dims(tf.concat([mean_emb, max_emb], axis=0), 0)
        return head(dual_emb, training=False)

    keras_probs = []
    for wav in waveforms:
        probs = keras_eval_step(tf.constant(wav, dtype=tf.float32)).numpy()[0]
        keras_probs.append(probs)
    keras_probs = np.array(keras_probs)

    # 3. Evaluate Exported Standalone FP16 TFLite Model
    print("\n[2/2] Evaluating Exported FP16 TFLite Model...")
    tflite_probs = evaluate_tflite(args.tflite_path, waveforms)
    tflite_preds = np.argmax(tflite_probs, axis=1)

    max_delta = float(np.max(np.abs(keras_probs - tflite_probs)))
    print(f"  Keras vs TFLite Max Discrepancy: {max_delta:.8f} (Parity Pass: {max_delta < 1e-3})")

    # 4. Compute Metrics
    present_classes = sorted(list(set(targets)))
    present_names = [INDEX_TO_LABEL[c] for c in present_classes]

    report = classification_report(
        targets,
        tflite_preds,
        labels=present_classes,
        target_names=present_names,
        output_dict=True,
        zero_division=0,
    )
    acc = accuracy_score(targets, tflite_preds)
    conf_mat = confusion_matrix(targets, tflite_preds, labels=[0, 1, 2]).tolist()

    report_text = f"""===========================================================================
SheAlert Out-Of-Distribution (OOD) Benchmark Report (FR-4.4, LM-5)
===========================================================================
Dataset               : RealWorld-Urdu (Zero-Shot Unconstrained Field Recordings)
Evaluated Artifact    : {args.tflite_path.name} (FP16 Quantized Standalone TFLite)
Total OOD Samples     : {len(targets)} clips (38 Aggression, 39 Normal)
Overall Accuracy      : {acc*100:.2f}%
Numerical Parity Delta: {max_delta:.8f}

Per-Class Performance:
---------------------------------------------------------------------------
Class        | Precision | Recall    | F1-Score  | Support
---------------------------------------------------------------------------
Aggression   | {report['Aggression']['precision']*100:8.2f}% | {report['Aggression']['recall']*100:8.2f}% | {report['Aggression']['f1-score']*100:8.2f}% | {int(report['Aggression']['support']):7d}
Normal       | {report['Normal']['precision']*100:8.2f}% | {report['Normal']['recall']*100:8.2f}% | {report['Normal']['f1-score']*100:8.2f}% | {int(report['Normal']['support']):7d}
---------------------------------------------------------------------------
Macro Avg    | {report['macro avg']['precision']*100:8.2f}% | {report['macro avg']['recall']*100:8.2f}% | {report['macro avg']['f1-score']*100:8.2f}% | {len(targets):7d}

Confusion Matrix (Rows=Ground Truth, Cols=Predicted: [0=Distress, 1=Aggression, 2=Normal]):
  Distress (0)   : {conf_mat[0]} (Note: RealWorld-Urdu has 0 distress clips)
  Aggression (1) : {conf_mat[1]}
  Normal (2)     : {conf_mat[2]}
===========================================================================
"""
    print("\n" + report_text)

    # Save reports
    report_file = args.output_dir / "ood_evaluation_e2e.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report_text)

    json_file = args.output_dir / "ood_evaluation_e2e.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump({
            "dataset": "RealWorld-Urdu",
            "model": str(args.tflite_path.name),
            "num_samples": len(targets),
            "accuracy": acc,
            "max_parity_delta": max_delta,
            "classification_report": report,
            "confusion_matrix": conf_mat,
        }, f, indent=2)

    print(f"Saved OOD report to: {report_file}")
    print(f"Saved OOD JSON data to: {json_file}")


if __name__ == "__main__":
    main()
