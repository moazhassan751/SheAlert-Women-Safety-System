"""Verify real-audio Keras/TFLite parity for the verified ridge candidate."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

import config
from models.yamnet_classifier import load_yamnet_backbone
from train_stage1_e2e import load_audio_waveform
from utils import resolve_relative_path


def main() -> int:
    head_path = PIPELINE_ROOT / "stage1_verification" / "verified_ridge" / "verified_ridge_head.keras"
    fp32_path = PIPELINE_ROOT / "stage1_verification" / "verified_ridge" / "export" / "stage1_e2e_raw_fp32.tflite"
    fp16_path = PIPELINE_ROOT / "stage1_verification" / "verified_ridge" / "export" / "stage1_e2e_raw_fp16.tflite"

    yamnet = load_yamnet_backbone()
    head = tf.keras.models.load_model(str(head_path))

    @tf.function(input_signature=[tf.TensorSpec(shape=[48000], dtype=tf.float32)])
    def keras_predict(wav):
        _, embeddings, _ = yamnet(wav)
        mean_emb = tf.reduce_mean(embeddings, axis=0)
        max_emb = tf.reduce_max(embeddings, axis=0)
        dual_emb = tf.expand_dims(tf.concat([mean_emb, max_emb], axis=0), 0)
        return head(dual_emb, training=False)[0]

    splits = pd.read_csv(config.OUTPUT_SPLITS)
    clips = splits[splits["fold"].astype(str) == "2"].copy()
    clips = clips.sample(n=min(100, len(clips)), random_state=42)

    interpreters = {}
    for name, path in (("fp32", fp32_path), ("fp16", fp16_path)):
        interpreter = tf.lite.Interpreter(model_path=str(path))
        interpreter.allocate_tensors()
        interpreters[name] = {
            "interpreter": interpreter,
            "input": interpreter.get_input_details()[0]["index"],
            "output": interpreter.get_output_details()[0]["index"],
        }

    keras_probs = []
    tflite_probs = {"fp32": [], "fp16": []}
    targets = []

    for _, row in clips.iterrows():
        path = resolve_relative_path(row["filepath"])
        wav = load_audio_waveform(path)
        keras_prob = keras_predict(tf.constant(wav, dtype=tf.float32)).numpy()
        keras_probs.append(keras_prob)
        targets.append(row["label"])

        for name in ("fp32", "fp16"):
            item = interpreters[name]
            interpreter = item["interpreter"]
            interpreter.set_tensor(item["input"], wav)
            interpreter.invoke()
            tflite_probs[name].append(interpreter.get_tensor(item["output"]).reshape(-1))

    keras_probs = np.asarray(keras_probs)
    targets_array = np.asarray(targets)
    label_to_index = {"Distress": 0, "Aggression": 1, "Normal": 2}
    targets_idx = np.asarray([label_to_index[value] for value in targets_array])
    keras_classes = np.argmax(keras_probs, axis=1)

    result = {"num_clips": len(clips), "head": str(head_path)}
    for name in ("fp32", "fp16"):
        candidate = np.asarray(tflite_probs[name])
        difference = np.abs(keras_probs - candidate)
        candidate_classes = np.argmax(candidate, axis=1)
        result[name] = {
            "max_abs_diff": float(difference.max()),
            "mean_abs_diff": float(difference.mean()),
            "class_agreement_pct": float(np.mean(keras_classes == candidate_classes) * 100.0),
            "keras_to_ground_truth_agreement_pct": float(
                np.mean(keras_classes == targets_idx) * 100.0
            ),
        }

    output = PIPELINE_ROOT / "stage1_verification" / "verified_ridge" / "real_audio_parity.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved parity report to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
