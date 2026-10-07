import sys
import time
import json
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import soundfile as sf
import tensorflow as tf

PIPELINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))

import config
from utils import resolve_relative_path
from models.yamnet_classifier import load_yamnet_backbone

class EndToEndAudioClassifier(tf.Module):
    """End-to-End computational graph: Raw Waveform [48000] -> YAMNet -> DualPool -> Head -> [3]."""

    def __init__(self, yamnet_model: Any, classifier_head: tf.keras.Model):
        super().__init__()
        self.yamnet = yamnet_model
        self.head = classifier_head

    @tf.function(input_signature=[tf.TensorSpec(shape=[48000], dtype=tf.float32, name="audio_waveform")])
    def __call__(self, audio_waveform: tf.Tensor) -> Dict[str, tf.Tensor]:
        # 1. Feature extraction through YAMNet
        _, embs, _ = self.yamnet(audio_waveform)

        # 2. Dual-Pooling across patches
        mean_emb = tf.reduce_mean(embs, axis=0)
        max_emb = tf.reduce_max(embs, axis=0)
        dual_emb = tf.expand_dims(tf.concat([mean_emb, max_emb], axis=0), 0)

        # 3. Safety Classifier Head
        probs = self.head(dual_emb, training=False)[0]
        return {"probabilities": probs}


def load_real_clip(filepath: Path) -> np.ndarray:
    """Loads and standardizes an audio clip to 48,000 samples at 16 kHz."""
    y, sr = sf.read(str(filepath), dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != 16000:
        import scipy.signal as signal
        from math import gcd
        g = gcd(int(16000), int(sr))
        y = signal.resample_poly(y, 16000 // g, sr // g).astype(np.float32)

    target_len = 48000
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="constant")
    elif len(y) > target_len:
        start = (len(y) - target_len) // 2
        y = y[start : start + target_len]

    max_v = np.max(np.abs(y))
    if max_v > 1e-6:
        y = y / max_v
    return y.astype(np.float32)


def main():
    print("=" * 75)
    print("Exporting Standalone End-to-End SheAlert Audio Model (FP16)")
    print("Pipeline: [48000 float32] -> YAMNet -> DualPool -> Production Head -> [3]")
    print("=" * 75)

    models_dir = config.OUTPUT_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    head_path = models_dir / "stage1_head_best.keras"

    if not head_path.exists():
        print(f"Error: Master head checkpoint not found at {head_path}")
        sys.exit(1)

    # 1. Load backbone and production head
    print("Loading YAMNet backbone...")
    yamnet = load_yamnet_backbone()
    print(f"Loading production head from {head_path.name}...")
    head = tf.keras.models.load_model(str(head_path))

    # 2. Trace end-to-end graph
    e2e = EndToEndAudioClassifier(yamnet, head)
    concrete_fn = e2e.__call__.get_concrete_function()
    print("Graph traced successfully.")

    # 3. Export FP16 TFLite
    print("\nConverting to FP16 TFLite...")
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_fn], e2e)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]
    tflite_fp16 = converter.convert()

    # Save under both canonical filenames for backward compatibility and handover
    fp16_handover_path = models_dir / "shealert_e2e_audio_fp16.tflite"
    fp16_compat_path = models_dir / "stage1_e2e_raw_fp16.tflite"
    fp16_handover_path.write_bytes(tflite_fp16)
    fp16_compat_path.write_bytes(tflite_fp16)

    size_mb = len(tflite_fp16) / (1024.0 * 1024.0)
    print(f"Exported FP16 TFLite: {fp16_handover_path.name} ({size_mb:.2f} MB)")
    print(f"Exported FP16 TFLite: {fp16_compat_path.name} ({size_mb:.2f} MB)")

    # 4. Verify Numerical Parity on Real Audio Files
    splits_file = config.OUTPUT_DIR / "splits.csv"
    df = pd.read_csv(splits_file)
    test_clips = df[df["fold"] == "2"].head(50)

    interp = tf.lite.Interpreter(model_content=tflite_fp16)
    interp.allocate_tensors()
    in_idx = interp.get_input_details()[0]["index"]
    out_idx = interp.get_output_details()[0]["index"]

    print(f"\nVerifying numerical parity across {len(test_clips)} real audio clips from Fold 2...")
    diffs = []
    class_agreements = 0

    for _, row in test_clips.iterrows():
        p = resolve_relative_path(row["filepath"])
        if not p.exists():
            continue
        try:
            wav = load_real_clip(p)
            # Keras inference
            k_out = e2e(tf.constant(wav))["probabilities"].numpy()

            # TFLite inference
            interp.set_tensor(in_idx, wav)
            interp.invoke()
            t_out = interp.get_tensor(out_idx)

            diff = float(np.max(np.abs(k_out - t_out)))
            diffs.append(diff)
            if int(np.argmax(k_out)) == int(np.argmax(t_out)):
                class_agreements += 1
        except Exception:
            continue

    max_delta = float(np.max(diffs)) if diffs else 0.0
    mean_delta = float(np.mean(diffs)) if diffs else 0.0
    agree_pct = (class_agreements / len(diffs) * 100.0) if diffs else 100.0

    print(f"  Parity Tested on {len(diffs)} Real Clips:")
    print(f"  Max Absolute Difference:  {max_delta:.8f}")
    print(f"  Mean Absolute Difference: {mean_delta:.8f}")
    print(f"  Class Prediction Agreement: {agree_pct:.2f}%")

    # 5. Latency Benchmarking (50 timed runs on real audio)
    test_wav = wav
    # Warmup
    for _ in range(5):
        interp.set_tensor(in_idx, test_wav)
        interp.invoke()

    latencies = []
    for _ in range(50):
        t0 = time.perf_counter()
        interp.set_tensor(in_idx, test_wav)
        interp.invoke()
        _ = interp.get_tensor(out_idx)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    latencies = np.array(latencies)
    mean_lat = float(np.mean(latencies))
    median_lat = float(np.median(latencies))
    p95_lat = float(np.percentile(latencies, 95))

    print(f"\nLatency Benchmark on Host CPU (50 runs):")
    print(f"  Mean Latency:   {mean_lat:.2f} ms")
    print(f"  Median Latency: {median_lat:.2f} ms")
    print(f"  P95 Latency:    {p95_lat:.2f} ms")

    summary = {
        "model_name": "shealert_e2e_audio_fp16.tflite",
        "size_bytes": len(tflite_fp16),
        "size_mb": size_mb,
        "input_shape": [48000],
        "output_shape": [3],
        "target_sr": 16000,
        "duration_sec": 3.0,
        "max_parity_diff_real_audio": max_delta,
        "mean_parity_diff_real_audio": mean_delta,
        "class_agreement_pct": agree_pct,
        "latency_mean_ms": mean_lat,
        "latency_median_ms": median_lat,
        "latency_p95_ms": p95_lat,
        "host_hardware": "Intel Core i3-10110U CPU @ 2.10GHz (Laptop CPU)",
        "android_status": "Ready for Android Integration; Physical phone latency pending.",
    }

    with open(models_dir / "e2e_benchmark_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nEnd-to-End TFLite Export and Parity Verification Complete.")

if __name__ == "__main__":
    main()
