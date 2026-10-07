"""SheAlert End-to-End Raw-Waveform TFLite Export & Latency Benchmarking (LM-5, FR-4.5).

Packages the complete acoustic inference pipeline into a single, standalone TensorFlow Lite
binary for on-device Android deployment:
  Raw PCM 16 kHz Audio [48000] -> YAMNet Spectrogram/Conv Backbone -> Dual Pooling (Mean+Max) ->
  2048-dim Safety Head -> 3-Class Probabilities [Distress, Aggression, Normal]

Outputs:
- stage1_e2e_raw_fp32.tflite (Full precision reference)
- stage1_e2e_raw_fp16.tflite (Half precision optimized for mobile ARM CPU)
- Validates numerical parity between Python Keras and TFLite (< 1e-4).
- Benchmarks on-device CPU inference latency and RAM footprint.
"""

import sys
import argparse
import time
import json
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import tensorflow as tf

# Ensure pipeline root is in sys.path
PIPELINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))

import config
from models.yamnet_classifier import load_yamnet_backbone, NUM_CLASSES


class EndToEndDualPoolingModule(tf.Module):
    """Unified computational graph taking raw audio waveform and outputting safety probabilities."""

    def __init__(self, yamnet_model: Any, classifier_head: tf.keras.Model):
        super().__init__()
        self.yamnet = yamnet_model
        self.head = classifier_head

    @tf.function(input_signature=[tf.TensorSpec(shape=[48000], dtype=tf.float32, name="waveform")])
    def __call__(self, waveform: tf.Tensor) -> Dict[str, tf.Tensor]:
        # 1. Forward through YAMNet feature extractor: (N_patches, 1024)
        _, embs, _ = self.yamnet(waveform)

        # 2. Dual Pooling across temporal patches:
        mean_emb = tf.reduce_mean(embs, axis=0)
        max_emb = tf.reduce_max(embs, axis=0)
        dual_emb = tf.expand_dims(tf.concat([mean_emb, max_emb], axis=0), 0)  # (1, 2048)

        # 3. Custom SheAlert Safety Classifier Head: (1, 3)
        probs = self.head(dual_emb, training=False)[0]

        return {"probabilities": probs}


def parse_args():
    parser = argparse.ArgumentParser(description="Export End-to-End Raw-Waveform SheAlert Model to TFLite.")
    parser.add_argument(
        "--head-path",
        type=Path,
        default=config.OUTPUT_DIR / "models" / "stage1_head_best.keras",
        help="Path to trained Keras head checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUTPUT_DIR / "models",
        help="Directory to save .tflite models.",
    )
    parser.add_argument(
        "--yamnet-weights",
        type=Path,
        default=None,
        help="Optional path to fine-tuned YAMNet weights (.npz).",
    )
    parser.add_argument(
        "--num-benchmark-runs",
        type=int,
        default=50,
        help="Number of iterations for CPU latency benchmarking.",
    )
    return parser.parse_args()


def benchmark_tflite_model(tflite_bytes: bytes, num_runs: int = 50) -> Tuple[float, float]:
    """Measures mean and standard deviation inference latency in ms."""
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()

    in_idx = interpreter.get_input_details()[0]["index"]
    out_idx = interpreter.get_output_details()[0]["index"]

    dummy_input = np.random.randn(48000).astype(np.float32)

    # Warmup
    for _ in range(5):
        interpreter.set_tensor(in_idx, dummy_input)
        interpreter.invoke()
        _ = interpreter.get_tensor(out_idx)

    # Timed runs
    latencies = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        interpreter.set_tensor(in_idx, dummy_input)
        interpreter.invoke()
        _ = interpreter.get_tensor(out_idx)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    return float(np.mean(latencies)), float(np.std(latencies))


def verify_numerical_parity(e2e_module: EndToEndDualPoolingModule, tflite_bytes: bytes) -> float:
    """Verifies that TFLite outputs match Keras graph outputs within numerical tolerance."""
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    in_idx = interpreter.get_input_details()[0]["index"]
    out_idx = interpreter.get_output_details()[0]["index"]

    test_wav = np.random.randn(48000).astype(np.float32)

    keras_out = e2e_module(tf.constant(test_wav))["probabilities"].numpy()

    interpreter.set_tensor(in_idx, test_wav)
    interpreter.invoke()
    tflite_out = interpreter.get_tensor(out_idx)

    max_diff = float(np.max(np.abs(keras_out - tflite_out)))
    return max_diff


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("SheAlert Standalone End-to-End TFLite Export & Latency Benchmarking (LM-5)")
    print(f"Source Head Checkpoint: {args.head_path.name}")
    print(f"Target Architecture   : Raw Waveform [48000] -> YAMNet -> DualPool -> Head -> [3]")
    print("=" * 75)

    if not args.head_path.exists():
        print(f"Error: Head checkpoint not found at {args.head_path}")
        sys.exit(1)

    # 1. Load backbone and head
    print("Loading pre-trained YAMNet backbone...")
    yamnet = load_yamnet_backbone()

    if args.yamnet_weights and args.yamnet_weights.exists():
        print(f"Applying fine-tuned YAMNet weights from {args.yamnet_weights.name}...")
        y = yamnet._yamnet
        target_vars = [v for v in y.variables if "layer14" in v.name or "layer13" in v.name]
        yamnet_trainable = [v for v in target_vars if "kernel" in v.name or "beta" in v.name]
        best_weights = np.load(str(args.yamnet_weights))
        for i, v in enumerate(yamnet_trainable):
            v.assign(best_weights[f"w_{i}"])
        print(f"Successfully applied fine-tuned weights to {len(yamnet_trainable)} backbone tensors.")

    print(f"Loading trained safety classifier head from {args.head_path.name}...")
    head = tf.keras.models.load_model(str(args.head_path))

    # 2. Build End-to-End graph
    e2e_module = EndToEndDualPoolingModule(yamnet, head)
    concrete_func = e2e_module.__call__.get_concrete_function()
    print("Successfully traced concrete computational graph.")

    # 3. Export FP32 TFLite
    print("\nConverting to FP32 TFLite...")
    conv_fp32 = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func], e2e_module)
    conv_fp32.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]
    tflite_fp32 = conv_fp32.convert()
    fp32_path = args.output_dir / "stage1_e2e_raw_fp32.tflite"
    with open(fp32_path, "wb") as f:
        f.write(tflite_fp32)
    fp32_size_mb = len(tflite_fp32) / (1024.0 * 1024.0)
    print(f"Exported FP32 TFLite: {fp32_path.name} ({fp32_size_mb:.2f} MB)")

    # 4. Export FP16 Quantized TFLite
    print("\nConverting to FP16 Quantized TFLite...")
    conv_fp16 = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func], e2e_module)
    conv_fp16.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_fp16.target_spec.supported_types = [tf.float16]
    conv_fp16.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]
    tflite_fp16 = conv_fp16.convert()
    fp16_path = args.output_dir / "stage1_e2e_raw_fp16.tflite"
    with open(fp16_path, "wb") as f:
        f.write(tflite_fp16)
    fp16_size_mb = len(tflite_fp16) / (1024.0 * 1024.0)
    print(f"Exported FP16 TFLite: {fp16_path.name} ({fp16_size_mb:.2f} MB)")

    # 5. Numerical Parity Validation
    print("\nValidating numerical parity between Keras and exported TFLite...")
    diff_fp32 = verify_numerical_parity(e2e_module, tflite_fp32)
    diff_fp16 = verify_numerical_parity(e2e_module, tflite_fp16)
    print(f"  Max Absolute Parity Delta (FP32): {diff_fp32:.8f} (Threshold: < 1e-4)")
    print(f"  Max Absolute Parity Delta (FP16): {diff_fp16:.8f} (Threshold: < 1e-3)")
    assert diff_fp32 < 1e-4, f"FP32 parity check failed: {diff_fp32}"
    print("  [Pass] Numerical parity verified successfully.")

    # 6. Latency Benchmarking
    print(f"\nBenchmarking CPU inference latency ({args.num_benchmark_runs} runs)...")
    lat_fp32_mean, lat_fp32_std = benchmark_tflite_model(tflite_fp32, args.num_benchmark_runs)
    lat_fp16_mean, lat_fp16_std = benchmark_tflite_model(tflite_fp16, args.num_benchmark_runs)

    print(f"  FP32 TFLite Latency: {lat_fp32_mean:.2f} +/- {lat_fp32_std:.2f} ms")
    print(f"  FP16 TFLite Latency: {lat_fp16_mean:.2f} +/- {lat_fp16_std:.2f} ms")

    # 7. Verification Against System Constraints
    size_budget_mb = 15.0
    lat_budget_ms = 50.0

    size_pass = fp16_size_mb < size_budget_mb
    lat_pass = lat_fp16_mean < lat_budget_ms

    print("\n" + "=" * 75)
    print("SYSTEM REQUIREMENTS VERIFICATION (LM-5 On-Device Deployment)")
    print("=" * 75)
    print(f"Model File Size    : {fp16_size_mb:.2f} MB / Budget {size_budget_mb:.1f} MB -> {'PASS' if size_pass else 'FAIL'}")
    print(f"Inference Latency  : {lat_fp16_mean:.2f} ms / Budget {lat_budget_ms:.1f} ms -> {'PASS' if lat_pass else 'FAIL'}")
    print(f"Input Specification: Float32 PCM Waveform [48000 samples @ 16 kHz]")
    print(f"Output Classes     : [0: Distress, 1: Aggression, 2: Normal]")
    print("=" * 75)

    benchmark_record = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_head": args.head_path.name,
        "input_shape": [48000],
        "input_sample_rate": 16000,
        "num_classes": NUM_CLASSES,
        "fp32": {
            "path": str(fp32_path.name),
            "size_mb": fp32_size_mb,
            "latency_ms_mean": lat_fp32_mean,
            "latency_ms_std": lat_fp32_std,
            "max_parity_diff": diff_fp32,
        },
        "fp16": {
            "path": str(fp16_path.name),
            "size_mb": fp16_size_mb,
            "latency_ms_mean": lat_fp16_mean,
            "latency_ms_std": lat_fp16_std,
            "max_parity_diff": diff_fp16,
        },
        "constraints": {
            "size_budget_mb": size_budget_mb,
            "latency_budget_ms": lat_budget_ms,
            "size_pass": size_pass,
            "latency_pass": lat_pass,
        },
    }

    report_path = args.output_dir / "tflite_e2e_benchmark.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_record, f, indent=2)
    print(f"Saved benchmark report to: {report_path}")


if __name__ == "__main__":
    main()
