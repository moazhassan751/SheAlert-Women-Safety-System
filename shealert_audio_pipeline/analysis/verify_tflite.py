"""Part B: TFLite model inspection and full-path latency measurement.

Writes results to stdout; does not modify any existing file.
"""

import sys
import os
import time
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

# Add pipeline root to path
PIPELINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PIPELINE))
import config

MODELS_DIR = config.OUTPUT_DIR / "models"
FP32_PATH = MODELS_DIR / "stage1_head_fp32.tflite"
FP16_PATH = MODELS_DIR / "stage1_head_fp16.tflite"


def inspect_tflite(path: Path) -> dict:
    data = path.read_bytes()
    interpreter = tf.lite.Interpreter(model_content=data)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()
    out = interpreter.get_output_details()
    # count ops
    from tensorflow.lite.python.interpreter import Interpreter
    # Use the flatbuffer to count operators
    try:
        from tflite_runtime.interpreter import Interpreter as _
    except ImportError:
        pass

    info = {
        "file": path.name,
        "file_size_bytes": len(data),
        "file_size_kb": round(len(data) / 1024, 2),
        "inputs": [],
        "outputs": [],
    }
    for d in inp:
        info["inputs"].append({
            "name": d["name"],
            "shape": d["shape"].tolist(),
            "dtype": str(d["dtype"]),
        })
    for d in out:
        info["outputs"].append({
            "name": d["name"],
            "shape": d["shape"].tolist(),
            "dtype": str(d["dtype"]),
        })

    # Determine if input is waveform or embedding
    input_shape = inp[0]["shape"]
    if len(input_shape) == 2 and input_shape[-1] in (1024, 2048):
        info["input_type"] = f"embedding vector ({input_shape[-1]}-d)"
    else:
        info["input_type"] = "raw waveform or other"

    return info


def benchmark_head_only(tflite_path: Path, n_runs=100, n_warmup=10):
    """Benchmark just the TFLite head (embedding -> probs)."""
    data = tflite_path.read_bytes()
    interp = tf.lite.Interpreter(model_content=data)
    interp.allocate_tensors()
    inp_det = interp.get_input_details()
    out_det = interp.get_output_details()
    shape = tuple(inp_det[0]["shape"])
    dummy = np.random.randn(*shape).astype(np.float32)
    
    for _ in range(n_warmup):
        interp.set_tensor(inp_det[0]["index"], dummy)
        interp.invoke()
    
    lats = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        interp.set_tensor(inp_det[0]["index"], dummy)
        interp.invoke()
        lats.append((time.perf_counter() - t0) * 1000.0)
    
    return {
        "mean_ms": round(float(np.mean(lats)), 4),
        "p95_ms": round(float(np.percentile(lats, 95)), 4),
    }


def benchmark_full_path(waveform_secs: float, tflite_path: Path, n_runs=100, n_warmup=10):
    """Benchmark full path: raw 16kHz waveform -> YAMNet embeddings (mean+max pool) -> head -> probs."""
    import kagglehub
    
    # Load YAMNet from kagglehub (local savedmodel dir is empty)
    model_path = kagglehub.model_download("google/yamnet/tensorFlow2/yamnet")
    yamnet = tf.saved_model.load(model_path)
    
    # Load TFLite head
    data = tflite_path.read_bytes()
    interp = tf.lite.Interpreter(model_content=data)
    interp.allocate_tensors()
    inp_det = interp.get_input_details()
    out_det = interp.get_output_details()
    feat_dim = inp_det[0]["shape"][-1]  # 2048
    
    # Generate waveform
    sr = 16000
    n_samples = int(waveform_secs * sr)
    np.random.seed(42)
    waveform = np.random.randn(n_samples).astype(np.float32) * 0.1
    
    # Warmup
    for _ in range(n_warmup):
        _, embeddings, _ = yamnet(waveform)
        emb_np = embeddings.numpy()
        mean_pool = emb_np.mean(axis=0, keepdims=True)
        max_pool = emb_np.max(axis=0, keepdims=True)
        if feat_dim == 2048:
            feat = np.concatenate([mean_pool, max_pool], axis=1).astype(np.float32)
        else:
            feat = mean_pool.astype(np.float32)
        interp.set_tensor(inp_det[0]["index"], feat)
        interp.invoke()
    
    # Timed runs
    lats = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _, embeddings, _ = yamnet(waveform)
        emb_np = embeddings.numpy()
        mean_pool = emb_np.mean(axis=0, keepdims=True)
        max_pool = emb_np.max(axis=0, keepdims=True)
        if feat_dim == 2048:
            feat = np.concatenate([mean_pool, max_pool], axis=1).astype(np.float32)
        else:
            feat = mean_pool.astype(np.float32)
        interp.set_tensor(inp_det[0]["index"], feat)
        interp.invoke()
        _ = interp.get_tensor(out_det[0]["index"])
        lats.append((time.perf_counter() - t0) * 1000.0)
    
    return {
        "waveform_seconds": waveform_secs,
        "mean_ms": round(float(np.mean(lats)), 3),
        "p95_ms": round(float(np.percentile(lats, 95)), 3),
    }


def main():
    print("=" * 70)
    print("PART B: TFLite Model Inspection & Full-Path Latency")
    print("=" * 70)

    for path in [FP32_PATH, FP16_PATH]:
        if not path.exists():
            print(f"  ERROR: {path} not found!")
            continue
        info = inspect_tflite(path)
        print(f"\n--- {info['file']} ---")
        print(f"  File size: {info['file_size_bytes']} bytes ({info['file_size_kb']} KB)")
        for i, inp in enumerate(info["inputs"]):
            print(f"  Input[{i}]: name={inp['name']}, shape={inp['shape']}, dtype={inp['dtype']}")
        for i, out in enumerate(info["outputs"]):
            print(f"  Output[{i}]: name={out['name']}, shape={out['shape']}, dtype={out['dtype']}")
        print(f"  Input type: {info['input_type']}")

    # Benchmark head-only
    print("\n--- Head-Only Latency (100 runs, 10 warmup) ---")
    for label, path in [("FP32", FP32_PATH), ("FP16", FP16_PATH)]:
        lat = benchmark_head_only(path)
        print(f"  {label}: mean={lat['mean_ms']:.4f} ms, p95={lat['p95_ms']:.4f} ms")

    # Full-path latency
    print("\n--- Full-Path Latency: waveform -> YAMNet -> pool -> head -> probs ---")
    for dur in [0.96, 3.0]:
        lat = benchmark_full_path(dur, FP16_PATH)
        print(f"  {dur}s waveform: mean={lat['mean_ms']:.3f} ms, p95={lat['p95_ms']:.3f} ms")

    print("\n--- Comparison with docs ---")
    print("  Docs claim '0.068 ms per prediction' for FP16 TFLite.")
    print("  That figure measures ONLY the head (embedding -> probs),")
    print("  NOT the full path (waveform -> YAMNet -> pool -> head).")
    print("  Full-path latency is dominated by YAMNet inference.")


if __name__ == "__main__":
    main()
