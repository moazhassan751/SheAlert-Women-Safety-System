import time
import numpy as np
import tensorflow as tf
import kagglehub
from pathlib import Path

model_dir = kagglehub.model_download("google/yamnet/tensorFlow2/yamnet")
tflite_path = Path("F:/SheAlert-Women-Safety-System/shealert_audio_pipeline/output/models/stage1_head_fp16.tflite")
tflite_bytes = tflite_path.read_bytes()

# Global engine warmup to ensure TensorFlow oneDNN / threadpools are initialized
print("Performing initial runtime warmup...")
dummy_yamnet = tf.saved_model.load(model_dir)
dummy_interp = tf.lite.Interpreter(model_content=tflite_bytes)
dummy_interp.allocate_tensors()
for _ in range(15):
    wf = np.random.uniform(-0.5, 0.5, size=(16000,)).astype(np.float32)
    s, e, _ = dummy_yamnet(wf)
    dummy_interp.set_tensor(dummy_interp.get_input_details()[0]["index"], np.concatenate([e.numpy().mean(axis=0, keepdims=True), e.numpy().max(axis=0, keepdims=True)], axis=1))
    dummy_interp.invoke()
del dummy_yamnet, dummy_interp

print("\n--- Benchmarking durations in order: 0.96s, 3.0s, 10.0s with clean separate instances ---")
for dur in [0.96, 3.0, 10.0]:
    yamnet = tf.saved_model.load(model_dir)
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    inp_idx = interp.get_input_details()[0]["index"]
    out_idx = interp.get_output_details()[0]["index"]

    n_samples = int(dur * 16000)
    waveform = np.random.uniform(-0.5, 0.5, size=(n_samples,)).astype(np.float32)

    def step():
        s, e, _ = yamnet(waveform)
        embs = e.numpy()
        feat = np.concatenate([np.mean(embs, axis=0, keepdims=True), np.max(embs, axis=0, keepdims=True)], axis=1).astype(np.float32)
        interp.set_tensor(inp_idx, feat)
        interp.invoke()
        return interp.get_tensor(out_idx)

    # 10 warm-ups
    for _ in range(10):
        step()

    # 100 timed runs
    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        step()
        times.append((time.perf_counter() - t0) * 1000.0)

    mean_v = np.mean(times)
    p95_v = np.percentile(times, 95)
    min_v = np.min(times)
    max_v = np.max(times)
    print(f"  Duration {dur:5.2f}s ({n_samples:6d} samples): Mean = {mean_v:6.3f} ms, p95 = {p95_v:6.3f} ms (min={min_v:6.3f}, max={max_v:6.3f})")
