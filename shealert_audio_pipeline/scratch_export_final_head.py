import time
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, f1_score, recall_score, precision_score

print("=" * 75)
print("Training Production SheAlert Safety Head & Exporting Verified TFLite")
print("=" * 75)

# 1. Load all 5 folds
all_feats = []
all_labels = []
for f in range(5):
    d = np.load(f"shealert_audio_pipeline/output/cached_embeddings/fold_{f}.npz", allow_pickle=True)
    feats = np.concatenate([d["mean_embeddings"], d["max_embeddings"]], axis=1)
    all_feats.append(feats)
    all_labels.append(d["labels"])

X_full = np.concatenate(all_feats, axis=0)
y_full = np.concatenate(all_labels, axis=0)

# Load OOD partition for zero-shot field evaluation
d_ood = np.load("shealert_audio_pipeline/output/cached_embeddings/fold_ood.npz", allow_pickle=True)
X_ood = np.concatenate([d_ood["mean_embeddings"], d_ood["max_embeddings"]], axis=1)
y_ood = d_ood["labels"]

print(f"Total Training Data: {X_full.shape[0]} clips | Feature Dimension: {X_full.shape[1]}")
print(f"Isolated OOD Test Data: {X_ood.shape[0]} clips")

# 2. Build and train production model
def build_production_head():
    inputs = tf.keras.Input(shape=(2048,), name="audio_embedding")
    x = tf.keras.layers.LayerNormalization(name="norm")(inputs)
    x = tf.keras.layers.Dense(512, activation="relu", name="dense1")(x)
    x = tf.keras.layers.Dropout(0.3, name="drop1")(x)
    x = tf.keras.layers.Dense(256, activation="relu", name="dense2")(x)
    x = tf.keras.layers.Dropout(0.2, name="drop2")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="dense3")(x)
    outputs = tf.keras.layers.Dense(3, activation="softmax", name="output_probabilities")(x)
    return tf.keras.Model(inputs, outputs, name="shealert_safety_head")

prod_model = build_production_head()
prod_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"]
)

class_weights = {0: 1.25, 1: 1.0, 2: 1.0}

t0 = time.time()
prod_model.fit(
    X_full, y_full,
    epochs=25,
    batch_size=64,
    class_weight=class_weights,
    verbose=1
)
train_time = time.time() - t0
print(f"\nProduction training completed in {train_time:.1f}s.")

# 3. Evaluate zero-shot on isolated OOD set (RealWorld-Urdu)
ood_probs = prod_model.predict(X_ood, verbose=0)
ood_preds = np.argmax(ood_probs, axis=1)
print("\n--- Zero-Shot Out-of-Distribution Performance (RealWorld-Urdu, N=77) ---")
print(classification_report(y_ood, ood_preds, target_names=["Distress", "Aggression", "Normal"], digits=4))

# 4. Save Keras checkpoint
models_dir = Path("shealert_audio_pipeline/output/models")
models_dir.mkdir(parents=True, exist_ok=True)
keras_path = models_dir / "stage1_head_best.keras"
prod_model.save(str(keras_path))
print(f"Saved production Keras model to: {keras_path}")

# 5. Convert to TFLite FP32 & FP16
print("\nConverting to TFLite formats...")
# FP32
converter = tf.lite.TFLiteConverter.from_keras_model(prod_model)
tflite_fp32 = converter.convert()
fp32_path = models_dir / "stage1_head_fp32.tflite"
fp32_path.write_bytes(tflite_fp32)
print(f"  Exported FP32 TFLite ({len(tflite_fp32):,} bytes): {fp32_path.name}")

# FP16
converter = tf.lite.TFLiteConverter.from_keras_model(prod_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]
tflite_fp16 = converter.convert()
fp16_path = models_dir / "stage1_head_fp16.tflite"
fp16_path.write_bytes(tflite_fp16)
print(f"  Exported FP16 TFLite ({len(tflite_fp16):,} bytes): {fp16_path.name}")

# 6. Verify Numerical Parity on Real OOD Clips
interp = tf.lite.Interpreter(model_content=tflite_fp16)
interp.allocate_tensors()
in_details = interp.get_input_details()
out_details = interp.get_output_details()

max_diff = 0.0
diffs = []
class_agreements = 0

for i in range(len(X_ood)):
    sample = X_ood[i:i+1].astype(np.float32)
    k_prob = prod_model.predict(sample, verbose=0)[0]

    interp.set_tensor(in_details[0]["index"], sample)
    interp.invoke()
    t_prob = interp.get_tensor(out_details[0]["index"])[0]

    diff = np.max(np.abs(k_prob - t_prob))
    diffs.append(diff)
    if np.argmax(k_prob) == np.argmax(t_prob):
        class_agreements += 1

print(f"\n--- TFLite FP16 Numerical Parity on Real Audio (N={len(X_ood)}) ---")
print(f"  Max Absolute Difference: {np.max(diffs):.8f}")
print(f"  Mean Absolute Difference: {np.mean(diffs):.8f}")
print(f"  Class Prediction Agreement: {class_agreements / len(X_ood) * 100:.2f}%")

# 7. Latency Benchmarking (100 runs)
latencies = []
# warm up
for _ in range(10):
    interp.set_tensor(in_details[0]["index"], X_ood[0:1].astype(np.float32))
    interp.invoke()

for _ in range(100):
    t_start = time.perf_counter()
    interp.set_tensor(in_details[0]["index"], X_ood[0:1].astype(np.float32))
    interp.invoke()
    latencies.append((time.perf_counter() - t_start) * 1000.0)

latencies = np.array(latencies)
print(f"\n--- Latency Benchmark on Host CPU (100 runs) ---")
print(f"  Mean Latency:   {np.mean(latencies):.4f} ms")
print(f"  Median Latency: {np.median(latencies):.4f} ms")
print(f"  P95 Latency:    {np.percentile(latencies, 95):.4f} ms")

benchmark_meta = {
    "model_name": "stage1_head_fp16.tflite",
    "size_bytes": len(tflite_fp16),
    "size_kb": len(tflite_fp16) / 1024.0,
    "max_parity_diff": float(np.max(diffs)),
    "mean_parity_diff": float(np.mean(diffs)),
    "class_agreement_pct": float(class_agreements / len(X_ood) * 100.0),
    "mean_latency_ms": float(np.mean(latencies)),
    "median_latency_ms": float(np.median(latencies)),
    "p95_latency_ms": float(np.percentile(latencies, 95)),
}
with open(models_dir / "tflite_benchmark.json", "w") as fp:
    json.dump(benchmark_meta, fp, indent=2)

print("\nModel Export & Verification Complete.")
