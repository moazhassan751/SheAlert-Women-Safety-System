import sys
from pathlib import Path
import numpy as np
import tensorflow as tf

PIPELINE_ROOT = Path("f:/SheAlert-Women-Safety-System/shealert_audio_pipeline")
sys.path.insert(0, str(PIPELINE_ROOT))

from models.yamnet_classifier import load_yamnet_backbone
from utils import resolve_relative_path
import soundfile as sf
import librosa

# Load Fold 2 cached embeddings
data = np.load(PIPELINE_ROOT / "output/cached_embeddings/fold_2.npz", allow_pickle=True)
mean_embs = data["mean_embeddings"]
max_embs = data["max_embeddings"]
filepaths = data["filepaths"]
cached_dual = np.concatenate([mean_embs, max_embs], axis=1)

# Load head
head = tf.keras.models.load_model(str(PIPELINE_ROOT / "output/models/stage1_head_best.keras"))
yamnet = load_yamnet_backbone()

print("Comparing on first 10 clips of Fold 2:")

def load_e2e(filepath):
    # exact function from train_stage1_e2e.py
    try:
        y, sr = sf.read(str(filepath), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr != 16000:
            from math import gcd
            import scipy.signal as signal
            g = gcd(int(16000), int(sr))
            y = signal.resample_poly(y, 16000 // g, sr // g).astype(np.float32)
    except Exception:
        y, _ = librosa.load(str(filepath), sr=16000, mono=True)
    target_samples = 48000
    if len(y) < target_samples:
        y = np.pad(y, (0, target_samples - len(y)), mode="constant")
    elif len(y) > target_samples:
        start = (len(y) - target_samples) // 2
        y = y[start : start + target_samples]
    max_val = np.max(np.abs(y))
    if max_val > 1e-6:
        y = y / max_val
    return y.astype(np.float32)

def load_cached_audio(filepath):
    # exact function from cache_embeddings.py
    try:
        y, sr = sf.read(str(filepath), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr != 16000:
            y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    except Exception:
        y, _ = librosa.load(str(filepath), sr=16000, mono=True)
    if len(y) < 16000:
        y = np.pad(y, (0, 16000 - len(y)), mode="constant")
    max_val = np.max(np.abs(y))
    if max_val > 1e-6:
        y = y / max_val
    return y.astype(np.float32)

for i in range(10):
    rel_p = filepaths[i]
    abs_p = resolve_relative_path(rel_p)
    
    # 1. From cached
    c_emb = cached_dual[i:i+1]
    c_prob = head.predict(c_emb, verbose=0)[0]
    
    # 2. From cached audio loading (variable length)
    w_cached = load_cached_audio(abs_p)
    _, embs_c, _ = yamnet(tf.constant(w_cached, dtype=tf.float32))
    embs_c_np = embs_c.numpy()
    live_c_emb = np.concatenate([np.mean(embs_c_np, axis=0), np.max(embs_c_np, axis=0)])[np.newaxis, :]
    live_c_prob = head.predict(live_c_emb, verbose=0)[0]
    
    # 3. From e2e audio loading (3.0s center cropped)
    w_e2e = load_e2e(abs_p)
    _, embs_e2e, _ = yamnet(tf.constant(w_e2e, dtype=tf.float32))
    embs_e2e_np = embs_e2e.numpy()
    live_e2e_emb = np.concatenate([np.mean(embs_e2e_np, axis=0), np.max(embs_e2e_np, axis=0)])[np.newaxis, :]
    live_e2e_prob = head.predict(live_e2e_emb, verbose=0)[0]
    
    print(f"\nClip {i}: {Path(rel_p).name} (len={len(w_cached)/16000:.2f}s)")
    print(f"  Cached prob   : D={c_prob[0]:.3f}, A={c_prob[1]:.3f}, N={c_prob[2]:.3f} -> pred={np.argmax(c_prob)}")
    print(f"  Live Full prob: D={live_c_prob[0]:.3f}, A={live_c_prob[1]:.3f}, N={live_c_prob[2]:.3f} -> pred={np.argmax(live_c_prob)}")
    print(f"  Live 3.0s prob: D={live_e2e_prob[0]:.3f}, A={live_e2e_prob[1]:.3f}, N={live_e2e_prob[2]:.3f} -> pred={np.argmax(live_e2e_prob)}")
    print(f"  Diff (live full vs cached emb): max_abs={np.max(np.abs(live_c_emb - c_emb)):.6f}")
    print(f"  Diff (live 3s vs cached emb)  : max_abs={np.max(np.abs(live_e2e_emb - c_emb)):.6f}")
