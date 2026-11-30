"""Generate kaggle_step1b_retry/step1b_retry.ipynb cleanly as nbformat 4.5 JSON."""

import json
from pathlib import Path


def make_code_cell(source: str) -> dict:
    lines = [line + "\n" for line in source.strip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def make_md_cell(source: str) -> dict:
    lines = [line + "\n" for line in source.strip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


CELL_TITLE = make_md_cell("""
# SheAlert Step 1B Retry: Fair End-to-End YAMNet Fine-Tuning on Kaggle GPU

This notebook runs a controlled, leak-free rerun of **Step 1B (YAMNet top-block fine-tuning)** comparable to the verified **Ridge baseline (73.30% macro-F1, nested 3-way rotation)**.

Key fixes over the earlier run:
- Verified deduplicated `splits.csv` (21,889 CV clips + 76 OOD clips, 340 quarantined excluded)
- Batch size **32** (never 1)
- Head BatchNorm trained normally in Stage 1 (`training=True`), frozen for Stage 2 (`training=False`) & YAMNet `moving_mean`/`moving_variance` frozen and verified bit-identical
- Differential learning rates (`backbone=1e-5`, `head=1e-4`) with 1-epoch warmup + cosine decay and gradient clipping `1.0`
- Source-balanced + class-balanced sampling per epoch
- Training-fold-only ambient noise mixing (5-15 dB SNR) + random gain + random 3.0s window, with peak normalisation LAST
- Composite validation early stopping (`macro_F1 - 0.5 * Normal_FAR`) with epoch 1 never selectable as best
- Validation-only temperature scaling and operating-point threshold fitting
""")

CELL_CONFIG = make_code_cell("""
# ============================================================================
# TOP CONFIGURATION
# ============================================================================
DATASET_NAME = "shealert-step1b"   # folder under /kaggle/input/
SMOKE_TEST   = False              # Set True for quick 1-fold smoke test
SEED         = 11
FOLD_ORDER   = [2, 0, 1, 3, 4]    # test folds
MAX_HOURS    = 6.0                # stop starting new folds after this
""")

CELL_ENV = make_code_cell("""
# ============================================================================
# CELL 1: GPU, TensorFlow, Paths & YAMNet Discovery
# ============================================================================
import os
import sys
import json
import time
import math
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import tensorflow as tf
from scipy.optimize import minimize_scalar
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, classification_report

!nvidia-smi

gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow version:", tf.__version__)
print("GPUs detected:", gpus)
assert len(gpus) > 0, "FATAL: No GPU detected! Enable GPU accelerator (T4/P100) in Kaggle settings."
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass

np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

def find_dataset_dir() -> Path:
    base = Path("/kaggle/input")
    direct = base / DATASET_NAME
    if (direct / "manifest.csv").exists():
        return direct
    # Search up to depth 3 (handles /kaggle/input/datasets/<user>/<slug> or custom slug),
    # skipping 'audio' folders so we don't scan 21,965 WAVs.
    if base.exists():
        for root, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d != "audio"]
            rel_depth = len(Path(root).relative_to(base).parts)
            if "manifest.csv" in files and "ood_manifest.csv" in files:
                return Path(root)
            if rel_depth >= 3:
                dirs.clear()
    mounted = [str(p) for p in base.iterdir()] if base.exists() else []
    raise FileNotFoundError(
        f"Dataset folder not found at {direct} (and no manifest.csv found under {base}).\\n"
        f"Currently mounted in /kaggle/input: {mounted}\\n"
        f"Make sure you added the uploaded dataset via '+ Add Input' in Kaggle."
    )

INPUT_DIR = find_dataset_dir()
WORK_DIR = Path("/kaggle/working")
WORK_DIR.mkdir(parents=True, exist_ok=True)
print("Dataset INPUT_DIR:", INPUT_DIR)

# Discover attached Kaggle Model for Google YAMNet (TensorFlow 2)
def find_yamnet_path() -> Path:
    base = Path("/kaggle/input")
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d != "audio" and Path(root, d) != INPUT_DIR]
        if Path(root) == INPUT_DIR:
            dirs.clear()
            continue
        if "saved_model.pb" in files:
            return Path(root)
    mounted = [str(p) for p in base.iterdir()] if base.exists() else []
    raise FileNotFoundError(
        f"YAMNet SavedModel not found in /kaggle/input/. Attach Kaggle Model: google/yamnet (TensorFlow 2).\\n"
        f"Currently mounted in /kaggle/input: {mounted}"
    )

YAMNET_PATH = find_yamnet_path()
print("YAMNet SavedModel path:", YAMNET_PATH)

# Setup logger to stdout + /kaggle/working/run.log
LOG_PATH = WORK_DIR / "run.log"
logger = logging.getLogger("step1b_retry")
logger.setLevel(logging.INFO)
logger.handlers.clear()
fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
fh = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
fh.setFormatter(fmt)
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(fmt)
logger.addHandler(fh)
logger.addHandler(sh)

def log(msg: str):
    logger.info(msg)

RUN_START_TIME = time.time()
log(f"Started Step 1B Retry | SMOKE_TEST={SMOKE_TEST} | SEED={SEED} | FOLD_ORDER={FOLD_ORDER}")
""")

CELL_DATA = make_code_cell("""
# ============================================================================
# CELL 2: Load Manifests & Preload All Audio into RAM as int16 (~2.1 GB)
# ============================================================================
LABEL_TO_INDEX = {"Distress": 0, "Aggression": 1, "Normal": 2}
INDEX_TO_LABEL = {0: "Distress", 1: "Aggression", 2: "Normal"}
TARGET_SR = 16000
TARGET_SAMPLES = 48000  # 3.0 s at 16 kHz

df_manifest = pd.read_csv(INPUT_DIR / "manifest.csv")
df_ood = pd.read_csv(INPUT_DIR / "ood_manifest.csv")
df_manifest["label_idx"] = df_manifest["label"].map(LABEL_TO_INDEX).astype(np.int32)
df_ood["label_idx"] = df_ood["label"].map(LABEL_TO_INDEX).astype(np.int32)

print(f"CV manifest rows: {len(df_manifest)} | OOD manifest rows: {len(df_ood)}")

# Print exact nested 3-way rotation mapping
ROTATIONS = {}
print("\\nNested 3-way rotation mapping:")
for t in range(5):
    v = (t + 1) % 5
    tr = [f for f in range(5) if f not in (t, v)]
    ROTATIONS[t] = {"test_fold": t, "val_fold": v, "train_folds": tr}
    print(f"  Test Fold {t} -> Val Fold {v} | Train Folds {tr}")

# Preload all audio as int16 (parallelized for Kaggle FUSE filesystem)
import io
from concurrent.futures import ThreadPoolExecutor

all_rows = pd.concat([df_manifest, df_ood], ignore_index=True)
if "AUDIO_RAM" in globals() and len(AUDIO_RAM) == len(all_rows):
    total_bytes = sum(v.nbytes for v in AUDIO_RAM.values())
    print(f"AUDIO_RAM already loaded ({len(AUDIO_RAM)} clips, {total_bytes / (1024**3):.2f} GB); skipping reload.")
else:
    t0 = time.time()
    AUDIO_RAM = {}
    total_bytes = 0
    items = list(zip(all_rows["clip_id"].tolist(), all_rows["audio_path"].tolist()))

    def _load_one(item):
        cid, rel_path = item
        with open(INPUT_DIR / rel_path, "rb") as f:
            raw = f.read()
        wav_int16, sr = sf.read(io.BytesIO(raw), dtype="int16")
        assert sr == TARGET_SR and wav_int16.ndim == 1
        return cid, wav_int16

    with ThreadPoolExecutor(max_workers=32) as ex:
        for idx, (cid, wav_int16) in enumerate(ex.map(_load_one, items, chunksize=64)):
            AUDIO_RAM[cid] = wav_int16
            total_bytes += wav_int16.nbytes
            if (idx + 1) % 5000 == 0 or (idx + 1) == len(items):
                print(f"  Loaded {idx+1}/{len(items)} clips ({total_bytes / (1024**3):.2f} GB in RAM, {time.time() - t0:.1f}s)...")

    print(f"Audio RAM preload finished in {time.time() - t0:.1f}s | Total RAM: {total_bytes / (1024**3):.2f} GB")
""")

CELL_BASELINES = make_code_cell("""
# ============================================================================
# CELL 3: Baselines on Cached Embeddings (Verified Ridge + Frozen MLP)
# ============================================================================
def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    def nll(temp: float) -> float:
        probs = np.clip(softmax_np(logits / temp), 1e-12, 1.0)
        return float(-np.mean(np.log(probs[np.arange(len(labels)), labels])))
    res = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    return float(res.x)

def threshold_at_far(val_distress_probs: np.ndarray, val_y: np.ndarray, target_far: float) -> tuple[float, float]:
    order = np.argsort(-val_distress_probs)
    sorted_probs = val_distress_probs[order]
    sorted_y = val_y[order]
    is_normal = (sorted_y == 2)
    cum_normal = np.cumsum(is_normal)
    total_normal = int(np.sum(is_normal))
    if total_normal == 0:
        return float(sorted_probs[0]), 0.0
    far_curve = cum_normal / total_normal
    valid_idx = np.where(far_curve <= target_far)[0]
    if len(valid_idx) == 0:
        return float(sorted_probs[0]), 0.0
    chosen = int(valid_idx[-1])
    return float(sorted_probs[chosen]), float(far_curve[chosen])

# Load cached center_3s embeddings aligned to manifest.csv
EMB_DIR = INPUT_DIR / "cached_embeddings" / "center_3s"
with open(INPUT_DIR / "verified_head_variants.json", "r") as f:
    verified_json = json.load(f)

cached_folds = {}
for fold in range(5):
    npz = np.load(EMB_DIR / f"fold_{fold}.npz", allow_pickle=True)
    sub_df = df_manifest[df_manifest["fold"] == fold]
    # Align with verified manifest count
    assert len(npz["labels"]) >= len(sub_df)
    cached_folds[fold] = npz

# Exact indices in cached_embeddings/center_3s/fold_{0..4}.npz excluded by label_assignment_audit.csv
# (quarantined / multi_match clips; total 340 across 5 folds, leaving 21,889 verified clips).
EXCLUDED_NPZ_INDICES = {
    0: [3272, 3274, 3278, 3283, 3287, 3288, 3295, 3304, 3305, 3327, 3333, 3357, 3368, 3369, 3399, 3401, 3417, 3431, 3438, 3452, 3458, 3461, 3476, 3479, 3488, 3489, 3500, 3506, 3508, 3539, 3551, 3561, 3567, 3571, 3574, 3576, 3579, 3581, 3590, 3598, 3610, 3615, 3617, 3620, 3621, 3623, 3640, 3641, 3644, 3647, 3649, 3656, 3658, 3665, 3679, 3685, 3687, 3689, 3690, 3703, 3704, 3705, 3706, 3711, 3712, 3713, 3715],
    1: [3370, 3383, 3404, 3414, 3438, 3457, 3458, 3459, 3486, 3487, 3499, 3504, 3507, 3509, 3523, 3525, 3526, 3528, 3538, 3543, 3544, 3547, 3553, 3559, 3562, 3564, 3568, 3570, 3573, 3576, 3584, 3586, 3587, 3597, 3598, 3608, 3610, 3616, 3628, 3633, 3635, 3637, 3639, 3645, 3647, 3659, 3665, 3667, 3668, 3669, 3671, 3674, 3675, 3677, 3678, 3688, 3704, 3705, 3716, 3724, 3740, 3746, 3747, 3748, 3750, 3757, 3759, 3760, 3761, 3766, 3781, 3782],
    2: [3357, 3360, 3383, 3388, 3396, 3419, 3439, 3449, 3466, 3482, 3502, 3503, 3504, 3513, 3559, 3568, 3576, 3584, 3588, 3590, 3595, 3609, 3612, 3614, 3637, 3638, 3642, 3652, 3653, 3654, 3657, 3659, 3661, 3664, 3669, 3670, 3674, 3676, 3683, 3685, 3688, 3693, 3697, 3698, 3701, 3702, 3716, 3720, 3726, 3727, 3728, 3731, 3732, 3733, 3743, 3744, 3750, 3757, 3758, 3759, 3762, 3764, 3767, 3773, 3774, 3781, 3784, 3785, 3788],
    3: [3343, 3349, 3352, 3452, 3488, 3489, 3504, 3507, 3508, 3529, 3546, 3547, 3548, 3550, 3554, 3557, 3558, 3570, 3578, 3582, 3583, 3588, 3592, 3601, 3602, 3604, 3609, 3615, 3621, 3623, 3626, 3627, 3630, 3635, 3636, 3639, 3640, 3641, 3645, 3651, 3660, 3668, 3672, 3674, 3680, 3687, 3692, 3697, 3698, 3702, 3706, 3711, 3714, 3718, 3729, 3739, 3746, 3751, 3760, 3771, 3781, 3785, 3788, 3789, 3792, 3795, 3798, 3802, 3803],
    4: [3407, 3411, 3416, 3418, 3451, 3453, 3483, 3501, 3509, 3511, 3521, 3545, 3559, 3565, 3576, 3579, 3589, 3595, 3604, 3607, 3610, 3616, 3617, 3619, 3628, 3630, 3635, 3638, 3645, 3648, 3658, 3666, 3670, 3676, 3677, 3679, 3683, 3684, 3685, 3686, 3687, 3697, 3708, 3716, 3717, 3721, 3724, 3727, 3732, 3735, 3737, 3752, 3755, 3756, 3758, 3766, 3768, 3774, 3783, 3785, 3787, 3794, 3798],
}

# Helper to load exact 21,889 rows matching df_manifest
def get_aligned_cached_embeddings():
    aligned = {}
    for fold in range(5):
        npz = cached_folds[fold]
        sub_df = df_manifest[df_manifest["fold"] == fold].reset_index(drop=True)
        embs_all = np.concatenate([npz["mean_embeddings"], npz["max_embeddings"]], axis=1).astype(np.float32)
        labels_all = npz["labels"].astype(np.int32)
        groups_all = npz["group_ids"].astype(str)
        keep = np.ones(len(labels_all), dtype=bool)
        keep[EXCLUDED_NPZ_INDICES[fold]] = False
        assert int(keep.sum()) == len(sub_df), f"Count mismatch on fold {fold}: {keep.sum()} vs {len(sub_df)}"
        assert np.array_equal(labels_all[keep], sub_df["label_idx"].to_numpy()), f"Label mismatch on fold {fold}"
        assert np.array_equal(groups_all[keep], sub_df["group_id"].astype(str).to_numpy()), f"Group mismatch on fold {fold}"
        aligned[fold] = {
            "features": embs_all[keep],
            "labels": labels_all[keep],
            "sources": sub_df["source_dataset"].values,
        }
    ood_npz = np.load(EMB_DIR / "fold_ood.npz", allow_pickle=True)
    ood_feat = np.concatenate([ood_npz["mean_embeddings"], ood_npz["max_embeddings"]], axis=1).astype(np.float32)
    aligned["ood"] = {
        "features": ood_feat,
        "labels": ood_npz["labels"].astype(np.int32),
        "sources": df_ood["source_dataset"].values,
    }
    return aligned

EMB_DATA = get_aligned_cached_embeddings()
assert sum(len(EMB_DATA[f]["labels"]) for f in range(5)) == 21889

def compute_eval_metrics(test_y, test_probs, test_src, val_y, val_probs, ood_y, ood_probs):
    test_pred = np.argmax(test_probs, axis=1)
    macro_f1 = float(f1_score(test_y, test_pred, average="macro") * 100.0)
    acc = float(np.mean(test_pred == test_y) * 100.0)
    prec = precision_score(test_y, test_pred, average=None, labels=[0, 1, 2], zero_division=0) * 100.0
    rec = recall_score(test_y, test_pred, average=None, labels=[0, 1, 2], zero_division=0) * 100.0
    f1s = f1_score(test_y, test_pred, average=None, labels=[0, 1, 2], zero_division=0) * 100.0
    try:
        auc = float(roc_auc_score((test_y == 0).astype(int), test_probs[:, 0]) * 100.0)
    except Exception:
        auc = 0.0

    far_results = {}
    for far_t in (0.01, 0.05, 0.10, 0.20):
        th, _ = threshold_at_far(val_probs[:, 0], val_y, far_t)
        alerts = test_probs[:, 0] >= th
        d_rec = float(np.mean(alerts[test_y == 0]) * 100.0) if np.any(test_y == 0) else 0.0
        n_far = float(np.mean(alerts[test_y == 2]) * 100.0) if np.any(test_y == 2) else 0.0
        far_results[f"far_{int(far_t*100)}pct"] = {"distress_recall": d_rec, "normal_far": n_far, "threshold": th}

    per_source = {}
    for src_key in ["urduser", "urduspeech", "audioset_scream", "semour", "cremad", "ravdess"]:
        m = (test_src == src_key) & (test_y == 0)
        n = int(np.sum(m))
        r = float(np.mean(test_pred[m] == 0) * 100.0) if n > 0 else None
        per_source[src_key] = {"n": n, "distress_recall": r}

    ood_pred = np.argmax(ood_probs, axis=1)
    ood_acc = float(np.mean(ood_pred == ood_y) * 100.0)
    ood_rec = {}
    for c_idx, c_name in INDEX_TO_LABEL.items():
        cm = (ood_y == c_idx)
        ood_rec[c_name] = float(np.mean(ood_pred[cm] == c_idx) * 100.0) if np.any(cm) else None

    return {
        "macro_f1": macro_f1,
        "accuracy": acc,
        "per_class": {
            INDEX_TO_LABEL[i]: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1s[i])}
            for i in range(3)
        },
        "distress_roc_auc": auc,
        "far_operating_points": far_results,
        "per_source_distress_recall": per_source,
        "ood": {"accuracy": ood_acc, "per_class_recall": ood_rec},
    }

# 1. Run Verified Ridge Baseline (alpha in [0.1, 1.0, 10.0] on val, StandardScaler, temperature scaling)
EXPECTED_RIDGE = {0: 74.51, 1: 71.98, 2: 74.00, 3: 73.57, 4: 72.46}
RIDGE_RESULTS = {}
ridge_pooled_t, ridge_pooled_p = [], []

for t in range(5):
    rot = ROTATIONS[t]
    tr_x = np.concatenate([EMB_DATA[f]["features"] for f in rot["train_folds"]])
    tr_y = np.concatenate([EMB_DATA[f]["labels"] for f in rot["train_folds"]])
    val_x, val_y = EMB_DATA[rot["val_fold"]]["features"], EMB_DATA[rot["val_fold"]]["labels"]
    te_x, te_y, te_src = EMB_DATA[t]["features"], EMB_DATA[t]["labels"], EMB_DATA[t]["sources"]

    scaler = StandardScaler()
    tr_xs = scaler.fit_transform(tr_x)
    val_xs = scaler.transform(val_x)
    te_xs = scaler.transform(te_x)
    ood_xs = scaler.transform(EMB_DATA["ood"]["features"])

    clf = None
    best_val_f1 = -1.0
    for alpha in (0.1, 1.0, 10.0):
        cand = RidgeClassifier(alpha=alpha).fit(tr_xs, tr_y)
        val_f1 = float(f1_score(val_y, cand.predict(val_xs), average="macro"))
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            clf = cand

    temp = fit_temperature(clf.decision_function(val_xs), val_y)
    val_probs = softmax_np(clf.decision_function(val_xs) / temp)
    te_probs = softmax_np(clf.decision_function(te_xs) / temp)
    ood_probs = softmax_np(clf.decision_function(ood_xs) / temp)

    res = compute_eval_metrics(te_y, te_probs, te_src, val_y, val_probs, EMB_DATA["ood"]["labels"], ood_probs)
    RIDGE_RESULTS[t] = res
    ridge_pooled_t.extend(te_y.tolist())
    ridge_pooled_p.extend(np.argmax(te_probs, axis=1).tolist())

    diff = abs(res["macro_f1"] - EXPECTED_RIDGE[t])
    assert diff < 0.05, f"Ridge Fold {t} mismatch: got {res['macro_f1']:.2f}%, expected {EXPECTED_RIDGE[t]:.2f}%"

ridge_pooled_f1 = f1_score(ridge_pooled_t, ridge_pooled_p, average="macro") * 100.0
assert abs(ridge_pooled_f1 - 73.30) < 0.05, f"Ridge pooled mismatch: {ridge_pooled_f1:.2f}%"
print(f"[PASS] Verified Ridge reproduced: {[round(RIDGE_RESULTS[t]['macro_f1'], 2) for t in range(5)]} | Pooled: {ridge_pooled_f1:.2f}%")

# 2. Run Frozen MLP Baseline (2048-256-64-3, run_stage1_improvement.py)
def build_frozen_mlp(feature_dim: int = 2048) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(feature_dim,), name="feature_input")
    x = tf.keras.layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(3, activation="softmax", dtype="float32")(x)
    return tf.keras.Model(inputs, outputs)

MLP_RESULTS = {}
mlp_pooled_t, mlp_pooled_p = [], []
tf.keras.utils.set_random_seed(SEED)
for t in FOLD_ORDER:
    rot = ROTATIONS[t]
    tr_x = np.concatenate([EMB_DATA[f]["features"] for f in rot["train_folds"]])
    tr_y = np.concatenate([EMB_DATA[f]["labels"] for f in rot["train_folds"]])
    val_x, val_y = EMB_DATA[rot["val_fold"]]["features"], EMB_DATA[rot["val_fold"]]["labels"]
    te_x, te_y, te_src = EMB_DATA[t]["features"], EMB_DATA[t]["labels"], EMB_DATA[t]["sources"]

    mlp = build_frozen_mlp(2048)
    mlp.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    mlp.fit(
        tr_x, tr_y,
        validation_data=(val_x, val_y),
        epochs=40,
        batch_size=64,
        class_weight={0: 1.0, 1: 1.0, 2: 1.0},
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)],
        verbose=0,
    )
    val_probs = mlp.predict(val_x, batch_size=64, verbose=0)
    te_probs = mlp.predict(te_x, batch_size=64, verbose=0)
    ood_probs = mlp.predict(EMB_DATA["ood"]["features"], batch_size=64, verbose=0)
    # Temperature scale using log(probs)
    val_logits = np.log(np.clip(val_probs, 1e-12, 1.0))
    te_logits = np.log(np.clip(te_probs, 1e-12, 1.0))
    ood_logits = np.log(np.clip(ood_probs, 1e-12, 1.0))
    temp = fit_temperature(val_logits, val_y)
    res = compute_eval_metrics(
        te_y, softmax_np(te_logits / temp), te_src,
        val_y, softmax_np(val_logits / temp),
        EMB_DATA["ood"]["labels"], softmax_np(ood_logits / temp),
    )
    MLP_RESULTS[t] = res
    mlp_pooled_t.extend(te_y.tolist())
    mlp_pooled_p.extend(np.argmax(te_probs, axis=1).tolist())

mlp_pooled_f1 = f1_score(mlp_pooled_t, mlp_pooled_p, average="macro") * 100.0
print(f"Frozen MLP Baseline | Pooled Macro-F1 across {FOLD_ORDER}: {mlp_pooled_f1:.2f}%")
""")

CELL_AUDIO_OPS = make_code_cell("""
# ============================================================================
# CELL 4: Windowing, Source-Class Balanced Sampling & Augmentation
# ============================================================================
def get_eval_window(wav_int16: np.ndarray) -> np.ndarray:
    '''Match cache_embeddings.py: stored audio is already full-clip peak-normalized.
    Take 3.0 s center crop (start = (len - 48000)//2) or zero-pad at end if shorter.
    Do NOT normalize again after cropping.
    '''
    y = wav_int16.astype(np.float32) / 32768.0
    if len(y) > TARGET_SAMPLES:
        start = (len(y) - TARGET_SAMPLES) // 2
        y = y[start : start + TARGET_SAMPLES]
    elif len(y) < TARGET_SAMPLES:
        y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode="constant")
    return y.astype(np.float32)

def get_train_window(
    wav_int16: np.ndarray,
    rng: np.random.Generator,
    ambient_pool: list[np.ndarray],
) -> np.ndarray:
    '''Random 3.0s crop (skipping near-silence up to 5 tries) -> gain -> noise -> peak norm LAST.'''
    y_full = wav_int16.astype(np.float32) / 32768.0

    # 1. Random 3.0s window (zero-pad if shorter; up to 5 tries if near-silence)
    if len(y_full) <= TARGET_SAMPLES:
        win = np.pad(y_full, (0, TARGET_SAMPLES - len(y_full)), mode="constant")
    else:
        max_start = len(y_full) - TARGET_SAMPLES
        win = None
        for _ in range(5):
            s = int(rng.integers(0, max_start + 1))
            cand = y_full[s : s + TARGET_SAMPLES]
            if float(np.sqrt(np.mean(cand ** 2))) >= 1e-4:
                win = cand
                break
        if win is None:
            win = cand

    # 2. Random gain (0.5 to 1.5)
    gain = float(rng.uniform(0.5, 1.5))
    win = win * gain

    # 3. Background-noise mixing at 5 to 15 dB SNR (from TRAINING folds ambient clips)
    if len(ambient_pool) > 0 and rng.random() < 0.7:
        noise_int16 = ambient_pool[int(rng.integers(0, len(ambient_pool)))]
        n_full = noise_int16.astype(np.float32) / 32768.0
        if len(n_full) <= TARGET_SAMPLES:
            n_win = np.pad(n_full, (0, TARGET_SAMPLES - len(n_full)), mode="constant")
        else:
            ns = int(rng.integers(0, len(n_full) - TARGET_SAMPLES + 1))
            n_win = n_full[ns : ns + TARGET_SAMPLES]
        sig_rms = float(np.sqrt(np.mean(win ** 2))) + 1e-8
        noise_rms = float(np.sqrt(np.mean(n_win ** 2))) + 1e-8
        snr_db = float(rng.uniform(5.0, 15.0))
        target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        win = win + n_win * (target_noise_rms / noise_rms)

    # 4. Peak normalisation LAST (matches deployment)
    max_val = float(np.max(np.abs(win)))
    if max_val > 1e-6:
        win = win / max_val
    return win.astype(np.float32)

def sample_balanced_epoch_indices(
    df_train: pd.DataFrame,
    rng: np.random.Generator,
    cap_per_source_class: int = 800,
    verbose: bool = False,
) -> np.ndarray:
    '''Source-balanced and class-balanced sampling with capped weights per source-class.'''
    chosen_indices = []
    mix_report = {}
    for cls_idx in range(3):
        cls_df = df_train[df_train["label_idx"] == cls_idx]
        cls_sources = sorted(cls_df["source_dataset"].unique())
        # Cap each source-class so AudioSet / SEMOUR+ cannot dominate
        cls_chosen = []
        src_counts = {}
        for src in cls_sources:
            src_idx = cls_df[cls_df["source_dataset"] == src].index.to_numpy()
            n_take = min(len(src_idx), cap_per_source_class)
            if len(src_idx) < cap_per_source_class:
                # Upsample underrepresented sources slightly (up to 2x) without exploding
                n_take = min(cap_per_source_class, len(src_idx) * 2)
                picked = rng.choice(src_idx, size=n_take, replace=True)
            else:
                picked = rng.choice(src_idx, size=n_take, replace=False)
            cls_chosen.append(picked)
            src_counts[src] = len(picked)
        cls_chosen = np.concatenate(cls_chosen)
        mix_report[INDEX_TO_LABEL[cls_idx]] = src_counts
        chosen_indices.append(cls_chosen)

    # Balance total count across the 3 classes
    min_cls = min(len(c) for c in chosen_indices)
    balanced = []
    for c_arr in chosen_indices:
        balanced.append(rng.choice(c_arr, size=min_cls, replace=False))
    final_idx = np.concatenate(balanced)
    rng.shuffle(final_idx)
    if verbose:
        print(f"Effective epoch sample count: {len(final_idx)} ({min_cls} per class)")
        for k, v in mix_report.items():
            print(f"  {k}: {v}")
    return final_idx

print("Note: SpecAugment on log-mel is skipped because the YAMNet SavedModel encapsulates log-mel framing inside its _UserObject graph.")
""")

CELL_MODEL_TEST = make_code_cell("""
# ============================================================================
# CELL 5: YAMNet GPU Batching, Gradient Flow Test & BatchNorm Verification
# ============================================================================
def build_m0_head(feature_dim: int = 2048, num_classes: int = 3) -> tf.keras.Model:
    '''Fresh MLP head matching M0 in head_experiments.py (2048-256-64-3 with BatchNorm).
    BN layers start trainable=True (Stage 1 trains them normally with training=True).
    At the start of Stage 2, BN layers are frozen (trainable=False, training=False)
    so their converged moving stats are preserved during backbone fine-tuning.
    '''
    inputs = tf.keras.Input(shape=(feature_dim,), name="feature_input")
    x = tf.keras.layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4), name="dense_256")(inputs)
    x = tf.keras.layers.BatchNormalization(name="bn_1")(x)
    x = tf.keras.layers.Dropout(0.3, name="drop_1")(x)
    x = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4), name="dense_64")(x)
    x = tf.keras.layers.BatchNormalization(name="bn_2")(x)
    x = tf.keras.layers.Dropout(0.2, name="drop_2")(x)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(x)
    probs = tf.keras.layers.Softmax(name="safety_probabilities")(logits)
    return tf.keras.Model(inputs=inputs, outputs=probs, name="mlp_baseline_m0")

def load_yamnet_and_head():
    yamnet = tf.saved_model.load(str(YAMNET_PATH))
    y = yamnet._yamnet
    # Unfreeze ONLY layer13 and layer14 conv kernels and bn/beta (8 tensors)
    yamnet_trainable = [
        v for v in y.variables
        if ("layer14" in v.name or "layer13" in v.name)
        and ("kernel" in v.name or "beta" in v.name)
    ]
    assert len(yamnet_trainable) == 8, f"Expected 8 YAMNet tensors, got {len(yamnet_trainable)}: {[v.name for v in yamnet_trainable]}"

    # Snapshot YAMNet moving_mean / moving_variance to assert bit-identical after training
    bn_stats_before = {
        v.name: v.numpy().copy()
        for v in y.variables
        if ("moving_mean" in v.name or "moving_variance" in v.name)
    }

    head = build_m0_head(feature_dim=2048, num_classes=3)
    # Identify head BN layers (they start trainable=True for Stage 1)
    head_bn_layers = [l for l in head.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    assert len(head_bn_layers) == 2, f"Expected 2 BN layers in M0 head, got {len(head_bn_layers)}"

    return yamnet, yamnet_trainable, bn_stats_before, head, head_bn_layers

def run_yamnet_batch(yamnet, wav_batch: tf.Tensor) -> tf.Tensor:
    '''Run batch (B, 48000) through YAMNet SavedModel and return (B, 2048) mean+max embeddings.'''
    def single_fn(w):
        _, embs, _ = yamnet(w)
        return tf.concat([tf.reduce_mean(embs, axis=0), tf.reduce_max(embs, axis=0)], axis=0)
    return tf.map_fn(
        single_fn,
        wav_batch,
        fn_output_signature=tf.TensorSpec(shape=[2048], dtype=tf.float32),
        parallel_iterations=32,
    )

# Verify gradient flow to layer13/layer14 on GPU
test_yamnet, test_y_vars, test_bn_before, test_head, test_head_bns = load_yamnet_and_head()
dummy_wav = tf.random.normal((4, TARGET_SAMPLES), dtype=tf.float32)
dummy_lbl = tf.constant([0, 1, 2, 0], dtype=tf.int32)
with tf.GradientTape() as tape:
    embs = run_yamnet_batch(test_yamnet, dummy_wav)
    # Stage 2 test: training=False (BN uses moving stats)
    probs = test_head(embs, training=False)
    loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(dummy_lbl, probs))

grads = tape.gradient(loss, test_y_vars + test_head.trainable_variables)
y_grads = grads[:len(test_y_vars)]
h_grads = grads[len(test_y_vars):]
for v, g in zip(test_y_vars, y_grads):
    assert g is not None, f"No gradient flowing to {v.name}!"
    gnorm = float(tf.linalg.global_norm([g]).numpy())
    print(f"  Grad OK -> {v.name} | norm={gnorm:.6f}")
assert all(g is not None for g in h_grads), "Missing head gradients!"
print(f"[PASS] Gradient flow verified for all {len(test_y_vars)} YAMNet layer13/14 tensors and {len(h_grads)} head tensors.")
del test_yamnet, test_y_vars, test_head
tf.keras.backend.clear_session()
""")

CELL_TRAINING = make_code_cell("""
# ============================================================================
# CELL 6: Per-Fold Training Loop (Stage 1 Frozen + Stage 2 E2E Fine-Tuning)
# ============================================================================
BATCH_SIZE = 32
STAGE1_EPOCHS = 1 if SMOKE_TEST else 4
STAGE2_EPOCHS = 1 if SMOKE_TEST else 10
PATIENCE = 3
MIN_EPOCHS = 3
EVAL_BATCH = 128  # No gradients during eval, can be larger than train BATCH_SIZE

def predict_eval_loader(yamnet, head, df_eval: pd.DataFrame) -> np.ndarray:
    '''Evaluate using verified center-3s eval rule with head training=False.'''
    n = len(df_eval)
    wavs = np.empty((n, TARGET_SAMPLES), dtype=np.float32)
    for i, cid in enumerate(df_eval["clip_id"]):
        wavs[i] = get_eval_window(AUDIO_RAM[cid])
    probs_list = []
    for start in range(0, n, EVAL_BATCH):
        batch = tf.constant(wavs[start : start + EVAL_BATCH], dtype=tf.float32)
        embs = run_yamnet_batch(yamnet, batch)
        p = head(embs, training=False)
        probs_list.append(p.numpy())
    return np.concatenate(probs_list, axis=0)

def eval_val_metrics(val_probs: np.ndarray, val_y: np.ndarray) -> dict:
    val_logits = np.log(np.clip(val_probs, 1e-12, 1.0))
    temp = fit_temperature(val_logits, val_y)
    cal_probs = softmax_np(val_logits / temp)
    pred_argmax = np.argmax(cal_probs, axis=1)
    macro_f1 = float(f1_score(val_y, pred_argmax, average="macro"))
    normal_far_argmax = float(np.mean(pred_argmax[val_y == 2] != 2)) if np.any(val_y == 2) else 0.0
    th_5, far_5 = threshold_at_far(cal_probs[:, 0], val_y, 0.05)
    rec_5 = float(np.mean(cal_probs[val_y == 0, 0] >= th_5))
    th_10, far_10 = threshold_at_far(cal_probs[:, 0], val_y, 0.10)
    rec_10 = float(np.mean(cal_probs[val_y == 0, 0] >= th_10))
    composite = macro_f1 - 0.5 * normal_far_argmax
    return {
        "macro_f1": macro_f1,
        "normal_far_argmax": normal_far_argmax,
        "distress_recall_5pct_far": rec_5,
        "distress_recall_10pct_far": rec_10,
        "composite": composite,
        "cal_probs": cal_probs,
    }

def run_fold(test_fold: int):
    out_metrics = WORK_DIR / f"metrics_fold{test_fold}.json"
    if out_metrics.exists() and not SMOKE_TEST:
        log(f"[Fold {test_fold}] Existing results found at {out_metrics.name}; skipping (resumable).")
        return

    rot = ROTATIONS[test_fold]
    val_fold = rot["val_fold"]
    train_folds = rot["train_folds"]
    rng = np.random.default_rng(SEED + test_fold)

    df_train = df_manifest[df_manifest["fold"].isin(train_folds)].copy()
    df_val = df_manifest[df_manifest["fold"] == val_fold].copy()
    df_test = df_manifest[df_manifest["fold"] == test_fold].copy()

    if SMOKE_TEST:
        df_train = df_train.sample(n=min(300, len(df_train)), random_state=SEED).copy()
        df_val = df_val.sample(n=min(120, len(df_val)), random_state=SEED).copy()
        df_test = df_test.sample(n=min(120, len(df_test)), random_state=SEED).copy()

    # Ambient noise clips from TRAINING folds ONLY
    ambient_df = df_train[df_train["source_dataset"].isin(["esc50", "urbansound8k"])]
    ambient_pool = [AUDIO_RAM[cid] for cid in ambient_df["clip_id"]]
    log(f"[Fold {test_fold}] Train={len(df_train)} | Val={len(df_val)} | Test={len(df_test)} | AmbientPool={len(ambient_pool)}")

    yamnet, yamnet_trainable, bn_stats_before, head, head_bn_layers = load_yamnet_and_head()
    # Head BN layers start trainable=True (Stage 1 trains them normally)
    for bnl in head_bn_layers:
        assert bnl.trainable, f"Head BN {bnl.name} must start trainable=True for Stage 1!"

    epoch_logs = []

    # Pre-allocate batch buffer to avoid per-step np.stack allocations
    wav_buf = np.empty((BATCH_SIZE, TARGET_SAMPLES), dtype=np.float32)

    # ------------------------------------------------------------------------
    # STAGE 1: Train fresh M0 head (including BN) with YAMNet fully frozen.
    # BN layers run with training=True so moving_mean/moving_variance converge
    # on the training data via EMA. This matches head_experiments.py's
    # model.fit() behavior. gamma and beta are trainable, gradients update them.
    # ------------------------------------------------------------------------
    opt_s1 = tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0)
    @tf.function
    def stage1_step(wav_b, y_b):
        with tf.GradientTape() as tape:
            embs = run_yamnet_batch(yamnet, wav_b)
            probs = head(embs, training=True)   # BN updates moving stats via EMA
            loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y_b, probs))
        grads = tape.gradient(loss, head.trainable_variables)  # includes BN gamma/beta
        opt_s1.apply_gradients(zip(grads, head.trainable_variables))
        return loss

    best_s1_score = -1e9
    best_s1_weights = None
    for ep in range(1, STAGE1_EPOCHS + 1):
        t_ep = time.time()
        idx_arr = sample_balanced_epoch_indices(df_train, rng, cap_per_source_class=800, verbose=(ep == 1))
        losses = []
        for s in range(0, len(idx_arr), BATCH_SIZE):
            b_idx = idx_arr[s : s + BATCH_SIZE]
            # NOTE: b_idx contains original df_manifest index values (not reset 0..N),
            # which is correct because df_train retains the original manifest index.
            cids = df_train.loc[b_idx, "clip_id"].tolist()
            y_b = df_train.loc[b_idx, "label_idx"].to_numpy(dtype=np.int32)
            for i, c in enumerate(cids):
                wav_buf[i] = get_train_window(AUDIO_RAM[c], rng, ambient_pool)
            w_b = wav_buf[:len(cids)]
            l_val = stage1_step(tf.constant(w_b, tf.float32), tf.constant(y_b, tf.int32))
            losses.append(float(l_val.numpy()))
        val_probs = predict_eval_loader(yamnet, head, df_val)
        vm = eval_val_metrics(val_probs, df_val["label_idx"].to_numpy())
        dt = time.time() - t_ep
        if vm["composite"] > best_s1_score:
            best_s1_score = vm["composite"]
            best_s1_weights = head.get_weights()
        log(f"[Fold {test_fold} | S1 Ep {ep}] loss={np.mean(losses):.4f} val_f1={vm['macro_f1']*100:.2f}% far={vm['normal_far_argmax']*100:.2f}% ({dt:.1f}s)")
        epoch_logs.append({
            "epoch": ep, "stage": 1, "train_loss": float(np.mean(losses)),
            "macro_f1": vm["macro_f1"], "distress_recall_5pct_far": vm["distress_recall_5pct_far"],
            "distress_recall_10pct_far": vm["distress_recall_10pct_far"],
            "normal_far_argmax": vm["normal_far_argmax"], "lr_backbone": 0.0, "lr_head": 1e-3,
            "composite_score": vm["composite"], "epoch_s": dt,
        })
    if best_s1_weights is not None:
        head.set_weights(best_s1_weights)

    # ------------------------------------------------------------------------
    # Freeze head BN for Stage 2: gamma/beta become non-trainable, moving
    # stats are locked.  This prevents backbone fine-tuning from corrupting
    # the converged head BN.  Snapshot moving stats AFTER Stage 1 to verify
    # they remain bit-identical throughout Stage 2.
    # ------------------------------------------------------------------------
    for bnl in head_bn_layers:
        bnl.trainable = False
    head_bn_before = {}
    for bnl in head_bn_layers:
        head_bn_before[bnl.name] = (bnl.moving_mean.numpy().copy(), bnl.moving_variance.numpy().copy())
    log(f"[Fold {test_fold}] Head BN frozen after Stage 1. head.trainable_variables: {len(head.trainable_variables)} (excludes BN gamma/beta).")

    # ------------------------------------------------------------------------
    # STAGE 2: Differential LR Fine-Tuning (backbone=1e-5, head=1e-4)
    # Head BN runs with training=False (uses converged moving stats from S1).
    # YAMNet BN moving stats must remain bit-identical (never updated).
    # ------------------------------------------------------------------------
    opt_bb = tf.keras.optimizers.Adam(learning_rate=1e-5)
    opt_hd = tf.keras.optimizers.Adam(learning_rate=1e-4)

    @tf.function
    def stage2_step(wav_b, y_b):
        with tf.GradientTape() as tape:
            embs = run_yamnet_batch(yamnet, wav_b)
            probs = head(embs, training=False)   # BN uses converged moving stats
            loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y_b, probs))
        all_vars = yamnet_trainable + head.trainable_variables
        grads = tape.gradient(loss, all_vars)
        grads, _ = tf.clip_by_global_norm(grads, 1.0)
        n_bb = len(yamnet_trainable)
        opt_bb.apply_gradients(zip(grads[:n_bb], yamnet_trainable))
        opt_hd.apply_gradients(zip(grads[n_bb:], head.trainable_variables))
        return loss

    best_score = -1e9
    best_epoch = -1
    best_head_weights = None
    best_yamnet_weights = None
    no_improve = 0
    s2_epoch_times = []

    for ep in range(1, STAGE2_EPOCHS + 1):
        t_ep = time.time()
        # 1 epoch linear warmup + cosine decay
        if ep == 1:
            scale = 0.5
        else:
            progress = (ep - 1) / max(STAGE2_EPOCHS - 1, 1)
            scale = 0.5 * (1.0 + math.cos(math.pi * progress))
        lr_bb = 1e-5 * max(scale, 0.05)
        lr_hd = 1e-4 * max(scale, 0.05)
        opt_bb.learning_rate.assign(lr_bb)
        opt_hd.learning_rate.assign(lr_hd)

        idx_arr = sample_balanced_epoch_indices(df_train, rng, cap_per_source_class=800, verbose=False)
        losses = []
        for s in range(0, len(idx_arr), BATCH_SIZE):
            b_idx = idx_arr[s : s + BATCH_SIZE]
            cids = df_train.loc[b_idx, "clip_id"].tolist()
            y_b = df_train.loc[b_idx, "label_idx"].to_numpy(dtype=np.int32)
            for i, c in enumerate(cids):
                wav_buf[i] = get_train_window(AUDIO_RAM[c], rng, ambient_pool)
            w_b = wav_buf[:len(cids)]
            l_val = stage2_step(tf.constant(w_b, tf.float32), tf.constant(y_b, tf.int32))
            losses.append(float(l_val.numpy()))

        val_probs = predict_eval_loader(yamnet, head, df_val)
        vm = eval_val_metrics(val_probs, df_val["label_idx"].to_numpy())
        dt = time.time() - t_ep
        s2_epoch_times.append(dt)

        log(
            f"[Fold {test_fold} | S2 Ep {ep}] loss={np.mean(losses):.4f} val_f1={vm['macro_f1']*100:.2f}% "
            f"rec5={vm['distress_recall_5pct_far']*100:.2f}% far={vm['normal_far_argmax']*100:.2f}% "
            f"comp={vm['composite']:.4f} ({dt:.1f}s)"
        )
        epoch_logs.append({
            "epoch": ep, "stage": 2, "train_loss": float(np.mean(losses)),
            "macro_f1": vm["macro_f1"], "distress_recall_5pct_far": vm["distress_recall_5pct_far"],
            "distress_recall_10pct_far": vm["distress_recall_10pct_far"],
            "normal_far_argmax": vm["normal_far_argmax"], "lr_backbone": lr_bb, "lr_head": lr_hd,
            "composite_score": vm["composite"], "epoch_s": dt,
        })

        # Epoch 1 must NEVER be selectable as best
        if ep >= 2 or SMOKE_TEST:
            if vm["composite"] > best_score:
                best_score = vm["composite"]
                best_epoch = ep
                best_head_weights = head.get_weights()
                best_yamnet_weights = {v.name: v.numpy().copy() for v in yamnet_trainable}
                no_improve = 0
            else:
                no_improve += 1
        if ep >= MIN_EPOCHS and no_improve >= PATIENCE:
            log(f"[Fold {test_fold}] Early stopping triggered at epoch {ep} (best_epoch={best_epoch}).")
            break

    # Restore best weights
    if best_head_weights is not None:
        head.set_weights(best_head_weights)
        for v in yamnet_trainable:
            v.assign(best_yamnet_weights[v.name])
        log(f"[Fold {test_fold}] Restored best weights from Stage 2 epoch {best_epoch}.")

    # Assert YAMNet moving_mean / moving_variance are bit-identical to before training
    y_obj = yamnet._yamnet
    for v in y_obj.variables:
        if v.name in bn_stats_before:
            assert np.array_equal(v.numpy(), bn_stats_before[v.name]), f"YAMNet BN stats modified: {v.name}"
    # Assert head BN moving stats are bit-identical to their post-Stage-1 snapshot
    for bnl in head_bn_layers:
        m_before, v_before = head_bn_before[bnl.name]
        assert np.array_equal(bnl.moving_mean.numpy(), m_before), f"Head BN {bnl.name} moving_mean changed during Stage 2!"
        assert np.array_equal(bnl.moving_variance.numpy(), v_before), f"Head BN {bnl.name} moving_variance changed during Stage 2!"
    log(f"[PASS] All {len(bn_stats_before)} YAMNet BN stats and {len(head_bn_layers)} Head BN stats are bit-identical after training.")

    # Final Evaluation on Validation (fit temp), Test (once), OOD
    val_probs_raw = predict_eval_loader(yamnet, head, df_val)
    te_probs_raw = predict_eval_loader(yamnet, head, df_test)
    ood_probs_raw = predict_eval_loader(yamnet, head, df_ood)

    val_logits = np.log(np.clip(val_probs_raw, 1e-12, 1.0))
    te_logits = np.log(np.clip(te_probs_raw, 1e-12, 1.0))
    ood_logits = np.log(np.clip(ood_probs_raw, 1e-12, 1.0))
    temp = fit_temperature(val_logits, df_val["label_idx"].to_numpy())

    metrics = compute_eval_metrics(
        df_test["label_idx"].to_numpy(), softmax_np(te_logits / temp), df_test["source_dataset"].values,
        df_val["label_idx"].to_numpy(), softmax_np(val_logits / temp),
        df_ood["label_idx"].to_numpy(), softmax_np(ood_logits / temp),
    )
    metrics["best_stage2_epoch"] = best_epoch
    metrics["temperature"] = temp

    # Save outputs to /kaggle/working/
    pd.DataFrame(epoch_logs).to_csv(WORK_DIR / f"epoch_log_fold{test_fold}.csv", index=False)
    with open(WORK_DIR / f"metrics_fold{test_fold}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(WORK_DIR / f"per_source_distress_recall_fold{test_fold}.json", "w") as f:
        json.dump(metrics["per_source_distress_recall"], f, indent=2)
    with open(WORK_DIR / f"ood_fold{test_fold}.json", "w") as f:
        json.dump(metrics["ood"], f, indent=2)

    ckpt_dir = WORK_DIR / f"checkpoint_fold{test_fold}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    head.save_weights(str(ckpt_dir / "head.weights.h5"))
    np.savez(
        str(ckpt_dir / "yamnet_finetuned_weights.npz"),
        variable_names=np.array([v.name for v in yamnet_trainable], dtype=object),
        **{f"w_{i}": v.numpy() for i, v in enumerate(yamnet_trainable)},
    )

    if SMOKE_TEST:
        sec_per_ep = float(np.mean(s2_epoch_times))
        full_scale = 13100.0 / max(len(df_train), 1)
        est_ep_s = sec_per_ep * full_scale
        est_fold_min = (est_ep_s * 12) / 60.0
        log(f"[SMOKE_TEST ESTIMATE] {sec_per_ep:.1f}s/smoke_epoch -> ~{est_ep_s:.1f}s/full_epoch -> ~{est_fold_min:.1f} min/fold (12 epochs)")
        log(f"[SMOKE_TEST ESTIMATE] 5 folds total ~ {(est_fold_min * 5)/60.0:.2f} hours (MAX_HOURS={MAX_HOURS})")

    tf.keras.backend.clear_session()

# Execute folds in FOLD_ORDER respecting MAX_HOURS
folds_to_run = [2] if SMOKE_TEST else FOLD_ORDER
for f_idx in folds_to_run:
    elapsed_hours = (time.time() - RUN_START_TIME) / 3600.0
    if elapsed_hours >= MAX_HOURS:
        log(f"Stopping before fold {f_idx}: elapsed {elapsed_hours:.2f}h >= MAX_HOURS={MAX_HOURS}h")
        break
    run_fold(f_idx)
""")

CELL_SUMMARY = make_code_cell("""
# ============================================================================
# CELL 7: Final Comparison Table & KEEP vs KEEP RIDGE Decision Rule
# ============================================================================
rows = []
completed_folds = []
for f_idx in FOLD_ORDER:
    m_path = WORK_DIR / f"metrics_fold{f_idx}.json"
    if not m_path.exists():
        continue
    completed_folds.append(f_idx)
    ft = json.loads(m_path.read_text())
    rg = RIDGE_RESULTS[f_idx]
    ml = MLP_RESULTS.get(f_idx, {})

    for name, d in [("Ridge", rg), ("Frozen_MLP", ml), ("Step1B_Finetuned", ft)]:
        if not d:
            continue
        ps = d["per_source_distress_recall"]
        rows.append({
            "fold": f_idx,
            "model": name,
            "macro_f1": round(d["macro_f1"], 2),
            "distress_rec_5pct_far": round(d["far_operating_points"]["far_5pct"]["distress_recall"], 2),
            "distress_rec_10pct_far": round(d["far_operating_points"]["far_10pct"]["distress_recall"], 2),
            "urduser_distress": round(ps["urduser"]["distress_recall"] or 0.0, 2),
            "urduspeech_distress": round(ps["urduspeech"]["distress_recall"] or 0.0, 2),
            "audioset_distress": round(ps["audioset_scream"]["distress_recall"] or 0.0, 2),
            "ood_accuracy": round(d["ood"]["accuracy"], 2),
        })

df_comp = pd.DataFrame(rows)
df_comp.to_csv(WORK_DIR / "comparison_summary.csv", index=False)
print("=== PER-FOLD COMPARISON ===")
print(df_comp.to_string(index=False))

if len(completed_folds) > 0:
    print("\\n=== MEAN +/- STD ACROSS COMPLETED FOLDS ===")
    agg = df_comp.groupby("model")[["macro_f1", "distress_rec_5pct_far", "distress_rec_10pct_far", "urduser_distress", "urduspeech_distress", "ood_accuracy"]].agg(["mean", "std"])
    print(agg.round(2))

    ft_df = df_comp[df_comp["model"] == "Step1B_Finetuned"]
    rg_df = df_comp[df_comp["model"] == "Ridge"]

    beats_5far = ft_df["distress_rec_5pct_far"].mean() > rg_df["distress_rec_5pct_far"].mean()
    beats_10far = ft_df["distress_rec_10pct_far"].mean() > rg_df["distress_rec_10pct_far"].mean()
    no_loss_urduser = ft_df["urduser_distress"].mean() >= rg_df["urduser_distress"].mean() - 0.1
    no_loss_urduspeech = ft_df["urduspeech_distress"].mean() >= rg_df["urduspeech_distress"].mean() - 0.1
    no_loss_ood = ft_df["ood_accuracy"].mean() >= rg_df["ood_accuracy"].mean() - 0.1

    decision = "KEEP" if (beats_5far and beats_10far and no_loss_urduser and no_loss_urduspeech and no_loss_ood) else "KEEP RIDGE"
    print(f"\\n>>> FINAL DECISION: {decision} <<<")
    print(f"  Beats Ridge @ 5% FAR: {beats_5far} ({ft_df['distress_rec_5pct_far'].mean():.2f}% vs {rg_df['distress_rec_5pct_far'].mean():.2f}%)")
    print(f"  Beats Ridge @ 10% FAR: {beats_10far} ({ft_df['distress_rec_10pct_far'].mean():.2f}% vs {rg_df['distress_rec_10pct_far'].mean():.2f}%)")
    print(f"  No loss UrduSER: {no_loss_urduser} | UrduSpeech: {no_loss_urduspeech} | OOD: {no_loss_ood}")
""")

nb = {
    "cells": [
        CELL_TITLE,
        CELL_CONFIG,
        CELL_ENV,
        CELL_DATA,
        CELL_BASELINES,
        CELL_AUDIO_OPS,
        CELL_MODEL_TEST,
        CELL_TRAINING,
        CELL_SUMMARY,
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = Path(__file__).resolve().parent / "step1b_retry.ipynb"
out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Generated notebook: {out_path} ({len(nb['cells'])} cells)")
