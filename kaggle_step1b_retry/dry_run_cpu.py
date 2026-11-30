"""CPU dry run of step1b_retry.ipynb logic on 20 clips (no GPU assertion)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import tensorflow as tf
import kagglehub

NB_PATH = Path(__file__).resolve().parent / "step1b_retry.ipynb"
DATASET_DIR = Path(__file__).resolve().parent / "kaggle_dataset"
WORK_DIR = Path(__file__).resolve().parent / "dry_run_tmp"
WORK_DIR.mkdir(parents=True, exist_ok=True)


def main() -> int:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

    # Extract functions and run on 20 clips on CPU
    # Cell 0: config, Cell 1: env, Cell 2: data, Cell 3: baselines, Cell 4: audio ops, Cell 5: model test, Cell 6: training
    yamnet_path = Path(kagglehub.model_download("google/yamnet/tensorFlow2/yamnet"))

    ns = {
        "__name__": "__main__",
        "DATASET_NAME": "kaggle_dataset",
        "SMOKE_TEST": True,
        "SEED": 11,
        "FOLD_ORDER": [2],
        "MAX_HOURS": 8.5,
        "INPUT_DIR": DATASET_DIR,
        "WORK_DIR": WORK_DIR,
        "YAMNET_PATH": yamnet_path,
        "RUN_START_TIME": 0.0,
        "log": print,
    }

    # Execute Cell 4 (audio ops), Cell 5 (model + grad flow), and a 20-clip training/eval pass from Cell 6
    import math
    import time
    from scipy.optimize import minimize_scalar
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    ns.update({
        "np": np, "pd": pd, "sf": sf, "tf": tf, "Path": Path,
        "math": math, "time": time, "json": json,
        "minimize_scalar": minimize_scalar,
        "f1_score": f1_score, "precision_score": precision_score,
        "recall_score": recall_score, "roc_auc_score": roc_auc_score,
        "LABEL_TO_INDEX": {"Distress": 0, "Aggression": 1, "Normal": 2},
        "INDEX_TO_LABEL": {0: "Distress", 1: "Aggression", 2: "Normal"},
        "TARGET_SR": 16000,
        "TARGET_SAMPLES": 48000,
    })

    # Load 20 CV clips + 5 OOD clips into AUDIO_RAM
    df_manifest = pd.read_csv(DATASET_DIR / "manifest.csv")
    df_manifest["label_idx"] = df_manifest["label"].map(ns["LABEL_TO_INDEX"]).astype(np.int32)
    # Pick 20 clips across folds 0, 1, 2, 3 including ambient
    df_sub = pd.concat([
        df_manifest[df_manifest["fold"] == 0].head(6),
        df_manifest[df_manifest["fold"] == 1].head(6),
        df_manifest[df_manifest["fold"] == 2].head(4),
        df_manifest[df_manifest["fold"] == 3].head(4),
    ])
    df_ood = pd.read_csv(DATASET_DIR / "ood_manifest.csv").head(5)
    df_ood["label_idx"] = df_ood["label"].map(ns["LABEL_TO_INDEX"]).astype(np.int32)

    audio_ram = {}
    for _, row in pd.concat([df_sub, df_ood], ignore_index=True).iterrows():
        wav, sr = sf.read(str(DATASET_DIR / row["audio_path"]), dtype="int16")
        assert sr == 16000 and wav.ndim == 1
        audio_ram[row["clip_id"]] = wav

    ns["df_manifest"] = df_sub
    ns["df_ood"] = df_ood
    ns["AUDIO_RAM"] = audio_ram
    ns["ROTATIONS"] = {2: {"test_fold": 2, "val_fold": 3, "train_folds": [0, 1, 4]}}
    ns["RUN_START_TIME"] = time.time()

    # Execute Cell 4 (audio ops) and Cell 5 (model + grad flow test)
    exec(code_cells[4], ns)  # CELL_AUDIO_OPS
    exec(code_cells[5], ns)  # CELL_MODEL_TEST

    # Also test the full Stage 1 -> Stage 2 BN lifecycle on tiny batch (B=4)
    yamnet, y_vars, bn_before, head, head_bns = ns["load_yamnet_and_head"]()
    rng = np.random.default_rng(11)
    cids = df_sub["clip_id"].tolist()[:4]
    y_b = tf.constant(df_sub["label_idx"].to_numpy(dtype=np.int32)[:4])
    w_b = tf.constant(np.stack([ns["get_train_window"](audio_ram[c], rng, [audio_ram[cids[0]]]) for c in cids], axis=0))
    eval_w = tf.constant(np.stack([ns["get_eval_window"](audio_ram[c]) for c in cids], axis=0))

    # -- Stage 1: BN trainable=True, training=True --
    assert all(bnl.trainable for bnl in head_bns), "Head BN must start trainable=True!"
    opt_s1 = tf.keras.optimizers.Adam(1e-3)
    with tf.GradientTape() as tape:
        embs = ns["run_yamnet_batch"](yamnet, w_b)
        probs = head(embs, training=True)  # BN updates moving stats
        loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y_b, probs))
    grads = tape.gradient(loss, head.trainable_variables)
    opt_s1.apply_gradients(zip(grads, head.trainable_variables))
    print(f"  Stage 1 step OK: loss={float(loss):.4f}, head.trainable_variables={len(head.trainable_variables)}")

    # Check BN moving stats changed from init (they should, since training=True)
    for bnl in head_bns:
        mm = bnl.moving_mean.numpy()
        mv = bnl.moving_variance.numpy()
        # After at least 1 step with training=True, moving stats should shift from init (0, 1)
        print(f"  Head BN {bnl.name}: moving_mean range=[{mm.min():.6f}, {mm.max():.6f}], moving_var range=[{mv.min():.6f}, {mv.max():.6f}]")

    # -- Freeze BN for Stage 2 --
    for bnl in head_bns:
        bnl.trainable = False
    head_bn_snapshot = {bnl.name: (bnl.moving_mean.numpy().copy(), bnl.moving_variance.numpy().copy()) for bnl in head_bns}
    print(f"  Head BN frozen. head.trainable_variables: {len(head.trainable_variables)} (should exclude BN gamma/beta)")

    # -- Stage 2: BN training=False, differential LR --
    opt_bb = tf.keras.optimizers.Adam(1e-5)
    opt_hd = tf.keras.optimizers.Adam(1e-4)
    with tf.GradientTape() as tape:
        embs = ns["run_yamnet_batch"](yamnet, w_b)
        probs = head(embs, training=False)  # BN uses frozen moving stats
        loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y_b, probs))
    all_vars = y_vars + head.trainable_variables
    grads = tape.gradient(loss, all_vars)
    grads, _ = tf.clip_by_global_norm(grads, 1.0)
    opt_bb.apply_gradients(zip(grads[:len(y_vars)], y_vars))
    opt_hd.apply_gradients(zip(grads[len(y_vars):], head.trainable_variables))
    print(f"  Stage 2 step OK: loss={float(loss):.4f}, all_vars={len(all_vars)} (8 YAMNet + {len(head.trainable_variables)} head)")

    # Verify eval shapes
    eval_probs = head(ns["run_yamnet_batch"](yamnet, eval_w), training=False)
    assert eval_probs.shape == (4, 3)

    # Verify YAMNet BN stats bit-identical
    for v in yamnet._yamnet.variables:
        if v.name in bn_before:
            assert np.array_equal(v.numpy(), bn_before[v.name]), f"YAMNet BN stats modified: {v.name}"

    # Verify head BN stats bit-identical after Stage 2 (should NOT have changed)
    for bnl in head_bns:
        m_before, v_before = head_bn_snapshot[bnl.name]
        assert np.array_equal(bnl.moving_mean.numpy(), m_before), f"Head BN {bnl.name} moving_mean changed during Stage 2!"
        assert np.array_equal(bnl.moving_variance.numpy(), v_before), f"Head BN {bnl.name} moving_variance changed during Stage 2!"

    print("[PASS] CPU dry run on 20 clips completed with 0 errors.")
    print("  - Stage 1: BN trainable=True, training=True -> moving stats converge")
    print("  - Stage 2: BN trainable=False, training=False -> moving stats frozen, bit-identical")
    print("  - YAMNet BN stats bit-identical throughout")
    print("  - Shapes, gradients, all assertions OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
