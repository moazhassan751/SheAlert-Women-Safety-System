"""Verify exported Kaggle Step 1B dataset against verified splits and cached embeddings."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_ROOT = REPO_ROOT / "shealert_audio_pipeline"
DATASET_DIR = Path(__file__).resolve().parent / "kaggle_dataset"

sys.path.insert(0, str(PIPELINE_ROOT))
from models.yamnet_classifier import load_yamnet_backbone  # noqa: E402


TARGET_SAMPLES = 48000  # 3.0 s at 16 kHz


def eval_window_rule(y: np.ndarray) -> np.ndarray:
    """Match cache_embeddings.py: stored audio is already full-clip peak-normalized.

    Take 3.0 s center crop (start = (len - 48000)//2) or zero-pad at end if shorter.
    Do NOT normalize again after cropping.
    """
    if len(y) > TARGET_SAMPLES:
        start = (len(y) - TARGET_SAMPLES) // 2
        y = y[start : start + TARGET_SAMPLES]
    elif len(y) < TARGET_SAMPLES:
        y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode="constant")
    return y.astype(np.float32)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_cosine_check(
    df_cv: pd.DataFrame,
    cached_embs_aligned: np.ndarray,
    yamnet_model,
    n_clips: int,
    seed: int,
    require_all_above_0999: bool = True,
    min_threshold: float = 0.999,
):
    rng = np.random.default_rng(seed)
    sample_indices = rng.choice(len(df_cv), size=n_clips, replace=False)
    sims = []
    low_sims = []
    for idx in sample_indices:
        row = df_cv.iloc[idx]
        wav, sr = sf.read(str(DATASET_DIR / row["audio_path"]), dtype="float32")
        assert sr == 16000 and wav.ndim == 1
        win = eval_window_rule(wav)
        _, emb_patches, _ = yamnet_model(tf.constant(win, dtype=tf.float32))
        emb_np = emb_patches.numpy()
        recomputed = np.concatenate([np.mean(emb_np, axis=0), np.max(emb_np, axis=0)], axis=0).astype(np.float32)
        cached_vec = cached_embs_aligned[idx]
        sim = cosine_sim(recomputed, cached_vec)
        sims.append(sim)
        if sim <= 0.999:
            low_sims.append((row["clip_id"], row["source_dataset"], float(row["duration_s"]), sim))
    sims = np.array(sims)
    print(
        f"[{n_clips}-clip check] min={sims.min():.6f}, mean={sims.mean():.6f}, "
        f"median={np.median(sims):.6f}, below_0.999={len(low_sims)}"
    )
    if require_all_above_0999:
        if low_sims:
            print(f"Clips <= 0.999 ({len(low_sims)}):")
            for item in low_sims[:25]:
                print(f"  clip_id={item[0]} | source={item[1]} | duration={item[2]:.3f}s | cos_sim={item[3]:.6f}")
            raise AssertionError(f"{n_clips}-clip check failed: {len(low_sims)} clips <= 0.999 (min={sims.min():.6f})")
        print(f"[PASS] All {n_clips} clips have cosine similarity > 0.999.")
    else:
        assert float(sims.min()) > min_threshold, (
            f"{n_clips}-clip check failed: min={sims.min():.6f} <= {min_threshold}"
        )
        print(f"[PASS] {n_clips}-clip check passed (min={sims.min():.6f} > {min_threshold}).")


def main() -> int:
    manifest_path = DATASET_DIR / "manifest.csv"
    ood_path = DATASET_DIR / "ood_manifest.csv"
    assert manifest_path.exists(), f"Missing {manifest_path}"
    assert ood_path.exists(), f"Missing {ood_path}"
    assert not (DATASET_DIR / "stage1_head_best.keras").exists(), "stage1_head_best.keras should be removed!"

    df_cv = pd.read_csv(manifest_path)
    df_ood = pd.read_csv(ood_path)
    print(f"Loaded manifest.csv ({len(df_cv)} rows) and ood_manifest.csv ({len(df_ood)} rows)")

    for name, df in [("manifest.csv", df_cv), ("ood_manifest.csv", df_ood)]:
        for p_str in df["audio_path"]:
            assert not Path(p_str).is_absolute(), f"Absolute path found in {name}: {p_str}"
            full_p = DATASET_DIR / p_str
            assert full_p.exists(), f"Missing exported audio file in {name}: {full_p}"
    print("[PASS] All 21,965 exported audio paths exist and are relative.")

    for rel_asset in [
        "cached_embeddings/center_3s/fold_0.npz",
        "cached_embeddings/center_3s/fold_1.npz",
        "cached_embeddings/center_3s/fold_2.npz",
        "cached_embeddings/center_3s/fold_3.npz",
        "cached_embeddings/center_3s/fold_4.npz",
        "cached_embeddings/center_3s/fold_ood.npz",
        "models/yamnet_classifier.py",
        "verified_head_variants.json",
    ]:
        assert (DATASET_DIR / rel_asset).exists(), f"Missing asset: {rel_asset}"
    print("[PASS] All supporting assets present (stage1_head_best.keras removed).")

    group_folds = df_cv.groupby("group_id")["fold"].nunique()
    leaked_groups = group_folds[group_folds > 1]
    assert len(leaked_groups) == 0, f"Group leakage across folds: {leaked_groups.to_dict()}"
    print("[PASS] Zero group_id leakage across CV folds.")

    splits_df = pd.read_csv(PIPELINE_ROOT / "output" / "splits.csv")
    audit_df = pd.read_csv(PIPELINE_ROOT / "output" / "label_assignment_audit.csv")
    excluded = set(audit_df.loc[audit_df["exclude_for_verified_eval"].astype(bool), "filepath"].astype(str))
    verified_splits = splits_df[~splits_df["filepath"].astype(str).isin(excluded)].copy()

    verified_cv = verified_splits[verified_splits["fold"].astype(str) != "ood"]
    verified_ood = verified_splits[verified_splits["fold"].astype(str) == "ood"]
    assert len(df_cv) == len(verified_cv) == 21889, f"Expected 21889 CV rows, got {len(df_cv)}"
    assert len(df_ood) == len(verified_ood) == 76, f"Expected 76 OOD rows, got {len(df_ood)}"

    print("\n--- Counts per Fold (CV) ---")
    print(df_cv["fold"].value_counts().sort_index().to_string())
    print("\n--- Counts per Label (CV) ---")
    print(df_cv["label"].value_counts().to_string())
    print("\n--- Counts per Source (CV) ---")
    print(df_cv["source_dataset"].value_counts().to_string())
    print("\n--- Counts per Label (OOD) ---")
    print(df_ood["label"].value_counts().to_string())

    print("\nLoading cached center_3s embeddings for cosine similarity checks...")
    cached_by_fold = {}
    for f in range(5):
        npz = np.load(DATASET_DIR / "cached_embeddings" / "center_3s" / f"fold_{f}.npz", allow_pickle=True)
        keep = np.array([str(p) not in excluded for p in npz["filepaths"]], dtype=bool)
        embs = np.concatenate([npz["mean_embeddings"], npz["max_embeddings"]], axis=1)[keep]
        cached_by_fold[str(f)] = embs

    fold_pos = {str(f): 0 for f in range(5)}
    cached_embs_aligned = []
    for _, row in df_cv.iterrows():
        f_str = str(row["fold"])
        pos = fold_pos[f_str]
        cached_embs_aligned.append(cached_by_fold[f_str][pos])
        fold_pos[f_str] = pos + 1
    cached_embs_aligned = np.array(cached_embs_aligned, dtype=np.float32)

    print("Loading YAMNet backbone...")
    yamnet_model = load_yamnet_backbone()

    run_cosine_check(df_cv, cached_embs_aligned, yamnet_model, n_clips=200, seed=42, require_all_above_0999=True)
    run_cosine_check(df_cv, cached_embs_aligned, yamnet_model, n_clips=500, seed=123, require_all_above_0999=False, min_threshold=0.995)

    total_bytes = sum(p.stat().st_size for p in DATASET_DIR.rglob("*") if p.is_file())
    total_gb = total_bytes / (1024 ** 3)
    print(f"\nTotal dataset size: {total_gb:.3f} GB ({total_bytes / (1024**2):.1f} MB)")
    if total_gb > 6.0:
        print("STOP: Dataset size exceeds 6 GB!")
        return 2

    print("\nALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
