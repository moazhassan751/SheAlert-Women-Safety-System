"""Export full-length 16 kHz mono 16-bit PCM WAV dataset for Kaggle Step 1B retry.

Writes everything into kaggle_step1b_retry/kaggle_dataset/ without modifying any
existing files in the repository.
"""

from __future__ import annotations

import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Tuple

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_ROOT = REPO_ROOT / "shealert_audio_pipeline"
sys.path.insert(0, str(PIPELINE_ROOT))

from utils import resolve_relative_path  # noqa: E402

TARGET_SR = 16000
EXPORT_DIR = Path(__file__).resolve().parent / "kaggle_dataset"
AUDIO_DIR = EXPORT_DIR / "audio"


def load_and_preprocess_audio_exact(filepath: Path, target_sr: int = TARGET_SR) -> np.ndarray:
    """Exact copy of cache_embeddings.py load_and_preprocess_audio()."""
    try:
        y, sr = sf.read(str(filepath), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    except Exception:
        # Fallback for MP3 or non-standard headers
        y, _ = librosa.load(str(filepath), sr=target_sr, mono=True)

    # If shorter than 1 second (16000 samples), pad with trailing zeros
    min_samples = target_sr
    if len(y) < min_samples:
        y = np.pad(y, (0, min_samples - len(y)), mode="constant")

    # Peak normalization on the FULL clip
    max_val = np.max(np.abs(y))
    if max_val > 1e-6:
        y = y / max_val

    return y.astype(np.float32)


def export_one_clip(row_dict: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    """Export one clip to audio/<clip_id>.wav as full-clip-normalized 16 kHz mono PCM_16 WAV."""
    clip_id = row_dict["clip_id"]
    rel_src = row_dict["filepath"]
    abs_src = resolve_relative_path(rel_src)
    if not abs_src.exists():
        return row_dict, f"MISSING: {abs_src}"

    out_rel = f"audio/{clip_id}.wav"
    out_abs = EXPORT_DIR / out_rel

    y = load_and_preprocess_audio_exact(abs_src, target_sr=TARGET_SR)
    y_clipped = np.clip(y, -1.0, 1.0)
    sf.write(str(out_abs), y_clipped, TARGET_SR, subtype="PCM_16")
    duration_s = float(len(y_clipped) / TARGET_SR)

    row_dict["audio_path"] = out_rel
    row_dict["duration_s"] = round(duration_s, 6)
    return row_dict, "OK"


def load_verified_manifest_df() -> pd.DataFrame:
    """Load output/splits.csv and apply the exact verified exclusion rules."""
    splits_path = PIPELINE_ROOT / "output" / "splits.csv"
    audit_path = PIPELINE_ROOT / "output" / "label_assignment_audit.csv"
    suspect_path = PIPELINE_ROOT / "label_check" / "suspect_rows.csv"
    multi_path = PIPELINE_ROOT / "label_check" / "multi_match_rows.csv"

    df = pd.read_csv(splits_path)
    audit = pd.read_csv(audit_path)

    excluded_paths = set(
        audit.loc[audit["exclude_for_verified_eval"].astype(bool), "filepath"].astype(str)
    )
    df = df[~df["filepath"].astype(str).isin(excluded_paths)].copy()

    if suspect_path.exists() and multi_path.exists():
        df_sus = pd.read_csv(suspect_path)
        df_multi = pd.read_csv(multi_path)
        anxious_only = set(df_sus[df_sus["suspect_reason"] == "distress_only_anxious"]["clip_filename"])
        threat_only = set(df_sus[df_sus["suspect_reason"] == "aggression_only_threat"]["clip_filename"])
        multi_only = set(df_multi["clip_filename"])
        drop_set = threat_only.union(multi_only)

        filenames = df["filepath"].apply(lambda p: Path(str(p)).name)
        df = df[~filenames.isin(drop_set)].copy()
        anxious_mask = df["filepath"].apply(lambda p: Path(str(p)).name in anxious_only)
        df.loc[anxious_mask, "label"] = "Normal"

    return df.reset_index(drop=True)


def main() -> int:
    t0 = time.time()
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    # Remove stage1_head_best.keras if present from earlier export (leakage fix)
    old_head = EXPORT_DIR / "stage1_head_best.keras"
    if old_head.exists():
        old_head.unlink()
        print("Removed stage1_head_best.keras from kaggle_dataset/ (no warm start / no leakage).")

    print("Loading verified splits.csv with exclusion rules...")
    df = load_verified_manifest_df()
    print(f"Total verified rows (CV + OOD): {len(df)}")

    df["clip_id"] = [f"clip_{i:05d}" for i in range(len(df))]
    records = df.to_dict(orient="records")
    exported_records = []
    errors = []

    print(f"Re-exporting {len(records)} clips to {AUDIO_DIR} (full-clip normalized 16 kHz mono PCM_16)...")
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(export_one_clip, r) for r in records]
        done_count = 0
        for fut in as_completed(futures):
            rec, status = fut.result()
            if status != "OK":
                errors.append((rec["clip_id"], status))
            else:
                exported_records.append(rec)
            done_count += 1
            if done_count % 2000 == 0 or done_count == len(records):
                elapsed = time.time() - t0
                rate = done_count / max(elapsed, 1e-6)
                print(f"  Exported {done_count}/{len(records)} ({rate:.1f} clips/s, {elapsed:.1f}s elapsed)")

    if errors:
        print(f"ERROR: {len(errors)} clips failed export! First 5: {errors[:5]}")
        return 1

    rec_by_id = {r["clip_id"]: r for r in exported_records}
    ordered_records = [rec_by_id[f"clip_{i:05d}"] for i in range(len(df))]
    df_out = pd.DataFrame(ordered_records)

    cols = ["clip_id", "label", "source_dataset", "fold", "group_id", "audio_path", "duration_s"]
    df_cv = df_out[df_out["fold"].astype(str) != "ood"][cols].copy()
    df_ood = df_out[df_out["fold"].astype(str) == "ood"][cols].copy()

    df_cv.to_csv(EXPORT_DIR / "manifest.csv", index=False)
    df_ood.to_csv(EXPORT_DIR / "ood_manifest.csv", index=False)
    print(f"Saved manifest.csv ({len(df_cv)} rows) and ood_manifest.csv ({len(df_ood)} rows)")

    # Copy supporting assets
    emb_dst = EXPORT_DIR / "cached_embeddings" / "center_3s"
    emb_dst.mkdir(parents=True, exist_ok=True)
    emb_src = PIPELINE_ROOT / "output" / "cached_embeddings" / "center_3s"
    for fname in ["fold_0.npz", "fold_1.npz", "fold_2.npz", "fold_3.npz", "fold_4.npz", "fold_ood.npz"]:
        shutil.copy2(emb_src / fname, emb_dst / fname)

    models_dst = EXPORT_DIR / "models"
    models_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        PIPELINE_ROOT / "models" / "yamnet_classifier.py",
        models_dst / "yamnet_classifier.py",
    )
    shutil.copy2(
        PIPELINE_ROOT / "output" / "verified_head_variants.json",
        EXPORT_DIR / "verified_head_variants.json",
    )

    total_bytes = sum(p.stat().st_size for p in EXPORT_DIR.rglob("*") if p.is_file())
    total_gb = total_bytes / (1024 ** 3)
    print(f"\nExport complete in {time.time() - t0:.1f}s.")
    print(f"Total dataset size: {total_gb:.3f} GB")
    if total_gb > 6.0:
        print("WARNING: Dataset size exceeds 6 GB!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
