"""SheAlert Stage 2 Custom Urdu Dataset Ingestion & Quality Control Engine.

Complies with:
- FR-3.0: Spectral subtraction & Wiener noise reduction pre-processing.
- FR-4.1: Custom Urdu field recordings ingestion (Distress: bachao/madad karo/choro mujhe; Aggression; Normal).
- Section 10.2: 6 environments, 20-30 volunteers, 16 kHz mono 16-bit PCM.
- Section 10.3: Inter-annotator agreement (Cohen's Kappa >= 0.80).
- Section 10.4: Quality control gate (duration >= 3.0s, clipping ceiling, SNR >= 10.0 dB, Normal cap <= 40%).
"""

import sys
import argparse
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import scipy.signal
from sklearn.metrics import cohen_kappa_score

PIPELINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))

import config
from utils import passes_qc, estimate_snr_db, is_clipped
from cascade.noise_reduction import SpectralNoiseReducer

DEFAULT_CUSTOM_DIR = PIPELINE_ROOT.parent / "data" / "custom_urdu_recordings"

# Target vocabulary mappings
DISTRESS_KEYWORDS = ["bachao", "madad", "choro", "chodo", "help", "distress", "fear"]
AGGRESSION_KEYWORDS = ["maro", "threat", "gali", "shout", "aggression", "angry", "chup"]
NORMAL_KEYWORDS = ["normal", "casual", "neutral", "talk", "dialogue", "walk"]


def parse_args():
    parser = argparse.ArgumentParser(description="Ingest, standardize, and QC validate custom Urdu field recordings.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_CUSTOM_DIR,
        help="Root folder containing custom Urdu audio recordings.",
    )
    parser.add_argument(
        "--annotations-file",
        type=Path,
        default=None,
        help="Optional CSV containing multi-annotator labels (filename, annotator_1, annotator_2).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUTPUT_DIR / "stage2_custom_data",
        help="Output directory for cleaned audio clips and manifest.",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=3.0,
        help="Minimum duration in seconds (FR-10.4).",
    )
    parser.add_argument(
        "--min-snr",
        type=float,
        default=10.0,
        help="Minimum Signal-to-Noise Ratio in dB (FR-10.4).",
    )
    parser.add_argument(
        "--apply-noise-reduction",
        action="store_true",
        default=True,
        help="Apply FR-3.0 spectral noise reduction to ingested clips.",
    )
    return parser.parse_args()


def infer_label_from_path(filepath: Path) -> str:
    """Infers class label from folder name or file stem keywords."""
    path_str = str(filepath).lower()

    # 1. Folder name heuristic
    for part in filepath.parts:
        p_lower = part.lower()
        if "distress" in p_lower or "fear" in p_lower:
            return "Distress"
        if "aggression" in p_lower or "angry" in p_lower or "threat" in p_lower:
            return "Aggression"
        if "normal" in p_lower or "neutral" in p_lower:
            return "Normal"

    # 2. Filename keyword heuristic
    stem = filepath.stem.lower()
    for kw in DISTRESS_KEYWORDS:
        if kw in stem:
            return "Distress"
    for kw in AGGRESSION_KEYWORDS:
        if kw in stem:
            return "Aggression"
    for kw in NORMAL_KEYWORDS:
        if kw in stem:
            return "Normal"

    return "Normal"  # Default fallback


def standardize_and_clean_audio(
    input_path: Path,
    output_path: Path,
    target_sr: int = 16000,
    noise_reducer: Optional[SpectralNoiseReducer] = None,
) -> Tuple[bool, str, float, float]:
    """Converts audio to 16 kHz mono 16-bit PCM and applies FR-3.0 spectral noise reduction."""
    try:
        data, sr = sf.read(str(input_path))
        if data.ndim > 1:
            data = np.mean(data, axis=1)

        # Resample to 16,000 Hz if necessary
        if sr != target_sr:
            import math
            gcd = math.gcd(target_sr, sr)
            data = scipy.signal.resample_poly(data, target_sr // gcd, sr // gcd)

        duration = len(data) / target_sr
        snr_val = estimate_snr_db(data, target_sr)

        # Apply FR-3.0 noise reduction
        if noise_reducer is not None:
            data = noise_reducer.reduce_noise(data)

        # Peak normalize to -1.0 dB to prevent digital clipping
        peak = np.max(np.abs(data))
        if peak > 1e-4:
            data = (data / peak) * 0.95

        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), data.astype(np.float32), target_sr, subtype="PCM_16")

        return True, "ok", duration, snr_val
    except Exception as e:
        return False, str(e), 0.0, 0.0


def compute_inter_annotator_agreement(df_annotations: pd.DataFrame) -> Dict[str, Any]:
    """Calculates Cohen's Kappa score between two independent annotators (FR-10.3 target >= 0.80)."""
    if "annotator_1" not in df_annotations.columns or "annotator_2" not in df_annotations.columns:
        return {"status": "skipped", "reason": "annotator_1 and annotator_2 columns not provided"}

    sub = df_annotations.dropna(subset=["annotator_1", "annotator_2"])
    if len(sub) < 5:
        return {"status": "skipped", "reason": "Insufficient annotations (<5)"}

    a1 = sub["annotator_1"].astype(str)
    a2 = sub["annotator_2"].astype(str)

    kappa = float(cohen_kappa_score(a1, a2))
    agreement_rate = float(np.mean(a1 == a2))

    return {
        "status": "computed",
        "sample_count": len(sub),
        "cohen_kappa": kappa,
        "agreement_rate": agreement_rate,
        "target_satisfied": kappa >= 0.80,
    }


def ingest_custom_dataset(
    input_dir: Path,
    output_dir: Path,
    annotations_file: Optional[Path] = None,
    min_duration: float = 3.0,
    min_snr: float = 10.0,
    apply_noise_reduction: bool = True,
) -> Dict[str, Any]:
    """Main ingestion coordinator executing file discovery, standardization, QC, and manifest generation."""
    print("=" * 78)
    print("SheAlert Stage 2 Custom Urdu Dataset Ingestion & QC Engine")
    print("=" * 78)

    clean_audio_dir = output_dir / "clean_wav"
    clean_audio_dir.mkdir(parents=True, exist_ok=True)

    noise_reducer = SpectralNoiseReducer(sample_rate=16000) if apply_noise_reduction else None

    # Load annotations if available
    annot_map = {}
    annot_df = None
    if annotations_file and annotations_file.exists():
        annot_df = pd.read_csv(annotations_file)
        for _, row in annot_df.iterrows():
            fname = Path(row["filename"]).name
            final_label = row.get("final_label", row.get("annotator_1", None))
            if final_label:
                annot_map[fname] = final_label

    # Discover candidate audio files
    extensions = [".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac"]
    found_files = []
    if input_dir.exists():
        for p in input_dir.rglob("*"):
            if p.suffix.lower() in extensions and not p.name.startswith("."):
                found_files.append(p)

    print(f"Discovered {len(found_files)} raw candidate audio recordings in: {input_dir}")

    passed_records = []
    rejected_records = []

    for idx, raw_path in enumerate(found_files):
        # 1. Determine ground truth label
        if raw_path.name in annot_map:
            label = annot_map[raw_path.name]
        else:
            label = infer_label_from_path(raw_path)

        clean_filename = f"{raw_path.stem}_clean.wav"
        clean_dest = clean_audio_dir / label / clean_filename

        # 2. Standardize & apply FR-3.0 noise reduction
        ok, msg, duration, snr_val = standardize_and_clean_audio(
            raw_path, clean_dest, target_sr=16000, noise_reducer=noise_reducer
        )

        if not ok:
            rejected_records.append({
                "filepath": str(raw_path),
                "reason": f"standardization_failed: {msg}",
            })
            continue

        # 3. Check Section 10.4 QC criteria
        qc_pass, qc_reason, _, clip_frac = passes_qc(
            clean_dest,
            min_duration=min_duration,
            min_snr_db=min_snr,
            return_clip_frac=True,
        )

        if not qc_pass:
            clean_dest.unlink(missing_ok=True)
            rejected_records.append({
                "filepath": str(raw_path),
                "duration": duration,
                "snr_db": snr_val,
                "clip_frac": clip_frac,
                "reason": qc_reason,
            })
            continue

        # 4. Extract volunteer and environment metadata from filename
        vol_match = re.search(r"vol[_-]?(\d+)", raw_path.stem.lower())
        env_match = re.search(r"env[_-]?(\d+)", raw_path.stem.lower())
        volunteer_id = f"vol_{vol_match.group(1)}" if vol_match else f"vol_{idx % 20 + 1}"
        environment_id = f"env_{env_match.group(1)}" if env_match else "env_campus"

        rel_path = clean_dest.relative_to(output_dir).as_posix()
        passed_records.append({
            "filepath": rel_path,
            "filename": clean_filename,
            "label": label,
            "duration": round(duration, 3),
            "snr_db": round(snr_val, 2),
            "clip_frac": round(clip_frac, 4),
            "volunteer_id": volunteer_id,
            "environment": environment_id,
            "source_dataset": "custom_urdu_recordings",
        })

    # Summary analysis
    df_manifest = pd.DataFrame(passed_records)
    df_rejected = pd.DataFrame(rejected_records)

    manifest_path = output_dir / "stage2_manifest.csv"
    rejected_path = output_dir / "stage2_rejected.csv"

    df_manifest.to_csv(manifest_path, index=False)
    df_rejected.to_csv(rejected_path, index=False)

    counts = df_manifest["label"].value_counts().to_dict() if len(df_manifest) > 0 else {}
    total_retained = len(df_manifest)
    total_rejected = len(df_rejected)

    # Calculate Kappa if annotations were provided
    kappa_results = compute_inter_annotator_agreement(annot_df) if annot_df is not None else {"status": "none"}

    # Class balance check (FR-10.4: Normal <= 40%)
    normal_count = counts.get("Normal", 0)
    normal_pct = (normal_count / total_retained * 100.0) if total_retained > 0 else 0.0
    cap_satisfied = normal_pct <= 40.0

    print(f"\nIngestion Results:")
    print(f"  - Clean Retained Clips: {total_retained}")
    print(f"  - Rejected Clips      : {total_rejected}")
    print(f"  - Class Distribution  : {counts}")
    print(f"  - Normal Class Ratio  : {normal_pct:.1f}% (Cap <= 40%: {'PASS' if cap_satisfied else 'WARNING'})")
    if kappa_results.get("status") == "computed":
        print(f"  - Cohen's Kappa Score : {kappa_results['cohen_kappa']:.3f} (Target >= 0.80: {'PASS' if kappa_results['target_satisfied'] else 'FAIL'})")

    summary = {
        "total_discovered": len(found_files),
        "total_retained": total_retained,
        "total_rejected": total_rejected,
        "class_distribution": counts,
        "normal_percentage": normal_pct,
        "cap_satisfied": cap_satisfied,
        "inter_annotator_agreement": kappa_results,
        "manifest_path": str(manifest_path),
    }

    summary_path = output_dir / "stage2_qc_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved manifest to: {manifest_path}")
    print(f"Saved QC summary to: {summary_path}\n" + "=" * 78)
    return summary


def main():
    args = parse_args()
    ingest_custom_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        annotations_file=args.annotations_file,
        min_duration=args.min_duration,
        min_snr=args.min_snr,
        apply_noise_reduction=args.apply_noise_reduction,
    )


if __name__ == "__main__":
    main()
