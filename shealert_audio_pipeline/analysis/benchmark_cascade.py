"""SheAlert Empirical 3-Tier Audio Cascade Benchmark (Module 3 & Objective OB-5).

Evaluates the real-world pass-through rates and early-exit efficiency of the 3-tier
acoustic cascade across representative samples from each dataset modality:
1. Ambient Noise: ESC-50 and UrbanSound8K (verifies low-power idle exit at Tier 1).
2. Normal Conversational Speech: UrduSpeech, CREMA-D, and RAVDESS (verifies DSP discard at Tier 2).
3. Acute Distress & Screams: AudioSet Screaming and SEMOUR (verifies trigger to Tier 3).

Measures and outputs:
- Stage exit distributions (Tier 1 Discard, Tier 2 Discard, Tier 3 Triggered).
- Latency per tier and overall speedup vs continuous always-on YAMNet.
- Effective battery and compute preservation ratio.
"""

import sys
import os
import time
from pathlib import Path
import pandas as pd
import numpy as np
import soundfile as sf
import librosa
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from cascade.cascade_engine import AudioCascadeEngine
from utils import resolve_relative_path
import config


def load_clip_16k(filepath: Path, target_sr: int = 16000) -> np.ndarray:
    """Loads audio, downmixes to mono, and resamples to 16 kHz."""
    try:
        y, sr = sf.read(str(filepath), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    except Exception:
        y, _ = librosa.load(str(filepath), sr=target_sr, mono=True)
    return y.astype(np.float32)


def main():
    manifest_path = config.OUTPUT_DIR / "training_manifest.csv"
    if not manifest_path.exists():
        print(f"Error: Manifest not found at {manifest_path}")
        return

    df = pd.read_csv(manifest_path)
    print(f"Loaded training manifest with {len(df)} clips.")

    # Select representative samples per category
    # 1. Ambient noise (UrbanSound8K + ESC-50)
    df_ambient = df[df["source_dataset"].isin(["urbansound8k", "esc50"])].sample(n=min(100, len(df)), random_state=42)

    # 2. Normal speech (UrduSpeech + CREMA-D + RAVDESS Normal)
    df_speech_normal = df[
        (df["label"] == "Normal") & (~df["source_dataset"].isin(["urbansound8k", "esc50"]))
    ].sample(n=min(100, len(df)), random_state=42)

    # 3. Acute screams / high-distress (AudioSet Screaming + SEMOUR Distress)
    df_distress = df[
        (df["label"] == "Distress") & (df["source_dataset"].isin(["audioset_scream", "semour"]))
    ].sample(n=min(100, len(df)), random_state=42)

    categories = {
        "Ambient Noise (UrbanSound8K / ESC-50)": df_ambient,
        "Normal Conversational Speech (UrduSpeech / CREMA-D / RAVDESS)": df_speech_normal,
        "Acute Distress & Screams (AudioSet / SEMOUR)": df_distress,
    }

    engine = AudioCascadeEngine(sample_rate=16000)

    print("\n" + "=" * 80)
    print("SHEALERT MODULE 3 — 3-TIER CASCADE EMPIRICAL BENCHMARK")
    print("=" * 80)

    results_summary = []

    for cat_name, df_subset in categories.items():
        print(f"\nEvaluating: {cat_name} (N = {len(df_subset)} clips)...")
        exit_counts = {"tier1_discard": 0, "tier2_discard": 0, "tier3_triggered": 0}
        latencies = []

        for _, row in tqdm(df_subset.iterrows(), total=len(df_subset), desc=cat_name[:25], ncols=80):
            p = resolve_relative_path(row["filepath"])
            if not p.exists():
                continue
            y = load_clip_16k(p)
            dec = engine.process_window(y)
            exit_counts[dec.exit_stage] += 1
            latencies.append(dec.total_latency_ms)

        total_tested = sum(exit_counts.values())
        if total_tested == 0:
            continue

        pct_t1 = (exit_counts["tier1_discard"] / total_tested) * 100.0
        pct_t2 = (exit_counts["tier2_discard"] / total_tested) * 100.0
        pct_t3 = (exit_counts["tier3_triggered"] / total_tested) * 100.0
        avg_lat = np.mean(latencies)

        results_summary.append({
            "category": cat_name,
            "total_clips": total_tested,
            "tier1_discard_pct": pct_t1,
            "tier2_discard_pct": pct_t2,
            "tier3_triggered_pct": pct_t3,
            "avg_latency_ms": avg_lat,
        })

        print(f"Results for {cat_name}:")
        print(f"  Tier 1 Early Exit (Voice Absent / Sleep) : {exit_counts['tier1_discard']:3d} ({pct_t1:5.1f}%)")
        print(f"  Tier 2 Early Exit (Normal Speech Discard): {exit_counts['tier2_discard']:3d} ({pct_t2:5.1f}%)")
        print(f"  Tier 3 Triggered  (YAMNet Invocation)   : {exit_counts['tier3_triggered']:3d} ({pct_t3:5.1f}%)")
        print(f"  Average Processing Latency               : {avg_lat:.2f} ms")

    # Overall Compute Reduction Analysis
    print("\n" + "=" * 80)
    print("COMPUTE & BATTERY CONSERVATION SUMMARY")
    print("=" * 80)
    summary_df = pd.DataFrame(results_summary)
    for _, r in summary_df.iterrows():
        cat = r["category"].split("(")[0].strip()
        discard_rate = r["tier1_discard_pct"] + r["tier2_discard_pct"]
        print(f"* {cat:<32}: {discard_rate:5.1f}% early discarded before YAMNet (Avg latency: {r['avg_latency_ms']:.2f} ms)")

    # Save benchmark table
    out_csv = config.OUTPUT_DIR / "cascade_benchmark_results.csv"
    summary_df.to_csv(out_csv, index=False)
    print(f"\nSaved empirical benchmark results to: {out_csv}")


if __name__ == "__main__":
    main()
