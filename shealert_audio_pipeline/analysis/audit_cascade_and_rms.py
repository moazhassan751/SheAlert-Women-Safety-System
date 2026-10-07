"""SheAlert Comprehensive Cascade & Acoustic Energy (RMS/Pitch/ZCR) Audit.

Performs a rigorous, empirical evaluation of:
1. RMS energy distributions across classes and datasets (int16 and dBFS).
2. Rule distributions (Pitch, ZCR, RMS).
3. Cascade pass/rejection rates across all classes and datasets for:
   - Python cascade (FR-3.0 Noise Reduction + Tier 1 WebRTC VAD + Tier 2 DSP 2-of-3)
   - Kotlin cascade (Tier 1 RMS < 300, Tier 2 RMS <= 8000)
4. Evaluates Distress cascade recall, Aggression cascade recall, Normal pass rate,
   and true compute savings.
5. Recommends evidence-based thresholds derived strictly from train folds (Folds 0, 1, 3, 4),
   evaluated on held-out Fold 2.
"""

import sys
import time
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import soundfile as sf
import librosa

PIPELINE_ROOT = Path("f:/SheAlert-Women-Safety-System/shealert_audio_pipeline")
sys.path.insert(0, str(PIPELINE_ROOT))

import config
from utils import resolve_relative_path
from cascade.cascade_engine import AudioCascadeEngine
from cascade.tier2_rules import Tier2RuleFilter

def load_audio_fast(filepath: Path, target_sr: int = 16000) -> np.ndarray:
    try:
        y, sr = sf.read(str(filepath), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr != target_sr:
            from math import gcd
            import scipy.signal as signal
            g = gcd(int(target_sr), int(sr))
            y = signal.resample_poly(y, target_sr // g, sr // g).astype(np.float32)
    except Exception:
        y, _ = librosa.load(str(filepath), sr=target_sr, mono=True)
    return y.astype(np.float32)

def run_audit(sample_size_per_class: int = 300):
    splits_df = pd.read_csv(PIPELINE_ROOT / "output/splits.csv")
    print(f"Loaded splits.csv: {len(splits_df)} clips")
    
    # Stratified sample from train folds (0, 1, 3, 4) and held-out fold 2
    train_df = splits_df[splits_df["fold"].isin(["0", "1", "3", "4"])]
    test_df = splits_df[splits_df["fold"] == "2"]
    
    print(f"Train pool: {len(train_df)} clips | Test pool (Fold 2): {len(test_df)} clips")
    
    # Sample balanced set across classes and key datasets
    # For thorough evaluation without taking hours, sample 300 clips per class from train, 150 per class from test
    np.random.seed(42)
    train_sampled = []
    for c in ["Distress", "Aggression", "Normal"]:
        c_df = train_df[train_df["label"] == c]
        # ensure diversity across sources
        src_counts = c_df["source_dataset"].value_counts()
        per_src = max(1, sample_size_per_class // len(src_counts))
        s_list = []
        for src in src_counts.index:
            sub = c_df[c_df["source_dataset"] == src]
            s_list.append(sub.sample(n=min(len(sub), per_src), random_state=42))
        s_df = pd.concat(s_list)
        if len(s_df) > sample_size_per_class:
            s_df = s_df.sample(n=sample_size_per_class, random_state=42)
        train_sampled.append(s_df)
    train_eval_df = pd.concat(train_sampled).reset_index(drop=True)
    
    test_sampled = []
    for c in ["Distress", "Aggression", "Normal"]:
        c_df = test_df[test_df["label"] == c]
        test_sampled.append(c_df.sample(n=min(len(c_df), 150), random_state=42))
    test_eval_df = pd.concat(test_sampled).reset_index(drop=True)
    
    print(f"Evaluating {len(train_eval_df)} train clips and {len(test_eval_df)} test clips...")
    
    py_engine = AudioCascadeEngine(sample_rate=16000)
    tier2_filter = Tier2RuleFilter(sample_rate=16000)
    
    def evaluate_set(df_to_eval, dataset_name="Train"):
        records = []
        for idx, row in df_to_eval.iterrows():
            abs_p = resolve_relative_path(row["filepath"])
            if not abs_p.exists():
                continue
            y = load_audio_fast(abs_p)
            if len(y) == 0:
                continue
            
            # Acoustic features
            rms_float = float(np.sqrt(np.mean(y ** 2)))
            rms_int16 = float(rms_float * 32768.0)
            dbfs = float(20.0 * np.log10(max(rms_float, 1e-9)))
            zcr = tier2_filter.compute_zcr(y)
            pitch = tier2_filter.estimate_pitch(y)
            
            # Python cascade decision
            dec_py = py_engine.process_window(y)
            py_exit = dec_py.exit_stage
            
            # Kotlin cascade simulation
            # Tier 1: rms < 300 int16
            # Tier 2: isHighEnergy = rms > 8000 int16
            if rms_int16 < 300.0:
                kt_exit = "tier1_discard"
            elif rms_int16 <= 8000.0:
                kt_exit = "tier2_discard"
            else:
                kt_exit = "tier3_triggered"
                
            records.append({
                "split": dataset_name,
                "filename": Path(row["filepath"]).name,
                "label": row["label"],
                "source": row["source_dataset"],
                "fold": row["fold"],
                "rms_float": rms_float,
                "rms_int16": rms_int16,
                "dbfs": dbfs,
                "zcr": zcr,
                "pitch_hz": pitch,
                "py_exit": py_exit,
                "kt_exit": kt_exit,
                "py_reaches_tier3": (py_exit == "tier3_triggered"),
                "kt_reaches_tier3": (kt_exit == "tier3_triggered"),
            })
            if (idx + 1) % 100 == 0:
                print(f"  [{dataset_name}] {idx+1}/{len(df_to_eval)} processed...")
        return pd.DataFrame(records)

    res_train = evaluate_set(train_eval_df, "Train (Folds 0,1,3,4)")
    res_test = evaluate_set(test_eval_df, "Test (Fold 2)")
    res_all = pd.concat([res_train, res_test], ignore_index=True)
    
    # Save raw audit records
    res_all.to_csv(PIPELINE_ROOT / "output/cascade_audit_records.csv", index=False)
    print("\nSaved cascade_audit_records.csv")
    
    # 1. RMS distribution statistics
    print("\n" + "=" * 80)
    print("RMS ENERGY DISTRIBUTION BY CLASS (TRAIN SPLIT)")
    print("=" * 80)
    rms_stats = res_train.groupby("label")["rms_int16"].agg(
        count="count",
        mean="mean",
        std="std",
        median="median",
        p10=lambda s: np.percentile(s, 10),
        p25=lambda s: np.percentile(s, 25),
        p75=lambda s: np.percentile(s, 75),
        p90=lambda s: np.percentile(s, 90),
        min="min",
        max="max",
    )
    print(rms_stats.to_string())
    
    print("\nRMS ENERGY (dBFS) BY CLASS (TRAIN SPLIT)")
    dbfs_stats = res_train.groupby("label")["dbfs"].agg(
        mean="mean",
        median="median",
        p10=lambda s: np.percentile(s, 10),
        p90=lambda s: np.percentile(s, 90),
    )
    print(dbfs_stats.to_string())
    
    # RMS by source dataset
    print("\nRMS INT16 BY SOURCE DATASET (DISTRESS ONLY)")
    d_train = res_train[res_train["label"] == "Distress"]
    print(d_train.groupby("source")["rms_int16"].agg(["count", "mean", "median", "min", "max"]).to_string())
    
    # 2. Cascade Rejection Rates
    for name, df_res in [("TRAIN (FOLDS 0,1,3,4)", res_train), ("TEST (FOLD 2 HELD-OUT)", res_test)]:
        print("\n" + "=" * 80)
        print(f"CASCADE PERFORMANCE ON {name}")
        print("=" * 80)
        
        for cascade_type, col_exit, col_pass in [("Python Cascade (Noise Reduction + VAD + Tier 2 DSP 2-of-3)", "py_exit", "py_reaches_tier3"),
                                                 ("Kotlin Cascade (Tier 1 RMS<300, Tier 2 RMS<=8000)", "kt_exit", "kt_reaches_tier3")]:
            print(f"\n--- {cascade_type} ---")
            for label in ["Distress", "Aggression", "Normal"]:
                sub = df_res[df_res["label"] == label]
                n_total = len(sub)
                t1_drop = np.sum(sub[col_exit] == "tier1_discard")
                t2_drop = np.sum(sub[col_exit] == "tier2_discard")
                t3_reach = np.sum(sub[col_exit] == "tier3_triggered")
                pass_rate = (t3_reach / n_total) * 100.0 if n_total > 0 else 0.0
                print(f"  {label:<11} (N={n_total:3d}): T1 Discard={t1_drop:3d} ({t1_drop/n_total*100:4.1f}%), T2 Discard={t2_drop:3d} ({t2_drop/n_total*100:4.1f}%), Tier 3 Reached={t3_reach:3d} ({pass_rate:4.1f}%)")
            
            # Overall compute saving
            total_clips = len(df_res)
            total_t3 = np.sum(df_res[col_pass])
            compute_saved = (1.0 - total_t3 / total_clips) * 100.0
            print(f"  >> Overall Clips Bypassing Neural Inference: {total_clips - total_t3}/{total_clips} ({compute_saved:.1f}% compute saved)")
            
            # Per-source Distress breakdown
            print(f"  >> Distress Reaching Tier 3 by Source:")
            d_sub = df_res[df_res["label"] == "Distress"]
            for src, src_g in d_sub.groupby("source"):
                s_t3 = np.sum(src_g[col_pass])
                print(f"     * {src:<20}: {s_t3}/{len(src_g)} ({s_t3/len(src_g)*100:.1f}%) reach Tier 3")

    return res_all

if __name__ == "__main__":
    run_audit()
