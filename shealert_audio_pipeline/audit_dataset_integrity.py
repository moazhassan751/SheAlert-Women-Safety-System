"""Reproducible integrity audit for SheAlert public-corpus manifests and folds."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

import config
from utils import resolve_relative_path


_AUDIO_PROBE_CACHE = {}


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_audio(path: Path) -> dict:
    cache_key = str(path.resolve())
    if cache_key in _AUDIO_PROBE_CACHE:
        return dict(_AUDIO_PROBE_CACHE[cache_key])
    result = {
        "exists": path.exists(),
        "readable": False,
        "frames": 0,
        "sample_rate": None,
        "channels": None,
        "duration": None,
        "rms": None,
        "peak": None,
        "clipped_fraction": None,
        "silent": None,
        "sha256": None,
        "error": None,
    }
    if not path.exists():
        result["error"] = "missing"
        return result
    try:
        result["sha256"] = file_sha256(path)
        info = sf.info(str(path))
        result["frames"] = int(info.frames)
        result["sample_rate"] = int(info.samplerate)
        result["channels"] = int(info.channels)
        result["duration"] = float(info.duration)
        if info.frames == 0:
            result["error"] = "zero_frames"
            return result
        data, _ = sf.read(str(path), dtype="float32", always_2d=False)
        if data.ndim == 2:
            data = np.mean(data, axis=1)
        result["peak"] = float(np.max(np.abs(data))) if data.size else 0.0
        result["rms"] = float(np.sqrt(np.mean(np.square(data), dtype=np.float64))) if data.size else 0.0
        result["clipped_fraction"] = float(np.mean(np.abs(data) >= 0.999)) if data.size else 0.0
        result["silent"] = bool(result["rms"] < 1e-5)
        result["readable"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    _AUDIO_PROBE_CACHE[cache_key] = dict(result)
    return result


def audit_manifest(name: str, df: pd.DataFrame, audio_root: Path, probe_all_audio: bool) -> dict:
    required = {"filepath", "label", "source_dataset", "duration"}
    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        raise ValueError(f"{name} missing columns: {missing_columns}")

    invalid_labels = sorted(set(df["label"].astype(str)) - set(config.LABELS))
    missing_paths = []
    unreadable = []
    duplicate_paths = []
    duplicate_hashes = defaultdict(list)
    sample_stats = []

    for idx, row in df.iterrows():
        path = resolve_relative_path(str(row["filepath"]))
        if not path.exists():
            missing_paths.append(str(row["filepath"]))
            continue
        if not probe_all_audio:
            continue
        probe = probe_audio(path)
        if not probe["readable"]:
            unreadable.append({"filepath": str(row["filepath"]), "error": probe["error"]})
            continue
        if probe["sha256"]:
            duplicate_hashes[probe["sha256"]].append(str(row["filepath"]))
        sample_stats.append(probe)

    exact_duplicate_groups = [
        {"sha256": sha, "count": len(paths), "paths": paths[:50]}
        for sha, paths in duplicate_hashes.items()
        if len(paths) > 1
    ]

    return {
        "name": name,
        "rows": int(len(df)),
        "class_counts": df["label"].value_counts().to_dict(),
        "source_counts": df["source_dataset"].value_counts().to_dict(),
        "speaker_count": int(df["speaker_id"].nunique()) if "speaker_id" in df.columns else None,
        "group_count": int(df["group_id"].nunique()) if "group_id" in df.columns else None,
        "invalid_labels": invalid_labels,
        "missing_paths": missing_paths[:100],
        "missing_path_count": len(missing_paths),
        "unreadable_count": len(unreadable),
        "unreadable": unreadable[:100],
        "exact_duplicate_groups": exact_duplicate_groups[:100],
        "exact_duplicate_group_count": len(exact_duplicate_groups),
        "exact_duplicate_extra_rows": int(sum(g["count"] - 1 for g in exact_duplicate_groups)),
        "audio_stats": {
            "duration_min": min((x["duration"] for x in sample_stats if x["duration"] is not None), default=None),
            "duration_median": float(np.median([x["duration"] for x in sample_stats if x["duration"] is not None])) if sample_stats else None,
            "duration_max": max((x["duration"] for x in sample_stats if x["duration"] is not None), default=None),
            "sample_rates": dict(Counter(x["sample_rate"] for x in sample_stats if x["sample_rate"] is not None)),
            "silent_count": int(sum(bool(x["silent"]) for x in sample_stats)),
            "clipped_count": int(sum(bool(x["clipped_fraction"] is not None and x["clipped_fraction"] > 0.001) for x in sample_stats)),
        },
    }


def audit_splits(df: pd.DataFrame) -> dict:
    if not {"fold", "group_id", "label", "source_dataset"} <= set(df.columns):
        raise ValueError("splits.csv is missing fold/group/label/source columns")
    fold_cross = {}
    numeric_folds = sorted(
        [fold for fold in df["fold"].unique() if str(fold).isdigit()],
        key=lambda x: int(x),
    )
    for fold in numeric_folds:
        groups = set(df.loc[df["fold"].astype(str) == str(fold), "group_id"].astype(str))
        fold_cross[str(fold)] = {
            "rows": int((df["fold"].astype(str) == str(fold)).sum()),
            "groups": len(groups),
            "class_counts": df.loc[df["fold"].astype(str) == str(fold), "label"].value_counts().to_dict(),
        }

    overlap_pairs = []
    fold_ids = numeric_folds
    for i, left in enumerate(fold_ids):
        left_groups = set(df.loc[df["fold"].astype(str) == str(left), "group_id"].astype(str))
        for right in fold_ids[i + 1:]:
            right_groups = set(df.loc[df["fold"].astype(str) == str(right), "group_id"].astype(str))
            overlap = left_groups & right_groups
            if overlap:
                overlap_pairs.append({"left": str(left), "right": str(right), "overlap_count": len(overlap)})

    nested = []
    for test_fold in fold_ids:
        test_fold_str = str(test_fold)
        val_fold = str((int(test_fold) + 1) % len(fold_ids))
        train_folds = [str(fold) for fold in fold_ids if str(fold) not in (test_fold_str, val_fold)]
        train = df[df["fold"].astype(str).isin(train_folds)]
        val = df[df["fold"].astype(str) == val_fold]
        test = df[df["fold"].astype(str) == test_fold_str]
        train_groups = set(train["group_id"].astype(str))
        val_groups = set(val["group_id"].astype(str))
        test_groups = set(test["group_id"].astype(str))
        nested.append({
            "test_fold": test_fold_str,
            "val_fold": val_fold,
            "train_folds": train_folds,
            "train_val_overlap": len(train_groups & val_groups),
            "train_test_overlap": len(train_groups & test_groups),
            "val_test_overlap": len(val_groups & test_groups),
        })

    return {
        "fold_counts": fold_cross,
        "cross_fold_overlap_pairs": overlap_pairs,
        "nested_group_overlap": nested,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=config.OUTPUT_DIR / "dataset_integrity_audit.json")
    parser.add_argument("--probe-all-audio", action="store_true")
    args = parser.parse_args()

    training = pd.read_csv(config.OUTPUT_TRAINING_MANIFEST)
    unified = pd.read_csv(config.OUTPUT_MANIFEST)
    splits = pd.read_csv(config.OUTPUT_SPLITS)

    report = {
        "training_manifest": audit_manifest("training_manifest", training, config.BASE_PATH, args.probe_all_audio),
        "unified_manifest": audit_manifest("unified_manifest", unified, config.BASE_PATH, args.probe_all_audio),
        "splits": audit_splits(splits),
    }

    ood_rows = splits[splits["fold"].astype(str) == "ood"]
    cv_rows = splits[splits["fold"].astype(str).str.isdigit()]
    cv_paths = set(cv_rows["filepath"].astype(str))
    ood_overlap_paths = sorted(set(ood_rows["filepath"].astype(str)) & cv_paths)
    report["ood_independence"] = {
        "ood_rows": int(len(ood_rows)),
        "overlap_with_five_fold_cv_paths": len(ood_overlap_paths),
        "overlap_examples": ood_overlap_paths[:20],
    }

    filepath_fold = dict(zip(splits["filepath"].astype(str), splits["fold"].astype(str)))
    filepath_label = dict(zip(splits["filepath"].astype(str), splits["label"].astype(str)))
    duplicate_fold_hits = []
    for group in report["training_manifest"]["exact_duplicate_groups"]:
        paths = group["paths"]
        mapped = [
            {
                "filepath": path,
                "fold": filepath_fold.get(path),
                "label": filepath_label.get(path),
            }
            for path in paths
        ]
        folds = sorted({row["fold"] for row in mapped if row["fold"] is not None})
        if len(folds) > 1:
            duplicate_fold_hits.append({
                "sha256": group["sha256"],
                "folds": folds,
                "instances": mapped,
            })
    report["exact_duplicate_cross_fold_hits"] = duplicate_fold_hits

    if not args.probe_all_audio:
        report["training_manifest"]["audio_stats"] = {"note": "use --probe-all-audio for full raw-file audio checks"}
        report["unified_manifest"]["audio_stats"] = {"note": "use --probe-all-audio for full raw-file audio checks"}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\nSaved audit report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
