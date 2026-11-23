"""Cache deterministic multi-crop YAMNet embeddings for E1."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

PIPELINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))

import config
from cache_embeddings import load_and_preprocess_audio
from models.yamnet_classifier import LABEL_TO_INDEX, load_yamnet_backbone
from utils import resolve_relative_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-file", type=Path, default=config.OUTPUT_SPLITS)
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR / "cached_embeddings" / "multicrop_3s")
    parser.add_argument("--folds", nargs="+", default=["0", "1", "2", "3", "4"])
    parser.add_argument("--crops", type=int, default=5)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def crop_starts(length: int, target_samples: int, count: int, seed: int) -> list[int]:
    if length <= target_samples:
        return [0] * count
    rng = np.random.default_rng(seed)
    maximum = length - target_samples
    return [int(value) for value in rng.integers(0, maximum + 1, size=count)]


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.splits_file)
    yamnet = load_yamnet_backbone()
    target_samples = 48000

    for fold_name in args.folds:
        output_path = args.output_dir / f"fold_{fold_name}.npz"
        if output_path.exists():
            continue
        rows = df[df["fold"].astype(str) == str(fold_name)]
        if args.limit is not None:
            rows = rows.head(args.limit)
        mean_embeddings, max_embeddings = [], []
        labels, groups, paths = [], [], []
        for row_index, row in rows.iterrows():
            path = resolve_relative_path(row["filepath"])
            if not path.exists():
                continue
            waveform = load_and_preprocess_audio(path)
            row_mean, row_max = [], []
            for crop_index, start in enumerate(crop_starts(len(waveform), target_samples, args.crops, args.seed + int(row_index))):
                crop = waveform[start:start + target_samples]
                if len(crop) < target_samples:
                    crop = np.pad(crop, (0, target_samples - len(crop)))
                _, embeddings, _ = yamnet(tf.constant(crop, dtype=tf.float32))
                values = embeddings.numpy()
                row_mean.append(np.mean(values, axis=0).astype(np.float32))
                row_max.append(np.max(values, axis=0).astype(np.float32))
            mean_embeddings.append(row_mean)
            max_embeddings.append(row_max)
            labels.append(LABEL_TO_INDEX[row["label"]])
            groups.append(str(row["group_id"]))
            paths.append(str(row["filepath"]))
        np.savez_compressed(
            output_path,
            mean_embeddings=np.asarray(mean_embeddings, dtype=np.float32),
            max_embeddings=np.asarray(max_embeddings, dtype=np.float32),
            labels=np.asarray(labels, dtype=np.int32),
            group_ids=np.asarray(groups, dtype=object),
            filepaths=np.asarray(paths, dtype=object),
            crops=np.asarray(args.crops, dtype=np.int32),
            seed=np.asarray(args.seed, dtype=np.int32),
        )
        print(f"Saved {output_path} ({len(labels)} clips, {args.crops} crops each)")


if __name__ == "__main__":
    main()
