"""Training-only public-noise augmented 3-second YAMNet cache for E3."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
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
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR / "cached_embeddings" / "augmented_3s")
    parser.add_argument("--folds", nargs="+", default=["0", "1", "2", "3", "4"])
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--snr-min-db", type=int, default=0)
    parser.add_argument("--snr-max-db", type=int, default=20)
    return parser.parse_args()


def load_noise_files():
    roots = [config.DATASET_ROOTS["esc50_audio"], config.DATASET_ROOTS["urbansound8k_audio"]]
    files = []
    for root in roots:
        if root.exists():
            files.extend(list(root.rglob("*.wav")))
    return files


NOISE_FAILURES: list[str] = []


def load_noise_16k(path) -> np.ndarray:
    """Noise as mono float32 at 16 kHz (shared loader: polyphase resampling when needed)."""
    from custom.preprocessing import load_audio

    return load_audio(path, 16000)


def augment(waveform: np.ndarray, noise_files: list[Path], rng: np.random.Generator) -> np.ndarray:
    target = np.zeros(48000, dtype=np.float32)
    length = min(len(waveform), 48000)
    if len(waveform) > 48000:
        start = (len(waveform) - 48000) // 2
        source = waveform[start:start + 48000]
    else:
        source = np.pad(waveform, (0, 48000 - len(waveform)))
    target[:length] = source[:length]
    gain = float(rng.uniform(0.75, 1.25))
    target *= gain
    if noise_files:
        noise_path = noise_files[int(rng.integers(0, len(noise_files)))]
        try:
            noise = load_noise_16k(noise_path)  # bug fix: the file's own rate was ignored (44.1 kHz ESC-50 mixed as 16 kHz)
            if len(noise) < 48000:
                noise = np.resize(noise, 48000)
            else:
                start = int(rng.integers(0, len(noise) - 48000 + 1))
                noise = noise[start:start + 48000]
            snr_db = float(rng.uniform(args_snr_min, args_snr_max))
            signal_rms = np.sqrt(np.mean(np.square(target))) + 1e-8
            noise_rms = np.sqrt(np.mean(np.square(noise))) + 1e-8
            desired_noise_rms = signal_rms / (10 ** (snr_db / 20.0))
            target = target + (noise * (desired_noise_rms / noise_rms)).astype(np.float32)
        except Exception as exc:  # bug fix: never skip silently; the clip stays clean and the failure is counted
            NOISE_FAILURES.append(f"{noise_path}: {type(exc).__name__}: {exc}")
    peak = np.max(np.abs(target))
    if peak > 1.0:
        target /= peak
    return target.astype(np.float32)


args_snr_min = 0
args_snr_max = 20


def main():
    global args_snr_min, args_snr_max
    args = parse_args()
    args_snr_min, args_snr_max = args.snr_min_db, args.snr_max_db
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.splits_file)
    noise_files = load_noise_files()
    yamnet = load_yamnet_backbone()
    rng = np.random.default_rng(args.seed)

    for fold_name in args.folds:
        out = args.output_dir / f"fold_{fold_name}.npz"
        if out.exists():
            continue
        rows = df[df["fold"].astype(str) == str(fold_name)]
        means, maxima, labels, groups, paths = [], [], [], [], []
        for index, row in rows.iterrows():
            path = resolve_relative_path(row["filepath"])
            if not path.exists():
                continue
            waveform = load_and_preprocess_audio(path)
            augmented = augment(waveform, noise_files, rng)
            _, embeddings, _ = yamnet(tf.constant(augmented, dtype=tf.float32))
            values = embeddings.numpy()
            means.append(np.mean(values, axis=0).astype(np.float32))
            maxima.append(np.max(values, axis=0).astype(np.float32))
            labels.append(LABEL_TO_INDEX[row["label"]])
            groups.append(str(row["group_id"]))
            paths.append(str(row["filepath"]))
        np.savez_compressed(out, mean_embeddings=np.asarray(means), max_embeddings=np.asarray(maxima), labels=np.asarray(labels), group_ids=np.asarray(groups), filepaths=np.asarray(paths))
        print(f"Saved {out} ({len(labels)} augmented clips)")
        if NOISE_FAILURES:
            (out.parent / f"{out.stem}_noise_failures.txt").write_text(chr(10).join(NOISE_FAILURES), encoding="utf-8")
            print(f"WARNING: {len(NOISE_FAILURES)} noise mixes failed (clips left clean); see {out.stem}_noise_failures.txt")
            NOISE_FAILURES.clear()


if __name__ == "__main__":
    main()
