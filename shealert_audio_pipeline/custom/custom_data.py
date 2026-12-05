"""Custom Urdu dataset loader (group = speaker_id) with a FROZEN test fold.

* Test = fold 0 of dataset_splits.csv (14 speakers, 255 clips). Never augmented, never used for
  tuning, scored once per final candidate. Its identity is pinned below; loading fails if the
  split file, the manifest or the test speaker set changes.
* Folds 1-4 are for training and validation: 4 rotations, validation = one fold, train = the other
  three (speaker-disjoint). ``assert_no_test_leak`` is called by every experiment.
* The public manifests and splits are untouched.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Iterator, List

import pandas as pd

LABEL_TO_INDEX = {"Distress": 0, "Aggression": 1, "Normal": 2}
TEST_FOLD = 0
DEV_FOLDS = (1, 2, 3, 4)

# Pinned 2026-12-05 (Phase 0 check, output/phase0_custom_zeroshot): any change means re-review.
SPLITS_SHA256 = "cd7d12c8365a82d151f37b1f1e131ce8bee3a9b12a80a77dadae7d4b1d984ac3"
MANIFEST_SHA256 = "42a34864c441139f72618a2d00362b928b51cf67159eacd9ffbcb94817055cb3"
AUDIO_SET_DIGEST = "e617808e07e467b80cf0e1aa129385b85209be4a81dc1eb22d5391617dc27045"  # sha256 over sorted (name, sha256(bytes))
TEST_SPEAKERS = frozenset({
    "F007", "F018", "F025", "F034", "F035", "F036", "F040", "F044", "F045", "F053", "F064", "M026", "M030", "M033",
})
N_CLIPS, N_TEST_CLIPS = 1238, 255


class FrozenSplitError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audio_set_digest(df: pd.DataFrame) -> str:
    """sha256 over (filename, sha256(file bytes)) in filename order — matches AUDIO_SET_DIGEST."""
    digest = hashlib.sha256()
    for name, path in sorted(zip(df["filename"], df["path"])):
        digest.update(str(name).encode())
        digest.update(hashlib.sha256(Path(path).read_bytes()).digest())
    return digest.hexdigest()


def load_custom_splits(root: Path | str, verify: bool = True, verify_audio: bool = False) -> pd.DataFrame:
    """Return one row per clip: filename, path, speaker_id, gender, class, label, fold, duration_sec."""
    root = Path(root)
    splits_path, manifest_path = root / "dataset_splits.csv", root / "dataset_manifest.csv"
    if verify:
        for path, expected in ((splits_path, SPLITS_SHA256), (manifest_path, MANIFEST_SHA256)):
            actual = _sha256(path)
            if actual != expected:
                raise FrozenSplitError(f"{path.name} SHA-256 {actual[:12]} != pinned {expected[:12]}")
    splits = pd.read_csv(splits_path)
    manifest = pd.read_csv(manifest_path)[["filename", "duration_sec", "env_code", "phrase_code"]]
    df = splits.merge(manifest, on="filename", how="left", validate="one_to_one")
    # Windows paths in the CSV ("c:\dataset_fyp\female\Distress\x.wav") -> relative to root
    df["path"] = [str(root.joinpath(*fp.replace("/", "\\").split("\\")[2:])) for fp in df["filepath"]]
    df["label"] = df["class"].map(LABEL_TO_INDEX).astype(int)
    df["group_id"] = df["speaker_id"].astype(str)
    if verify:
        check_frozen_test(df)
        if verify_audio and audio_set_digest(df) != AUDIO_SET_DIGEST:
            raise FrozenSplitError("custom audio files differ from the pinned audio-set digest")
    return df


def check_frozen_test(df: pd.DataFrame) -> None:
    test = df[df["fold"] == TEST_FOLD]
    if len(df) != N_CLIPS or len(test) != N_TEST_CLIPS:
        raise FrozenSplitError(f"expected {N_CLIPS} clips / {N_TEST_CLIPS} test clips, got {len(df)} / {len(test)}")
    if set(test["speaker_id"]) != set(TEST_SPEAKERS):
        raise FrozenSplitError("test speaker set differs from the pinned 14 speakers")
    dev = df[df["fold"] != TEST_FOLD]
    overlap = set(dev["speaker_id"]) & set(TEST_SPEAKERS)
    if overlap:
        raise FrozenSplitError(f"test speakers present in folds 1-4: {sorted(overlap)}")


def assert_no_test_leak(*frames: pd.DataFrame) -> None:
    """Fail if any training/validation frame holds a test speaker or a fold-0 clip."""
    for frame in frames:
        if frame is None or len(frame) == 0:
            continue
        speakers = set(frame["speaker_id"].astype(str)) if "speaker_id" in frame else set()
        if speakers & set(TEST_SPEAKERS):
            raise FrozenSplitError(f"test speaker(s) in a train/val frame: {sorted(speakers & set(TEST_SPEAKERS))}")
        if "fold" in frame and (frame["fold"].astype(str) == str(TEST_FOLD)).any():
            raise FrozenSplitError("fold-0 clip in a train/val frame")


def dev_rotations(df: pd.DataFrame) -> Iterator[Dict[str, object]]:
    """4 speaker-disjoint rotations over folds 1-4: validation = one fold, train = the other three."""
    dev = df[df["fold"].isin(DEV_FOLDS)]
    for val_fold in DEV_FOLDS:
        train = dev[dev["fold"] != val_fold]
        val = dev[dev["fold"] == val_fold]
        assert_no_test_leak(train, val)
        if set(train["speaker_id"]) & set(val["speaker_id"]):
            raise FrozenSplitError("speaker overlap between train and validation")
        yield {"val_fold": val_fold, "train": train, "val": val}


def test_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["fold"] == TEST_FOLD].copy()


def class_counts(frame: pd.DataFrame) -> Dict[str, int]:
    return {k: int(v) for k, v in frame["class"].value_counts().sort_index().items()}


def speakers_of(frame: pd.DataFrame) -> List[str]:
    return sorted(frame["speaker_id"].astype(str).unique())
