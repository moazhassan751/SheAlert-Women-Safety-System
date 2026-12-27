"""Build the Kaggle dataset package for the custom-data phases (run locally, then upload the folder).

Layout mirrors the repo so pinned-SHA checks work unchanged on Kaggle:
  package/
    shealert_audio_pipeline/            code needed by the notebooks (+ output/ with the frozen public
                                        center_3s cache, splits.csv, label_assignment_audit.csv,
                                        cache_registry.json)
    audio data set fyp/custom dataset/dataset_fyp/   1,238 custom WAVs + dataset_splits.csv + dataset_manifest.csv
    audio data set fyp/RealWorld-Urdu/  the 76 OOD clips referenced by splits.csv (fold == "ood")
    noise_pool/                         16 kHz file-split noise pool (built by custom/noise_pool.py)
    yamnet_savedmodel/                  optional offline YAMNet (--with-yamnet): no internet needed
    PACKAGE_MANIFEST.json               relative path -> sha256 for EVERY file (checked on Kaggle)
Nothing in the source folders is modified; files are copied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PIPE = REPO / "shealert_audio_pipeline"
CODE_FILES = [
    "config.py", "provenance.py", "experiment_protocol.py", "head_experiments.py", "utils.py",
    "models/__init__.py", "models/yamnet_classifier.py",
    "cascade/__init__.py", "cascade/tier1_vad.py", "cascade/tier2_rules.py",
    "cascade/noise_reduction.py", "cascade/mic_monitor.py", "cascade/cascade_engine.py",
    "custom/__init__.py", "custom/preprocessing.py", "custom/custom_data.py", "custom/noise_pool.py", "custom/augment_v2.py",
    "custom/extract.py", "custom/heads.py", "custom/experiments.py", "custom/stream_sim.py", "custom/verify_augmentation_v2.py",
    "custom/background_class.py", "custom/rerecord_score.py", "custom/hard_negatives.py", "custom/stream_training.py",
    "custom/whisper_extract.py", "custom/whisper_compare.py", "custom/two_stage.py", "custom/whisper_keywords.py", "custom/whisper_keyword_sizes.py",
    "custom/stream_whisper.py", "custom/stream_boost.py", "custom/stream_stats.py", "custom/stream_mix.py",
    "custom/gated_cascade.py",
]
OUTPUT_FILES = ["splits.csv", "label_assignment_audit.csv", "cache_registry.json"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "kaggle_custom" / "package")
    ap.add_argument("--with-yamnet", action="store_true", help="copy the local kagglehub YAMNet SavedModel for offline use")
    args = ap.parse_args()
    out = args.out
    data = REPO / "audio data set fyp"

    for rel in CODE_FILES:
        src = PIPE / rel
        if src.exists():
            copy(src, out / "shealert_audio_pipeline" / rel)
        elif rel.endswith("__init__.py"):
            (out / "shealert_audio_pipeline" / rel).parent.mkdir(parents=True, exist_ok=True)
            (out / "shealert_audio_pipeline" / rel).write_text("")
        else:
            raise FileNotFoundError(src)
    for rel in OUTPUT_FILES:
        copy(PIPE / "output" / rel, out / "shealert_audio_pipeline" / "output" / rel)
    for npz in sorted((PIPE / "output" / "cached_embeddings" / "center_3s").glob("fold_*.npz")):
        copy(npz, out / "shealert_audio_pipeline" / "output" / "cached_embeddings" / "center_3s" / npz.name)

    custom = data / "custom dataset" / "dataset_fyp"
    for rel in ("dataset_splits.csv", "dataset_manifest.csv"):
        copy(custom / rel, out / "audio data set fyp" / "custom dataset" / "dataset_fyp" / rel)
    for gender in ("female", "male"):
        for wav in sorted((custom / gender).rglob("*.wav")):
            copy(wav, out / "audio data set fyp" / "custom dataset" / "dataset_fyp" / wav.relative_to(custom))
    splits = pd.read_csv(PIPE / "output" / "splits.csv")
    for fp in splits.loc[splits["fold"].astype(str) == "ood", "filepath"]:
        copy(data / fp, out / "audio data set fyp" / fp)

    if not (out / "noise_pool" / "noise_manifest.csv").exists():
        raise SystemExit("build the noise pool first: py -3.12 shealert_audio_pipeline/custom/noise_pool.py ... --out-dir kaggle_custom/package/noise_pool")

    if args.with_yamnet:
        import kagglehub
        src = Path(kagglehub.model_download("google/yamnet/tensorFlow2/yamnet"))
        shutil.copytree(src, out / "yamnet_savedmodel", dirs_exist_ok=True)

    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "PACKAGE_MANIFEST.json")
    manifest = {p.relative_to(out).as_posix(): sha256(p) for p in files}
    (out / "PACKAGE_MANIFEST.json").write_text(json.dumps({"n_files": len(manifest), "files": manifest}, indent=1))
    total = sum(p.stat().st_size for p in files) / 1e6
    print(f"package: {len(manifest)} files, {total:.0f} MB -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
