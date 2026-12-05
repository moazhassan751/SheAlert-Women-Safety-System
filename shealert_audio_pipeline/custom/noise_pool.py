"""Background-noise pool for augmentation v2, split by FILE into train / val / test.

* Sources: ESC-50 (folds 1-3 train, 4 val, 5 test) and UrbanSound8K (folds 1-8 train, 9 val, 10 test).
  The official fold structure keeps recordings of one source clip together, so no near-duplicate
  noise crosses pools.
* Excluded categories: human vocal sounds (could carry distress-like cues: crying_baby, laughing,
  coughing, sneezing, breathing, snoring), voices (children_playing, street_music) and threat
  sounds (gun_shot, glass_breaking, fireworks) - the same pool is used for EVERY class.
* Val/test pools exclude any file that the public CV splits use as a training example, so a model
  trained on public + custom data has never seen a val/test noise file.
* Every file is RESAMPLED to 16 kHz mono and written as PCM-16; failures are logged, never skipped
  silently (CODE_REVIEW issue 4).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXCLUDED_ESC = {"crying_baby", "laughing", "coughing", "sneezing", "breathing", "snoring", "glass_breaking", "fireworks"}
EXCLUDED_US8K = {"children_playing", "street_music", "gun_shot"}
ESC_POOL = {1: "train", 2: "train", 3: "train", 4: "val", 5: "test"}
US8K_POOL = {**{f: "train" for f in range(1, 9)}, 9: "val", 10: "test"}
POOL_SIZES = {"train": 500, "val": 120, "test": 120}


def candidate_table(data_root: Path) -> pd.DataFrame:
    esc = pd.read_csv(data_root / "ESC-50" / "meta" / "esc50.csv")
    esc = esc[~esc["category"].isin(EXCLUDED_ESC)]
    rows = [{"source": "esc50", "category": c, "pool": ESC_POOL[int(f)], "rel": f"ESC-50/audio/{n}"}
            for n, c, f in zip(esc["filename"], esc["category"], esc["fold"])]
    us = pd.read_csv(data_root / "UrbanSound8K" / "UrbanSound8K.csv")
    us = us[~us["class"].isin(EXCLUDED_US8K)]
    rows += [{"source": "urbansound8k", "category": c, "pool": US8K_POOL[int(f)], "rel": f"UrbanSound8K/wav_by_fold/fold{int(f)}/{n}"}
             for n, c, f in zip(us["slice_file_name"], us["class"], us["fold"])]
    return pd.DataFrame(rows)


def build_noise_pool(data_root: Path, public_splits: Path, out_dir: Path, seed: int = 2026) -> pd.DataFrame:
    import soundfile as sf

    from custom.preprocessing import load_audio

    table = candidate_table(data_root)
    used_public = set(pd.read_csv(public_splits)["filepath"].astype(str).str.replace("\\", "/"))
    table["in_public_training_data"] = table["rel"].isin(used_public)
    table = table[~((table["pool"] != "train") & table["in_public_training_data"])]
    rng = np.random.default_rng(seed)
    chosen = []
    for pool, size in POOL_SIZES.items():
        sub = table[table["pool"] == pool]
        # stratify by category so no single noise type dominates a pool
        per_cat = max(1, size // sub["category"].nunique())
        picked = sub.groupby("category", group_keys=False).apply(
            lambda d: d.sample(min(len(d), per_cat), random_state=int(rng.integers(1 << 31))))
        chosen.append(picked.head(size))
    chosen = pd.concat(chosen).reset_index(drop=True)

    records, failures = [], []
    for row in chosen.itertuples():
        src = data_root / row.rel
        try:
            y = load_audio(src)  # resampled to 16 kHz mono
            if len(y) < 1600 or not np.all(np.isfinite(y)) or float(np.sqrt(np.mean(y ** 2))) < 1e-5:
                raise ValueError("too short, non-finite or silent")
            dst = out_dir / row.pool / f"{row.source}__{Path(row.rel).name}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(dst), np.clip(y, -1, 1), 16000, subtype="PCM_16")
            records.append({"pool": row.pool, "source": row.source, "category": row.category, "source_rel": row.rel,
                            "file": dst.relative_to(out_dir).as_posix(), "seconds": round(len(y) / 16000, 3),
                            "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()})
        except Exception as exc:  # logged, reported, never silent
            failures.append({"source_rel": row.rel, "pool": row.pool, "error": f"{type(exc).__name__}: {exc}"})
    manifest = pd.DataFrame(records)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out_dir / "noise_manifest.csv", index=False)
    pd.DataFrame(failures, columns=["source_rel", "pool", "error"]).to_csv(out_dir / "noise_failures.csv", index=False)
    check_pool_separation(manifest)
    summary = {"files_per_pool": manifest["pool"].value_counts().to_dict(), "failures": len(failures),
               "categories_per_pool": manifest.groupby("pool")["category"].nunique().to_dict(), "seed": seed}
    (out_dir / "noise_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return manifest


def check_pool_separation(manifest: pd.DataFrame) -> None:
    """No source file and no audio content (sha256) may appear in two pools."""
    for key in ("source_rel", "sha256"):
        pools = manifest.groupby(key)["pool"].nunique()
        if (pools > 1).any():
            raise RuntimeError(f"noise {key} shared across pools: {pools[pools > 1].index[:5].tolist()}")


def load_pool(noise_dir: Path, pool: str) -> list[np.ndarray]:
    from custom.preprocessing import load_audio

    manifest = pd.read_csv(Path(noise_dir) / "noise_manifest.csv")
    return [load_audio(Path(noise_dir) / f) for f in manifest.loc[manifest["pool"] == pool, "file"]]


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--public-splits", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    m = build_noise_pool(args.data_root, args.public_splits, args.out_dir)
    print(m["pool"].value_counts().to_dict())
