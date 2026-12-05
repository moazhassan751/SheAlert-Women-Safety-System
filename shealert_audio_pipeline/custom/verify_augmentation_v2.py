"""Verify augmentation v2 (replaces the checks of audio data set fyp/.../verify_augmentation.py,
which is left untouched because CLAUDE.md forbids altering that folder).

Checks (exit code 1 on any failure):
  1. no augmented or noisy-validation item comes from a test speaker / fold 0;
  2. noisy-TEST items come only from the 14 frozen test speakers;
  3. per rotation and level, no copy of a validation speaker is used for training;
  4. copies per level ~= level x training-set size, class balance logged per level;
  5. noise pools are disjoint by file and content; val/test noise never in public training data;
  6. every merged cache file carries the run's cache_config_hash.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from custom import augment_v2 as A  # noqa: E402
from custom.custom_data import DEV_FOLDS, TEST_SPEAKERS, load_custom_splits  # noqa: E402
from custom.noise_pool import check_pool_separation  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--noise-dir", type=Path, required=True)
    ap.add_argument("--public-splits", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    errors, report = [], {}
    df = load_custom_splits(args.custom_root, verify=True)
    chash = json.loads((args.cache_dir / "cache_config.json").read_text())["hash"]

    for f in sorted(args.cache_dir.glob("*__*.npz")):
        d = np.load(f, allow_pickle=True)
        kind = f.stem.split("__")[0]
        if str(d["cache_config_hash"]) != chash:
            errors.append(f"{f.name}: foreign cache_config_hash")
        spk = set(d["speaker_id"].astype(str)); folds = set(d["fold"].astype(int))
        if kind in ("aug", "noisyval_moderate", "noisyval_hard") and (spk & TEST_SPEAKERS or 0 in folds):
            errors.append(f"{f.name}: contains test speakers/fold 0")
        if kind.startswith("noisytest") and (spk - TEST_SPEAKERS):
            errors.append(f"{f.name}: noisy test holds non-test speakers {sorted(spk - TEST_SPEAKERS)[:3]}")
        report.setdefault("cache_counts", {})[f.stem] = int(len(d["fold"]))

    dev = df[df["fold"].isin(DEV_FOLDS)]
    plan = A.plan_copies(dev)
    balance = pd.DataFrame(A.level_report(plan, dev))
    for val_fold in DEV_FOLDS:
        train_folds = [f for f in DEV_FOLDS if f != val_fold]
        val_spk = set(dev[dev["fold"] == val_fold]["speaker_id"])
        for level in A.LEVELS:
            used = A.copies_for_training(plan, train_folds, level)
            if set(used["speaker_id"]) & val_spk:
                errors.append(f"rotation val={val_fold} level={level}: copies of validation speakers used")
            expected = level * len(dev[dev["fold"].isin(train_folds)])
            if level > 0 and abs(len(used) - expected) > max(0.15 * expected, 15):
                errors.append(f"rotation val={val_fold} level={level}: {len(used)} copies, expected ~{expected:.0f}")
    report["level_balance"] = balance.to_dict(orient="records")

    manifest = pd.read_csv(args.noise_dir / "noise_manifest.csv")
    try:
        check_pool_separation(manifest)
    except RuntimeError as exc:
        errors.append(str(exc))
    public = set(pd.read_csv(args.public_splits)["filepath"].astype(str).str.replace("\\", "/"))
    leaked = manifest[(manifest["pool"] != "train") & manifest["source_rel"].isin(public)]
    if len(leaked):
        errors.append(f"{len(leaked)} val/test noise files are public training examples")
    failures = pd.read_csv(args.noise_dir / "noise_failures.csv")
    report["noise_files_per_pool"] = manifest["pool"].value_counts().to_dict()
    report["noise_load_failures"] = int(len(failures))
    skipped = args.cache_dir / "skipped_items.csv"
    report["skipped_items"] = int(len(pd.read_csv(skipped))) if skipped.exists() else 0
    report["errors"] = errors
    report["passed"] = not errors
    text = json.dumps(report, indent=2, default=str)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(balance.to_string(index=False))
    print("PASSED" if not errors else "FAILED:\n  " + "\n  ".join(errors))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
