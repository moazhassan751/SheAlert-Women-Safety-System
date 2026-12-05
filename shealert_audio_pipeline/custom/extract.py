"""Batched, resumable YAMNet embedding extraction for the custom pipeline (NEW cache folder).

One run embeds every item the experiments need, for every pad policy:
  clean        all 1,238 custom clips (test fold included, clean only)
  aug          one augmentation-v2 copy per dev clip (folds 1-4), train noise pool
  noisyval_*   moderate / hard noisy copies of dev clips, VAL noise pool (validation robustness)
  noisytest_*  moderate / hard noisy copies of the 255 frozen test clips, TEST noise pool (eval only)
  ood          the 76 RealWorld-Urdu clips (public splits fold == 'ood')
Work is split into chunks of ``--chunk`` items; a finished chunk is never recomputed, so a timed-out
Kaggle session resumes where it stopped. Every .npz carries ``cache_config_hash``; readers refuse a
mismatch (provenance.load_cached_npz). Clips that fail are written to skipped_items.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from custom import augment_v2 as A  # noqa: E402
from custom.custom_data import TEST_FOLD, load_custom_splits  # noqa: E402
from custom.noise_pool import load_pool  # noqa: E402
from custom.preprocessing import load_audio, make_window  # noqa: E402
from provenance import cache_config_hash, library_versions, sha256_file  # noqa: E402

PREPROCESSING_VERSION = "shared-v1: centre-3s crop, pad policy, per-window peak norm (custom/preprocessing.py)"
PADS = ("zero", "native", "noise")
KINDS = ("clean", "aug", "noisyval_moderate", "noisyval_hard", "noisytest_moderate", "noisytest_hard", "ood")


def build_cache_config(custom_root: Path, noise_dir: Path, public_splits: Path, pads, with_pitch: bool) -> Dict:
    return {
        "preprocessing": PREPROCESSING_VERSION,
        "yamnet": "google/yamnet/tensorFlow2/yamnet/1 (kagglehub or offline copy)",
        "features": "concat(mean, max) of YAMNet 1024-d patch embeddings = 2048-d",
        "pads": list(pads),
        "custom_splits_sha256": sha256_file(custom_root / "dataset_splits.csv"),
        "noise_manifest_sha256": sha256_file(noise_dir / "noise_manifest.csv"),
        "public_splits_sha256": sha256_file(public_splits),
        "train_recipe": A.TRAIN_RECIPE,
        "noisy_eval": A.NOISY_EVAL,
        "with_pitch": with_pitch,
    }


def build_items(df: pd.DataFrame, public_splits: Path, data_root: Path) -> pd.DataFrame:
    items = []
    for r in df.itertuples():
        base = {"filename": r.filename, "path": r.path, "speaker_id": r.speaker_id, "label": int(r.label), "fold": int(r.fold)}
        items.append({**base, "kind": "clean"})
        if r.fold == TEST_FOLD:
            items += [{**base, "kind": "noisytest_moderate"}, {**base, "kind": "noisytest_hard"}]
        else:
            items += [{**base, "kind": "aug"}, {**base, "kind": "noisyval_moderate"}, {**base, "kind": "noisyval_hard"}]
    pub = pd.read_csv(public_splits)
    ood = pub[pub["fold"].astype(str) == "ood"]
    label_map = {"Distress": 0, "Aggression": 1, "Normal": 2}
    for fp, lab in zip(ood["filepath"], ood["label"]):
        items.append({"filename": Path(fp).name, "path": str(data_root / fp), "speaker_id": "ood", "label": label_map[lab],
                      "fold": -1, "kind": "ood"})
    out = pd.DataFrame(items)
    out["item_id"] = out["kind"] + "|" + out["filename"]
    return out.sort_values(["kind", "item_id"]).reset_index(drop=True)


def render(item, pad: str, pools: Dict[str, List[np.ndarray]], with_pitch: bool) -> tuple[np.ndarray, Dict]:
    """Raw clip -> (optional augmentation / noisy-set corruption) -> shared window."""
    y = load_audio(item["path"])
    kind, params = item["kind"], {}
    if kind == "aug":
        rng = np.random.default_rng(A.stable_seed(item["filename"], "copy"))
        y, params = A.augment(y, pools["train"], rng, A.TRAIN_RECIPE, with_pitch=with_pitch)
    elif kind.startswith("noisyval_") or kind.startswith("noisytest_"):
        level = kind.split("_", 1)[1]
        pool = pools["val"] if kind.startswith("noisyval_") else pools["test"]
        rng = np.random.default_rng(A.noisy_eval_params(item["filename"], kind))
        y, params = A.augment(y, pool, rng, A.NOISY_EVAL[level])
    pad_pool = pools["test"] if (item["fold"] in (TEST_FOLD, -1)) else pools["train"]
    pad_rng = np.random.default_rng(A.stable_seed(item["item_id"], "pad"))
    window = make_window(y, pad=pad, noise=pad_pool[int(pad_rng.integers(0, len(pad_pool)))] if pad == "noise" else None, rng=pad_rng)
    return window, params


def embed(yamnet, window: np.ndarray) -> np.ndarray:
    import tensorflow as tf

    _, emb, _ = yamnet(tf.constant(window, dtype=tf.float32))
    emb = emb.numpy()
    return np.concatenate([emb.mean(axis=0), emb.max(axis=0)]).astype(np.float32)


def run(args) -> Dict:
    from models.yamnet_classifier import load_yamnet_backbone

    out_dir: Path = args.out_dir
    (out_dir / "chunks").mkdir(parents=True, exist_ok=True)
    df = load_custom_splits(args.custom_root, verify=True)
    cfg = build_cache_config(args.custom_root, args.noise_dir, args.public_splits, args.pads, args.with_pitch)
    chash = cache_config_hash(cfg)
    cfg_path = out_dir / "cache_config.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text())["hash"] != chash:
        raise SystemExit(f"{out_dir} holds a cache with a different config; use a new --out-dir")
    cfg_path.write_text(json.dumps({"hash": chash, "config": cfg, "versions": library_versions()}, indent=2))

    if args.dry_run_speakers:  # dry-run: keep k speakers per fold (all their item kinds)
        keep = df.groupby("fold")["speaker_id"].apply(lambda s: sorted(s.unique())[: args.dry_run_speakers]).explode()
        df = df[df["speaker_id"].isin(set(keep))]
    items = build_items(df, args.public_splits, args.data_root)
    if args.limit_per_kind:
        items = items.groupby("kind", group_keys=False).head(args.limit_per_kind).reset_index(drop=True)
    items = items[items["kind"].isin(args.kinds)]
    pools = {p: load_pool(args.noise_dir, p) for p in ("train", "val", "test")}
    print({p: len(v) for p, v in pools.items()}, "noise files loaded (16 kHz)")
    yamnet = load_yamnet_backbone(args.yamnet_path)
    skipped, t0, done, embed_ms = [], time.time(), 0, []
    for pad in args.pads:
        for kind, group in items.groupby("kind"):
            group = group.reset_index(drop=True)
            for c0 in range(0, len(group), args.chunk):
                chunk_path = out_dir / "chunks" / f"{kind}__{pad}__{c0 // args.chunk:04d}.npz"
                if chunk_path.exists() and str(np.load(chunk_path, allow_pickle=True)["cache_config_hash"]) == chash:
                    continue
                part = group.iloc[c0:c0 + args.chunk]
                feats, keep, params = [], [], []
                for _, item in part.iterrows():
                    try:
                        window, p = render(item, pad, pools, args.with_pitch)
                        te = time.perf_counter(); feats.append(embed(yamnet, window)); embed_ms.append(1000 * (time.perf_counter() - te))
                        keep.append(item)
                        params.append(json.dumps(p, sort_keys=True))
                    except Exception as exc:
                        skipped.append({"item_id": item["item_id"], "pad": pad, "error": f"{type(exc).__name__}: {exc}"})
                kept = pd.DataFrame(keep)
                np.savez_compressed(
                    chunk_path,
                    features=np.stack(feats) if feats else np.zeros((0, 2048), np.float32),
                    item_id=kept.get("item_id", pd.Series(dtype=str)).to_numpy(dtype=object),
                    params=np.array(params, dtype=object),
                    cache_config_hash=np.array(chash),
                )
                done += len(part)
                print(f"[{pad}/{kind}] chunk {c0 // args.chunk} ok ({done} items, {time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(skipped, columns=["item_id", "pad", "error"]).to_csv(out_dir / "skipped_items.csv", mode="a",
                                                                    header=not (out_dir / "skipped_items.csv").exists(), index=False)
    merged = merge(out_dir, items, args.pads, chash)
    if embed_ms:
        (out_dir / "yamnet_timing.json").write_text(json.dumps({"median_ms_per_3s_window": round(float(np.median(embed_ms)), 2),
            "p95_ms": round(float(np.percentile(embed_ms, 95)), 2), "n": len(embed_ms), "device": "see versions; host, not phone"}, indent=2))
    return {"cache_config_hash": chash, "items": len(items), "skipped_this_run": len(skipped), "merged": merged,
            "seconds": round(time.time() - t0, 1)}


def merge(out_dir: Path, items: pd.DataFrame, pads, chash: str) -> Dict[str, int]:
    """Merge chunks into one file per (kind, pad) with metadata joined back from the item table."""
    meta = items.set_index("item_id")
    counts = {}
    for pad in pads:
        for kind in items["kind"].unique():
            parts = sorted((out_dir / "chunks").glob(f"{kind}__{pad}__*.npz"))
            if not parts:
                continue
            loaded = [np.load(p, allow_pickle=True) for p in parts]
            if any(str(d["cache_config_hash"]) != chash for d in loaded):
                raise RuntimeError(f"chunk with foreign cache_config_hash in {kind}/{pad}")
            ids = np.concatenate([d["item_id"] for d in loaded]).astype(str)
            m = meta.loc[ids]
            np.savez_compressed(
                out_dir / f"{kind}__{pad}.npz",
                features=np.concatenate([d["features"] for d in loaded]).astype(np.float32),
                item_id=ids.astype(object), params=np.concatenate([d["params"] for d in loaded]),
                filename=m["filename"].to_numpy(dtype=object), speaker_id=m["speaker_id"].astype(str).to_numpy(dtype=object),
                label=m["label"].to_numpy(np.int32), fold=m["fold"].to_numpy(np.int32), cache_config_hash=np.array(chash),
            )
            counts[f"{kind}__{pad}"] = int(len(ids))
    (out_dir / "merged_counts.json").write_text(json.dumps(counts, indent=2))
    return counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True, help="folder holding RealWorld-Urdu/ (public splits paths are relative to it)")
    ap.add_argument("--public-splits", type=Path, required=True)
    ap.add_argument("--noise-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--yamnet-path", type=str, default=None, help="offline YAMNet SavedModel dir (else kagglehub download)")
    ap.add_argument("--pads", nargs="+", default=list(PADS))
    ap.add_argument("--kinds", nargs="+", default=list(KINDS))
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--limit-per-kind", type=int, default=None, help="dry-run: first N items of each kind")
    ap.add_argument("--with-pitch", action="store_true")
    ap.add_argument("--dry-run-speakers", type=int, default=None, help="dry-run: k speakers per fold")
    args = ap.parse_args()
    print(json.dumps(run(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
