"""Task 2a: Whisper-encoder embeddings for the SAME windows as custom/extract.py (new cache folder).

Whisper is only ever used TOGETHER with YAMNet (concatenated features, see custom/whisper_compare.py); a
Whisper-only model is reported on validation as a diagnostic and is never a final candidate.

Per item: ``extract.render`` (same augmentation / noisy-set corruption / pad / per-window peak normalisation and
the same seeds as the YAMNet cache) -> 3 s window padded with zeros to 30 s (Whisper's fixed input) -> log-mel ->
encoder -> the first 150 encoder frames (20 ms each = the 3 s window) -> concat(mean, max) = 2 x d_model
(tiny 768-d, base 1024-d). Item table, chunking, resume and the merged file layout are those of extract.py, so
``experiments.Data`` reads the result unchanged. Every file carries this run's cache_config_hash.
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

from custom.custom_data import load_custom_splits  # noqa: E402
from custom.extract import KINDS, build_cache_config, build_items, merge, render  # noqa: E402
from custom.noise_pool import load_pool  # noqa: E402
from provenance import cache_config_hash, library_versions  # noqa: E402

WINDOW_FRAMES = 150  # 3 s / 20 ms per Whisper encoder frame


def pool_frames(encoded: np.ndarray, frames: int = WINDOW_FRAMES) -> np.ndarray:
    """(batch, time, d) encoder output -> (batch, 2d): mean and max over the first ``frames`` frames only."""
    window = np.asarray(encoded)[:, :frames]
    return np.concatenate([window.mean(axis=1), window.max(axis=1)], axis=1).astype(np.float32)


def whisper_config(base: Dict, model_name: str) -> Dict:
    return {**base, "features": f"concat(mean, max) of the first {WINDOW_FRAMES} openai-whisper '{model_name}' encoder frames",
            "encoder": f"openai-whisper {model_name} (multilingual), 3 s window zero-padded to 30 s", "yamnet": None}


def encode(model, windows: List[np.ndarray]) -> np.ndarray:
    import torch
    import whisper

    mels = torch.stack([whisper.log_mel_spectrogram(whisper.pad_or_trim(torch.from_numpy(np.ascontiguousarray(w, np.float32))),
                                                    n_mels=model.dims.n_mels) for w in windows])
    with torch.no_grad():
        return pool_frames(model.encoder(mels).numpy())


def run(args) -> Dict:
    import whisper

    out_dir: Path = args.out_dir
    (out_dir / "chunks").mkdir(parents=True, exist_ok=True)
    df = load_custom_splits(args.custom_root, verify=True)
    cfg = whisper_config(build_cache_config(args.custom_root, args.noise_dir, args.public_splits, args.pads, False), args.model)
    chash = cache_config_hash(cfg)
    cfg_path = out_dir / "cache_config.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text())["hash"] != chash:
        raise SystemExit(f"{out_dir} holds a cache with a different config; use a new --out-dir")
    versions = {**library_versions(), "whisper": getattr(whisper, "__version__", "unknown")}
    cfg_path.write_text(json.dumps({"hash": chash, "config": cfg, "versions": versions}, indent=2))

    items = build_items(df, args.public_splits, args.data_root)
    if args.limit_per_kind:
        items = items.groupby("kind", group_keys=False).head(args.limit_per_kind).reset_index(drop=True)
    items = items[items["kind"].isin(args.kinds)]
    pools = {p: load_pool(args.noise_dir, p) for p in ("train", "val", "test")}
    model = whisper.load_model(args.model, device="cpu", download_root=args.download_root)
    skipped, t0, done, ms_per_window = [], time.time(), 0, []
    for pad in args.pads:
        for kind, group in items.groupby("kind"):
            group = group.reset_index(drop=True)
            for c0 in range(0, len(group), args.chunk):
                chunk_path = out_dir / "chunks" / f"{kind}__{pad}__{c0 // args.chunk:04d}.npz"
                if chunk_path.exists() and str(np.load(chunk_path, allow_pickle=True)["cache_config_hash"]) == chash:
                    continue
                windows, keep, params = [], [], []
                for _, item in group.iloc[c0:c0 + args.chunk].iterrows():
                    try:
                        w, p = render(item, pad, pools, False)
                        windows.append(w); keep.append(item); params.append(json.dumps(p, sort_keys=True))
                    except Exception as exc:  # logged, never silent
                        skipped.append({"item_id": item["item_id"], "pad": pad, "error": f"{type(exc).__name__}: {exc}"})
                feats = []
                for b0 in range(0, len(windows), args.batch):
                    tb = time.perf_counter()
                    feats.append(encode(model, windows[b0:b0 + args.batch]))
                    ms_per_window.append(1000 * (time.perf_counter() - tb) / len(windows[b0:b0 + args.batch]))
                kept = pd.DataFrame(keep)
                np.savez_compressed(chunk_path, features=np.concatenate(feats) if feats else np.zeros((0, 1), np.float32),
                                    item_id=kept.get("item_id", pd.Series(dtype=str)).to_numpy(dtype=object),
                                    params=np.array(params, dtype=object), cache_config_hash=np.array(chash))
                done += len(windows)
                print(f"[{pad}/{kind}] chunk {c0 // args.chunk} ok ({done} windows, {time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(skipped, columns=["item_id", "pad", "error"]).to_csv(out_dir / "skipped_items.csv", mode="a",
                                                                    header=not (out_dir / "skipped_items.csv").exists(), index=False)
    merged = merge(out_dir, items, args.pads, chash)
    if ms_per_window:
        (out_dir / "whisper_timing.json").write_text(json.dumps({"model": args.model, "batch": args.batch,
            "median_ms_per_3s_window": round(float(np.median(ms_per_window)), 1), "n_batches": len(ms_per_window),
            "device": "host CPU (laptop), not phone"}, indent=2))
    return {"cache_config_hash": chash, "items": len(items), "skipped_this_run": len(skipped), "merged": merged,
            "seconds": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--public-splits", type=Path, required=True)
    ap.add_argument("--noise-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", default="base", choices=["tiny", "base", "small"])
    ap.add_argument("--download-root", default=None, help="where Whisper weights are cached (default ~/.cache/whisper)")
    ap.add_argument("--pads", nargs="+", default=["zero"])
    ap.add_argument("--kinds", nargs="+", default=list(KINDS))
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit-per-kind", type=int, default=None, help="timing / dry run: first N items of each kind")
    args = ap.parse_args()
    print(json.dumps(run(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
