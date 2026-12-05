"""Build the OPTIONAL public-audio zips (the raw public clips behind splits.csv), in parts of about 3.5 GiB.

Only needed to rebuild public YAMNet caches or retrain on public audio from scratch. The frozen public cache
(shealert_audio_pipeline/output/cached_embeddings/center_3s) is already in the main handoff zip, so most work does not need these.
RealWorld-Urdu is excluded here because the main handoff zip already holds it.

Each part keeps repository-relative paths (extract at the repository root), and carries PART_MANIFEST_NN.csv (SHA-256 of
every file in it) plus verify_public.py, which checks every PART_MANIFEST_*.csv found at the repository root.
PRIVACY/LICENCE: public datasets keep their own licences; do not redistribute the zips beyond the project team.
"""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "audio data set fyp"
OUT_DIR = REPO / "kaggle_custom" / "public_audio_zips"
PART_BYTES = int(3.5 * 2**30)

VERIFY = '''"""Run from the repository root after extracting the public-audio zips: python verify_public.py"""
import csv, glob, hashlib, sys
from pathlib import Path

root, bad, n = Path(".").resolve(), 0, 0
manifests = sorted(glob.glob("PART_MANIFEST_*.csv"))
if not manifests:
    sys.exit("no PART_MANIFEST_*.csv found: run this from the repository root")
for m in manifests:
    for r in csv.DictReader(open(m, encoding="utf-8")):
        n += 1
        p = root / r["path"]
        if not p.exists():
            print("MISSING", r["path"]); bad += 1
        else:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for blk in iter(lambda: f.read(1 << 20), b""):
                    h.update(blk)
            if h.hexdigest() != r["sha256"]:
                print("DIFFERENT", r["path"]); bad += 1
print(f"parts found: {len(manifests)}, files checked: {n}, problems: {bad}")
sys.exit(1 if bad else 0)
'''


def sha_copy(src: Path, dst) -> str:
    h = hashlib.sha256()
    with open(src, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
            dst.write(blk)
    return h.hexdigest()


def main() -> int:
    splits = pd.read_csv(REPO / "shealert_audio_pipeline" / "output" / "splits.csv")
    rels = sorted(set(r for r in splits["filepath"] if not r.startswith("RealWorld-Urdu/")))
    files = [(DATA / r, f"audio data set fyp/{r}") for r in rels]
    missing = [a for p, a in files if not p.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} files missing, e.g. {missing[:3]}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    parts, cur, size = [], [], 0
    for p, a in files:
        s = p.stat().st_size
        if cur and size + s > PART_BYTES:
            parts.append(cur); cur, size = [], 0
        cur.append((p, a)); size += s
    if cur:
        parts.append(cur)
    print(f"{len(files)} files -> {len(parts)} parts", flush=True)

    for i, part in enumerate(parts, 1):
        name = OUT_DIR / f"shealert-public-audio-part{i:02d}of{len(parts):02d}.zip"
        rows = ["path,bytes,sha256\n"]
        with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for j, (p, a) in enumerate(part, 1):
                zi = zipfile.ZipInfo.from_file(p, a)
                zi.compress_type = zipfile.ZIP_DEFLATED
                with z.open(zi, "w", force_zip64=True) as dst:
                    digest = sha_copy(p, dst)
                rows.append(f'"{a}",{p.stat().st_size},{digest}\n')
                if j % 1000 == 0:
                    print(f"  part {i}: {j}/{len(part)}", flush=True)
            z.writestr(f"PART_MANIFEST_{i:02d}.csv", "".join(rows))
            z.writestr("verify_public.py", VERIFY)
        print(f"wrote {name.name}: {len(part)} files, {name.stat().st_size / 2**30:.2f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
