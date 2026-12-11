"""Build the small LIVE-DEMO zip: the files demo/live_listen.py needs that git does not hold.

Extract it at the repository root (paths are repository-relative). Contents:
  * the saved judge files of every detector (experiments 3, 4, 5, 6): .npz / .keras, about 55 MB;
  * the YAMNet SavedModel (kaggle_custom/package/yamnet_savedmodel, 18 MB), so no internet download is needed;
  * _live_demo/tiny.pt + install_whisper_tiny.py: the checksum-verified Whisper tiny weights (copied to ~/.cache/whisper);
  * _live_demo/MANIFEST.csv: SHA-256 of every file.
It holds NO audio and NO recordings. It is git-ignored (kaggle_custom/*.zip): never commit it.
"""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "kaggle_custom" / "shealert-live-demo.zip"
FOLDERS = [
    "shealert_audio_pipeline/output/stream_boost/models",
    "shealert_audio_pipeline/output/stream_mix/models",
    "shealert_audio_pipeline/output/stream_whisper/models",
    "shealert_audio_pipeline/output/whisper_compare_tiny/models",
    "kaggle_custom/package/yamnet_savedmodel",
]
FILES = ["kaggle_custom/results_stream_training/stream_trained_ridge_dense.npz"]  # two_stage stage 1 (in git; listed for safety)

INSTALL_TINY = '''"""Copy the Whisper tiny weights from this zip into the Whisper cache (offline install). Verifies the checksum."""
import hashlib, shutil, sys
from pathlib import Path

SHA256 = "{sha}"
src = Path(__file__).with_name("tiny.pt")
dst = Path.home() / ".cache" / "whisper" / "tiny.pt"
if hashlib.sha256(src.read_bytes()).hexdigest() != SHA256:
    sys.exit("tiny.pt in the zip is damaged: re-download the zip")
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(src, dst)
print("installed", dst)
'''


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    import whisper

    tiny = Path.home() / ".cache" / "whisper" / "tiny.pt"
    expected = whisper._MODELS["tiny"].split("/")[-2]
    if not tiny.exists() or sha(tiny) != expected:
        raise SystemExit(f"{tiny} is missing or corrupt: not packing it")
    files: list[tuple[Path, str]] = []
    for rel in FOLDERS:
        base = REPO / rel
        if not base.exists():
            print(f"skip (missing): {rel}"); continue
        files += [(p, p.relative_to(REPO).as_posix()) for p in sorted(base.rglob("*")) if p.is_file() and "__pycache__" not in p.parts]
    files += [(REPO / r, r) for r in FILES if (REPO / r).exists()]
    files.append((tiny, "_live_demo/tiny.pt"))
    rows = ["path,bytes,sha256"] + [f"{arc},{p.stat().st_size},{sha(p)}" for p, arc in files]
    OUT.unlink(missing_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p, arc in files:
            z.write(p, arc)
        z.writestr("_live_demo/install_whisper_tiny.py", INSTALL_TINY.format(sha=expected))
        z.writestr("_live_demo/MANIFEST.csv", "\n".join(rows) + "\n")
    print(f"{OUT}  {OUT.stat().st_size / 1e6:.1f} MB, {len(files) + 2} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
