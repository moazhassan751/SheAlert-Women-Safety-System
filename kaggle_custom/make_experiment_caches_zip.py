"""Build the OPTIONAL experiment-cache zip: feature caches made after the Dec-6 handoff zip.

Not needed to run the live demo. It only saves hours when re-running custom/whisper_compare.py, two_stage.py,
stream_whisper.py, stream_boost.py or stream_mix.py: without it each script rebuilds these caches (about 2 h in total).
Extract it at the repository root. Holds features (embeddings, simulated-stream windows), NO audio files.
It is git-ignored (kaggle_custom/*.zip): never commit it. The two_stage_streams/*.pkl files are Python pickles:
only open a zip you got from the team.
"""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "kaggle_custom" / "shealert-experiment-caches.zip"
CACHE = REPO / "shealert_audio_pipeline" / "output" / "cached_embeddings"
FOLDERS = ["custom_local_v1", "custom_local_v1_whisper_tiny", "custom_local_v1_concat_tiny", "two_stage_streams"]


def main() -> int:
    files = []
    for name in FOLDERS:
        base = CACHE / name
        if not base.exists():
            print(f"skip (missing): {name}"); continue
        files += [p for p in sorted(base.rglob("*")) if p.is_file() and "chunks" not in p.parts]  # chunks are merged already
    OUT.unlink(missing_ok=True)
    rows = ["path,bytes,sha256"]
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for p in files:
            arc = p.relative_to(REPO).as_posix()
            z.write(p, arc)
            rows.append(f"{arc},{p.stat().st_size},{hashlib.sha256(p.read_bytes()).hexdigest()}")
        z.writestr("_live_demo/CACHES_MANIFEST.csv", "\n".join(rows) + "\n")
    print(f"{OUT}  {OUT.stat().st_size / 1e6:.0f} MB, {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
