"""Check that this laptop can run demo/live_listen.py, and say exactly what is missing.

Run from the repository root:   python shealert_audio_pipeline/demo/check_live_demo.py
It installs nothing and downloads nothing. Exit code 0 = ready, 1 = something is missing.
"""

from __future__ import annotations

import hashlib
import importlib
import shutil
import sys
from pathlib import Path

PIPE = Path(__file__).resolve().parents[1]
REPO = PIPE.parent
OUT = PIPE / "output"

PACKAGES = [("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"), ("soundfile", "soundfile"),
            ("librosa", "librosa"), ("tensorflow", "tensorflow"), ("torch", "torch"), ("whisper", "openai-whisper"),
            ("webrtcvad", "webrtcvad-wheels (or webrtcvad)"), ("kagglehub", "kagglehub")]

# (path relative to the repo root, needed by)
FILES = [
    ("kaggle_custom/package/yamnet_savedmodel/saved_model.pb", "YAMNet (all detectors)"),
    ("shealert_audio_pipeline/output/stream_boost/stream_boost_validation.json", "default detector settings (in git)"),
    ("shealert_audio_pipeline/output/stream_boost/models/boost_ridge_dense.npz", "default detector (Ridge part)"),
    ("shealert_audio_pipeline/output/stream_boost/models/boost_mlp.keras", "default detector (network part)"),
    ("shealert_audio_pipeline/output/stream_boost/models/boost_mlp_scaler.npz", "default detector (network scaler)"),
]
OPTIONAL = [
    ("shealert_audio_pipeline/output/stream_whisper/models/stream_concat_ridge_dense.npz", "--detector stream"),
    ("shealert_audio_pipeline/output/stream_mix/models/boost_mlp_seed0.keras", "--detector mix"),
    ("shealert_audio_pipeline/output/whisper_compare_tiny/models/concat_ridge_dense.npz", "--detector two_stage"),
]


def whisper_tiny_status() -> str:
    p = Path.home() / ".cache" / "whisper" / "tiny.pt"
    if not p.exists():
        return "not in the Whisper cache yet: it will be downloaded on first run (needs internet), or run install_whisper_tiny.py from the zip"
    try:
        import whisper

        expected = whisper._MODELS["tiny"].split("/")[-2]
        ok = hashlib.sha256(p.read_bytes()).hexdigest() == expected
        return "ok" if ok else f"{p} is CORRUPT (checksum differs): delete it, the next run downloads a fresh copy"
    except Exception as e:  # noqa: BLE001
        return f"could not verify ({e})"


def main() -> int:
    bad = 0
    print(f"Python {sys.version.split()[0]} ({sys.executable})")
    if sys.version_info < (3, 10):
        print("  PROBLEM: Python 3.10+ is needed"); bad += 1
    print("\nPython packages:")
    missing = []
    for mod, pip_name in PACKAGES:
        try:
            m = importlib.import_module(mod)
            print(f"  ok       {mod} {getattr(m, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            print(f"  MISSING  {mod}  ->  pip install {pip_name}   ({type(e).__name__})")
            missing.append(pip_name); bad += 1
    if missing:
        print("  Or all at once:  pip install -r shealert_audio_pipeline/requirements.txt")
    print("\nffmpeg (only needed for --mic and for m4a/mp3 files):")
    ff = shutil.which("ffmpeg")
    print(f"  ok       {ff}" if ff else "  MISSING  install ffmpeg and add it to PATH (Windows: winget install Gyan.FFmpeg)")
    bad += 0 if ff else 1
    print("\nModel files (from shealert-live-demo.zip, extracted at the repository root):")
    for rel, why in FILES:
        ok = (REPO / rel).exists()
        print(f"  {'ok      ' if ok else 'MISSING '} {rel}   [{why}]")
        bad += 0 if ok else 1
    for rel, why in OPTIONAL:
        print(f"  {'ok      ' if (REPO / rel).exists() else 'optional'} {rel}   [{why}]")
    print(f"\nWhisper tiny: {whisper_tiny_status()}")
    print("\nMicrophone (Windows only, DirectShow):")
    if sys.platform != "win32":
        print("  --mic needs Windows. On this system use  --wav <recording>  instead.")
    print()
    if bad:
        print(f"NOT READY: {bad} problem(s) above.")
        return 1
    print("READY. Try the recording test first, then the microphone:")
    print("  python shealert_audio_pipeline/demo/live_listen.py --wav <any recording>.wav")
    print("  python shealert_audio_pipeline/demo/live_listen.py --mic")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
