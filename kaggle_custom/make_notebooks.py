"""Generate the numbered, self-contained Kaggle notebooks for the custom-data phases."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL_VERSIONS = {"python": "3.12.4", "tensorflow": "2.20.0", "numpy": "2.2.6", "sklearn": "1.7.1", "librosa": "0.11.0"}

SETUP = r'''
# ---- Setup: locate the package, verify it byte-for-byte, print versions -------------------------
import json, hashlib, os, sys, platform, subprocess
from pathlib import Path
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
LOCAL_VERSIONS = __LOCAL__
cands = [p.parent for p in Path("/kaggle/input").rglob("PACKAGE_MANIFEST.json")]
assert cands, "Attach the 'shealert-custom-v1' dataset (Add Input -> Datasets)."
PKG = cands[0]; print("package:", PKG)
man = json.loads((PKG / "PACKAGE_MANIFEST.json").read_text())
bad = []
for rel, digest in man["files"].items():
    p = PKG / rel
    if not p.exists():
        bad.append(("missing", rel)); continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != digest:
        bad.append(("sha256", rel))
print(f"verified {len(man['files']) - len(bad)}/{len(man['files'])} files")
if bad:
    raise SystemExit(f"STOP: Kaggle data differs from local data: {bad[:10]}")
CODE = PKG / "shealert_audio_pipeline"; sys.path.insert(0, str(CODE))
CUSTOM = PKG / "audio data set fyp" / "custom dataset" / "dataset_fyp"
DATA_ROOT = PKG / "audio data set fyp"
NOISE = PKG / "noise_pool"
PUB = CODE / "output"
YAMNET = str(PKG / "yamnet_savedmodel") if (PKG / "yamnet_savedmodel").exists() else None
W = Path("/kaggle/working"); CACHE = W / "cache_custom_v1"; RESULTS = W / "results_phase4"; STREAMS = W / "results_phase5"
import numpy, sklearn, tensorflow as tf
try:
    import librosa; lv = librosa.__version__
except Exception:
    lv = "not-installed"
now = {"python": platform.python_version(), "tensorflow": tf.__version__, "numpy": numpy.__version__, "sklearn": sklearn.__version__, "librosa": lv}
print("versions:", now); print("GPU:", tf.config.list_physical_devices("GPU"))
for k, v in now.items():
    if v != LOCAL_VERSIONS[k]:
        print(f"WARNING: {k} {v} on Kaggle vs {LOCAL_VERSIONS[k]} locally - compare variants only inside this environment")
print("YAMNet:", YAMNET or "kagglehub download (needs Internet ON)")
def run(cmd):
    print(">>", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run([sys.executable, *map(str, cmd)], env={**os.environ, "PYTHONPATH": str(CODE)})
    if r.returncode: raise SystemExit(f"step failed with code {r.returncode}")
'''.replace("__LOCAL__", json.dumps(LOCAL_VERSIONS))

COMMON = ["--custom-root", "CUSTOM"]

NOTEBOOKS = {
    "01_extract_custom_embeddings.ipynb": [
        ("md", "# SheAlert 01 - custom embeddings (Phase 2/3)\nGPU: **on** (T4 or P100). Internet: **on** only if the package has no `yamnet_savedmodel/`.\n"
               "Resumable: re-run all cells after a timeout; finished chunks are skipped. Output: `/kaggle/working/cache_custom_v1`."),
        ("code", SETUP),
        ("code", 'run([CODE / "custom/extract.py", "--custom-root", CUSTOM, "--data-root", DATA_ROOT, "--public-splits", PUB / "splits.csv",\n'
                 '     "--noise-dir", NOISE, "--out-dir", CACHE, *(["--yamnet-path", YAMNET] if YAMNET else [])])'),
        ("code", 'run([CODE / "custom/verify_augmentation_v2.py", "--custom-root", CUSTOM, "--cache-dir", CACHE, "--noise-dir", NOISE,\n'
                 '     "--public-splits", PUB / "splits.csv", "--out", CACHE / "verify_augmentation_v2.json"])'),
        ("code", 'import shutil; shutil.make_archive(str(W / "cache_custom_v1"), "zip", CACHE); print(sorted(p.name for p in CACHE.glob("*.json")))'),
    ],
    "02_custom_experiments.ipynb": [
        ("md", "# SheAlert 02 - experiments on validation, frozen test scored once (Phase 4)\nGPU: **on** (MLP). Internet: off.\n"
               "Needs the output of notebook 01: run it in the same session, or Add Input -> Notebook Output -> 01."),
        ("code", SETUP),
        ("code", 'if not (CACHE / "cache_config.json").exists():\n    prev = [p.parent for p in Path("/kaggle/input").rglob("cache_config.json")]\n'
                 '    assert prev, "run notebook 01 first"; CACHE = prev[0]\nprint("cache:", CACHE)'),
        ("code", 'run([CODE / "custom/experiments.py", "--custom-root", CUSTOM, "--cache-dir", CACHE, "--public-cache-dir", PUB / "cached_embeddings/center_3s",\n'
                 '     "--public-splits", PUB / "splits.csv", "--public-audit", PUB / "label_assignment_audit.csv", "--out-dir", RESULTS])'),
        ("code", 'import pandas as pd\nprint(json.loads((RESULTS / "reference_public_r0.json").read_text()))\n'
                 'print(pd.read_csv(RESULTS / "level_curve.csv").to_string())\nprint(pd.read_csv(RESULTS / "test_results.csv").to_string())\n'
                 'import shutil; shutil.make_archive(str(W / "results_phase4"), "zip", RESULTS)'),
    ],
    "03_stream_simulation.ipynb": [
        ("md", "# SheAlert 03 - simulated streams, false alarms per hour, background class (Phase 5)\nGPU: **on**. Internet: on only for `pip install webrtcvad` "
               "(else Tier 1 falls back to an energy floor, which the report states).\nNeeds outputs of 01 and 02."),
        ("code", "import subprocess, sys\nsubprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'webrtcvad'])"),
        ("code", SETUP),
        ("code", 'for name, var in (("cache_config.json", "CACHE"), ("selection.json", "RESULTS")):\n'
                 '    if not (globals()[var] / name).exists():\n        prev = [p.parent for p in Path("/kaggle/input").rglob(name)]\n'
                 '        assert prev, f"missing {name}: run notebooks 01 and 02"; globals()[var] = prev[0]\nprint(CACHE, RESULTS)'),
        ("code", 'run([CODE / "custom/stream_sim.py", "--custom-root", CUSTOM, "--noise-dir", NOISE, "--experiments-dir", RESULTS, "--cache-dir", CACHE,\n'
                 '     "--public-cache-dir", PUB / "cached_embeddings/center_3s", "--public-splits", PUB / "splits.csv",\n'
                 '     "--public-audit", PUB / "label_assignment_audit.csv", "--out-dir", STREAMS, *(["--yamnet-path", YAMNET] if YAMNET else [])])'),
        ("code", 'run([CODE / "custom/background_class.py", "--custom-root", CUSTOM, "--cache-dir", CACHE, "--noise-dir", NOISE,\n'
                 '     "--experiments-dir", RESULTS, "--out-dir", STREAMS / "background_class", *(["--yamnet-path", YAMNET] if YAMNET else [])])'),
        ("code", 'import shutil; shutil.make_archive(str(W / "results_phase5"), "zip", STREAMS)'),
    ],
    "04_hard_negatives.ipynb": [
        ("md", "# SheAlert 04 - hard negatives: noise-only windows labelled Normal (Phase 5.5)\n"
               "GPU: optional (CPU is fine, about 15-30 min). Internet: **on** for `pip install webrtcvad`.\n"
               "Needs: the dataset and the output of notebook 01. Label set unchanged (3 classes). "
               "Amount chosen on validation streams; frozen test streams (identical to notebook 03) scored once."),
        ("code", "import subprocess, sys\nsubprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'webrtcvad'])"),
        ("code", SETUP),
        ("code", 'if not (CACHE / "cache_config.json").exists():\n    prev = [p.parent for p in Path("/kaggle/input").rglob("cache_config.json")]\n'
                 '    assert prev, "add the output of notebook 01 as an input"; CACHE = prev[0]\nprint("cache:", CACHE)\nHARDNEG = W / "results_hardneg"'),
        ("code", 'run([CODE / "custom/hard_negatives.py", "--custom-root", CUSTOM, "--noise-dir", NOISE, "--cache-dir", CACHE,\n'
                 '     "--out-dir", HARDNEG, *(["--yamnet-path", YAMNET] if YAMNET else [])])'),
        ("code", 'import pandas as pd\nprint(pd.read_csv(HARDNEG / "val_hard_negative_amounts.csv").T.to_string())\n'
                 'print(pd.read_csv(HARDNEG / "test_recall_vs_false_alarms.csv").to_string())\n'
                 'import shutil; shutil.make_archive(str(W / "results_hardneg"), "zip", HARDNEG)'),
    ],
    "05_stream_training.ipynb": [
        ("md", "# SheAlert 05 - stream-style training (experiment 2)\n"
               "GPU: recommended (about 45k YAMNet windows). Internet: **on** for `pip install webrtcvad`.\n"
               "Needs: the dataset and the output of notebook 01. Label set unchanged (3 classes). Chosen on validation streams; "
               "every candidate's test streams reported; frozen test clips scored for the chosen model and the reference only. "
               "Resumable: training windows are cached per fold."),
        ("code", "import subprocess, sys\nsubprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'webrtcvad'])"),
        ("code", SETUP),
        ("code", 'if not (CACHE / "cache_config.json").exists():\n    prev = [p.parent for p in Path("/kaggle/input").rglob("cache_config.json")]\n'
                 '    assert prev, "add the output of notebook 01 as an input"; CACHE = prev[0]\nprint("cache:", CACHE)\nSTRAIN = W / "results_stream_training"'),
        ("code", 'run([CODE / "custom/stream_training.py", "--custom-root", CUSTOM, "--noise-dir", NOISE, "--cache-dir", CACHE,\n'
                 '     "--out-dir", STRAIN, *(["--yamnet-path", YAMNET] if YAMNET else [])])'),
        ("code", 'import pandas as pd\nprint(pd.read_csv(STRAIN / "val_candidates.csv").T.to_string())\n'
                 'print(pd.read_csv(STRAIN / "test_recall_vs_false_alarms.csv").to_string())\n'
                 'import shutil; shutil.make_archive(str(W / "results_stream_training"), "zip", STRAIN)'),
    ],
}


def cell(kind: str, src: str) -> dict:
    lines = src.strip("\n").splitlines(keepends=True)
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}


def main() -> None:
    for name, cells in NOTEBOOKS.items():
        nb = {"cells": [cell(k, s) for k, s in cells], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
              "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
        (HERE / "notebooks").mkdir(exist_ok=True)
        (HERE / "notebooks" / name).write_text(json.dumps(nb, indent=1), encoding="utf-8")
        print("wrote", name)


if __name__ == "__main__":
    main()
