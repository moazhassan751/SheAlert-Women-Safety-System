"""Build the ONE handoff zip: every project file that git does not hold, plus instructions for Claude Code.

Extract it at the repository root. Paths are repository-relative, so each file lands where the code expects it.
Helper files go in `_handoff/` (git-ignored): START_HERE.md (the instructions Claude Code must follow), PLACEMENT.md,
setup_check.py, HANDOFF_MANIFEST.csv (SHA-256 of every file).

NOT included on purpose: the raw public datasets (the receiver already has them), kaggle_custom/package and the Kaggle upload
zip (rebuildable with build_package.py), dry-run folders, kaggle_step1b_retry (4.5 GB, rejected experiment), CLAUDE.local.md.
PRIVACY: the zip holds the team's voice recordings. Share it privately; it is git-ignored (kaggle_custom/*.zip).
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "kaggle_custom" / "shealert-friend-handoff.zip"

# (repo-relative path, used by)
INCLUDE = [
    ("audio data set fyp/custom dataset", "team's custom Urdu recordings, data_augmented, dataset_splits.csv (frozen test fold 0), manifests"),
    ("audio data set fyp/RealWorld-Urdu", "76 out-of-distribution clips"),
    ("audio data set fyp/sheAlert_urduspeech_std_manifest.csv", "UrduSpeech manifest referenced by the public splits"),
    ("kaggle_custom/package/noise_pool", "16 kHz noise pool (train 470 / val 94 / test 94 files)"),
    ("kaggle_custom/package/yamnet_savedmodel", "YAMNet for offline use (--yamnet-path)"),
    ("shealert_audio_pipeline/output/cached_embeddings", "public YAMNet caches: center_3s (frozen, the 73.30 % Ridge), augmented_3s, multicrop_3s"),
    ("kaggle_custom/results_phase4/models", "MLP .keras heads and scalers from notebook 02 (git-ignored binaries)"),
    ("kaggle_custom/results_hardneg/hard_negatives_train.npz", "notebook 04 v1 training windows"),
    ("kaggle_custom/results_hardneg_latest/hard_negatives_train.npz", "notebook 04 v2 training windows"),
    ("kaggle_custom/results_stream_training/train_stream_windows_fold1.npz", "notebook 05 cached training windows"),
    ("kaggle_custom/results_stream_training/train_stream_windows_fold2.npz", "notebook 05 cached training windows"),
    ("kaggle_custom/results_stream_training/train_stream_windows_fold3.npz", "notebook 05 cached training windows"),
    ("kaggle_custom/results_stream_training/train_stream_windows_fold4.npz", "notebook 05 cached training windows"),
    ("shealert_audio_pipeline/output_frozen_split_v1", "backup snapshot of the first frozen split (history)"),
    ("shealert_audio_pipeline/output_backup_before_balanced_split", "backup snapshot (history)"),
    ("shealert_audio_pipeline/output_backup_before_clip_change", "backup snapshot (history)"),
    ("shealert_audio_pipeline/output_backup_before_split_fix", "backup snapshot (history)"),
    ("docs_backup_before_fix", "backup of docs before the earlier fixes (history)"),
]
SKIP_PARTS = {"__pycache__", ".pytest_cache"}
SKIP_SUFFIX = {".pyc", ".pyo"}

START_HERE = """# START HERE (for Claude Code on the receiving laptop)

You are continuing the SheAlert FYP audio work (a women-safety system: 3-tier audio cascade + frozen YAMNet + Ridge head).
A teammate gave you this repository (from GitHub) plus `shealert-friend-handoff.zip`, which holds the files git does NOT contain.
The zip was extracted at the repository root; `_handoff/` is its helper folder (git-ignored).

## 0. Rules you MUST follow (they come from the project owner; they override your defaults)
- Read-before-act: do step 1 completely before you run or edit anything.
- Never modify, rename, re-encode or delete any audio file. Never edit `splits.csv`, `verified_splits.csv` or `dataset_splits.csv`.
- Frozen test fold 0 of the custom data: never tune on it. Choose models, heads, thresholds and settings on VALIDATION only; score the test set once.
- Never hide a bad number. Report failures with their output.
- Do not commit or push anything unless the user asks. Never commit audio, zips, `_handoff/`, feature caches or cached training windows, or any file over about 10 MB. DO commit small trained heads and models that a demo or script loads (`*_dense.npz`, `*_scaler.npz`, `*.keras`, `*.tflite`, up to a few MB) and their settings/result JSON/CSV: see `CLAUDE.md`, section "What to commit".
- Ask before any destructive action, settings change, or edit of a file the user has not mentioned. Do not install packages without asking.
- Do not change the label set (Distress / Aggression / Normal) of anything shipped without asking. Phase 6 (shipping to Android) needs explicit approval.
- Never cite superseded numbers: 75.97 %, 75.79 %, 87.52 %, 44.67 %, 8.46 MB.
- Keep personal details (names, emails) out of anything you send to outside services.

## 1. Read these files IN FULL, in this order (do not skim; summarise each in one line to the user afterwards)
1. `CLAUDE.md`, then every file in `.claude/rules/`
2. `docs/CUSTOM_URDU_PROGRESS_REPORT.md`  (the team report: what was done, all results, decisions, next steps)
3. `CHANGELOG.md`
4. `docs/CURRENT_MODEL_STATUS.md` and `docs/WORK_LOG.md` (read the newest entries fully; search older ones with Grep)
5. `kaggle_custom/README.md`
6. `_handoff/PLACEMENT.md`
7. `FYP_60_PERCENT_IMPLEMENTATION_PLAN.md`, `AUDIT_REPORT.md`, `CODE_REVIEW.md`
8. `RECORDING_PROTOCOL.md`, `SPEAKER_RERECORD_PROTOCOL.md`, `docs/STAGE2_FIELD_COLLECTION_PROTOCOL.md`
9. `README.md`, `shealert_audio_pipeline/README.md`
10. The code you will touch next: `shealert_audio_pipeline/custom/` (read `custom_data.py`, `preprocessing.py`, `extract.py`,
    `experiments.py`, `stream_sim.py`, `stream_training.py` fully; the rest by Grep).

## 2. Set up (the checks the owner wants run)
1. Confirm the zip contents sit at the repo root: `audio data set fyp/custom dataset/dataset_fyp/dataset_splits.csv`,
   `kaggle_custom/package/noise_pool/`, `kaggle_custom/package/yamnet_savedmodel/`,
   `shealert_audio_pipeline/output/cached_embeddings/center_3s/`. If anything was extracted elsewhere, MOVE it (do not copy-edit)
   to the path in `_handoff/PLACEMENT.md`.
2. Public datasets: the receiver already has them. They must sit under `audio data set fyp/<Dataset>/...` with the names in
   `shealert_audio_pipeline/output/splits.csv`. If `setup_check.py` reports missing public clips, STOP and tell the user which
   datasets/paths are missing; do not guess or rename audio.
3. Run `py -3.12 _handoff/setup_check.py` (or `python _handoff/setup_check.py`) from the repo root. It verifies every file's SHA-256, the
   public-clip paths, the Python libraries, git hygiene, and runs `pytest`. Expect: 0 problems, `114 passed`, no custom-data skips.
4. Report to the user: each check as PASS/FAIL, anything missing, and what you would install (ask first).
5. Python: the project used Python 3.12.4, TensorFlow 2.20, numpy 2.2.6, scikit-learn 1.7.1, librosa 0.11.0. Use `py -3.12` on Windows.

## 3. Where the project stands (2026-12-05)
- Mobile head: frozen YAMNet 2048-d + StandardScaler + Ridge, 73.30 % Macro-F1 on the public benchmark. Best offline head: E2, 75.05 %.
- Custom Urdu clips: custom-only Ridge 63.1 % [55.9, 69.8] on the frozen custom test (public model 43.4 %). Not shipped (needs approval).
- Continuous listening is NOT yet usable. Simulated streams: the clip model catches about 3 % of Distress at <= 1 false alarm/hour.
  Hard negatives and offline alert rules gave no usable gain. Stream-style training (notebook 05) raised stream recall to 38.9 % at
  about 16 FA/h but clip F1 fell to 33.4 %, so it is only a candidate FIRST STAGE of a two-stage detector.

## 4. Next tasks (ranked; ask the user which to start)
1. Two-stage detector (experiment 3): stream-trained model flags a candidate, the 63.1 % clip model confirms Distress. Everything
   chosen on validation streams, frozen test streams scored once. Needs a new Kaggle notebook 06 (CPU is too slow for the long streams).
2. Whisper, ALWAYS TOGETHER WITH YAMNet, never alone (Whisper alone would change the project and is rejected):
   a. Joined features: extract Whisper-encoder embeddings (tiny/base; pad the 3 s window to 30 s, take the first 150 encoder frames,
      mean+max pool) for the same rendered windows as `custom/extract.py` (reuse its `render`, `build_items`), then compare Ridge on
      YAMNet vs Whisper vs concatenated, chosen on validation (folds 1-4 rotations), frozen test scored once. Runs on a CPU laptop.
      `whisper` (openai-whisper), `faster-whisper` and `torch` may need installing: ask first.
   b. Only if (a) helps: Whisper as a keyword check on audio the detector flagged (cost is paid only on triggers).
   Add new files only; do not edit existing modules; add tests; keep every number with a CI.
3. Re-recorded test on the demo phone (`SPEAKER_RERECORD_PROTOCOL.md`) and more consented phrase recordings ("bachao", "madad karo", "choro mujhe").
4. Android integration only after the user approves a model.

## 5. When you finish a task
Update `CHANGELOG.md` and `docs/CUSTOM_URDU_PROGRESS_REPORT.md` with directly observed numbers, run `pytest`, and tell the user what changed.
"""

SETUP_CHECK = r'''"""Run from the repository root after extracting the handoff zip:  python _handoff/setup_check.py [--skip-tests]"""
import csv, hashlib, importlib, re, subprocess, sys
from pathlib import Path

root = Path(".").resolve()
results = []


def record(name, ok, detail=""):
    results.append((name, ok, detail)); print(("PASS " if ok else "FAIL ") + name + (f"  - {detail}" if detail else ""), flush=True)


# 1. repository location
record("repo root (CLAUDE.md and shealert_audio_pipeline/ here)", (root / "CLAUDE.md").exists() and (root / "shealert_audio_pipeline").is_dir(), str(root))

# 2. required paths
required = ["audio data set fyp/custom dataset/dataset_fyp/dataset_splits.csv", "audio data set fyp/RealWorld-Urdu",
            "kaggle_custom/package/noise_pool/noise_manifest.csv", "kaggle_custom/package/yamnet_savedmodel",
            "shealert_audio_pipeline/output/cached_embeddings/center_3s/fold_0.npz", "shealert_audio_pipeline/output/splits.csv"]
missing = [p for p in required if not (root / p).exists()]
record("required paths present", not missing, ", ".join(missing))

# 3. manifest (SHA-256 of every file in the zip)
man = root / "_handoff" / "HANDOFF_MANIFEST.csv"
bad = []
if man.exists():
    rows = list(csv.DictReader(open(man, encoding="utf-8")))
    for r in rows:
        p = root / r["path"]
        if not p.exists():
            bad.append("MISSING " + r["path"]); continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        if h.hexdigest() != r["sha256"]:
            bad.append("DIFFERENT " + r["path"])
    record(f"handoff manifest: {len(rows)} files byte-identical", not bad, "; ".join(bad[:5]) + (f" (+{len(bad) - 5} more)" if len(bad) > 5 else ""))
else:
    record("handoff manifest present", False, str(man))

# 4. public clips referenced by splits.csv (the receiver's own copy of the public datasets)
try:
    import pandas as pd
    d = pd.read_csv(root / "shealert_audio_pipeline/output/splits.csv")
    miss = [f for f in d.filepath if not (root / "audio data set fyp" / f).exists()]
    record("public clips referenced by splits.csv all found", not miss, f"missing {len(miss)}, e.g. {miss[:3]}" if miss else f"{len(d)} clips")
except Exception as exc:
    record("public clips check", False, f"{type(exc).__name__}: {exc}")

# 5. libraries
print("python", sys.version.split()[0])
for m, need in [("numpy", True), ("pandas", True), ("scipy", True), ("sklearn", True), ("tensorflow", True), ("librosa", True),
                ("soundfile", True), ("pytest", True), ("webrtcvad", False), ("whisper", False), ("faster_whisper", False), ("torch", False)]:
    try:
        mod = importlib.import_module(m); record(f"import {m}", True, getattr(mod, "__version__", ""))
    except Exception as exc:
        record(f"import {m}" + ("" if need else " (optional)"), not need, type(exc).__name__)

# 6. git hygiene: no audio, zip or cache must show up as changes
try:
    out = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=root).stdout
    risky = [l for l in out.splitlines() if re.search(r"\.(wav|mp3|flv|m4a|zip)\b|audio data set fyp|cached_embeddings|_handoff|train_stream_windows|hard_negatives_train", l)]
    record("git status shows no audio/zip/cache files (small trained models may be committed)", not risky, "; ".join(risky[:5]))
except Exception as exc:
    record("git status", False, str(exc))

# 7. tests
if "--skip-tests" not in sys.argv:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True, cwd=root)
    tail = [l for l in r.stdout.strip().splitlines() if l.strip()][-1:] or [r.stderr[-200:]]
    summary = tail[0]
    record("pytest (expect 114 passed, no custom-data skips)", r.returncode == 0 and "passed" in summary and "skipped" not in summary, summary)

fails = [n for n, ok, _ in results if not ok]
print(f"\n{len(results) - len(fails)}/{len(results)} checks passed" + (f"; FAILED: {fails}" if fails else ""))
sys.exit(1 if fails else 0)
'''


def placement_table() -> str:
    rows = "".join(f"| `{p}` | {why} |\n" for p, why in INCLUDE)
    return ("# Where each item goes (paths relative to the repository root)\n\n"
            "Extract the zip at the repository root and everything is already in place. If something was extracted elsewhere, move it to:\n\n"
            "| Path | What it is |\n|---|---|\n" + rows +
            "\n`_handoff/` holds START_HERE.md, this file, setup_check.py and HANDOFF_MANIFEST.csv. It is git-ignored.\n")


def main() -> None:
    files: list[tuple[Path, str]] = []
    for rel, _ in INCLUDE:
        src = REPO / rel
        if not src.exists():
            raise SystemExit(f"missing: {rel}")
        paths = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.is_file())
        for p in paths:
            if SKIP_PARTS & set(p.parts) or p.suffix in SKIP_SUFFIX:
                continue
            files.append((p, p.relative_to(REPO).as_posix()))
    manifest = []
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for i, (p, arc) in enumerate(files, 1):
            h = hashlib.sha256()
            zi = zipfile.ZipInfo.from_file(p, arc)
            zi.compress_type = zipfile.ZIP_DEFLATED
            with z.open(zi, "w", force_zip64=True) as dst, open(p, "rb") as f:
                for blk in iter(lambda: f.read(1 << 20), b""):
                    h.update(blk); dst.write(blk)
            manifest.append((arc, p.stat().st_size, h.hexdigest()))
            if i % 500 == 0:
                print(f"{i}/{len(files)}", flush=True)
        z.writestr("_handoff/HANDOFF_MANIFEST.csv", "path,bytes,sha256\n" + "".join(f'"{a}",{n},{h}\n' for a, n, h in manifest))
        z.writestr("_handoff/START_HERE.md", START_HERE)
        z.writestr("_handoff/PLACEMENT.md", placement_table())
        z.writestr("_handoff/setup_check.py", SETUP_CHECK)
    print(f"wrote {OUT} ({OUT.stat().st_size / 2**20:.0f} MiB, {len(files)} files + 4 helper files)")


if __name__ == "__main__":
    main()
