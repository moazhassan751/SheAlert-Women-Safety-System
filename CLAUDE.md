# SheAlert — Claude Code Guide

Women Safety System (FYP): 3-tier Audio Cascade + Frozen YAMNet + Late Fusion + Android Handover.

## Source of Truth (Read targeted sections only when needed)
- Validated metrics, thresholds & TFLite models: `docs/CURRENT_MODEL_STATUS.md`
- Chronological work log: `docs/WORK_LOG.md`
- Remaining FYP scope & honest claim rules: `FYP_60_PERCENT_IMPLEMENTATION_PLAN.md`

## Current Best Models & Priorities
- **Mobile deployable head:** Frozen YAMNet (`2048-d` mean+max, 3.0s @ 16 kHz) + `StandardScaler` + **Ridge** (`73.30%` Macro-F1; `6.18 MB` FP16 at `shealert_audio_pipeline/output/models/shealert_verified_ridge_fp16.tflite`).
- **Best offline head:** Ensemble **`E2`** (`Ridge R0 + MLP M0`, `75.05%` Macro-F1, `48.16%` @ 5% FAR) in `shealert_audio_pipeline/head_experiments.py`.
- **Rejected:** Step 1B YAMNet fine-tuning (`66.96%` 5-fold Kaggle rerun -> `KEEP RIDGE`). Never cite superseded `75.97%`, `75.79%`, `87.52%`, `44.67%`, or `8.46 MB`.
- **Custom Urdu data (2026-12-05, `docs/CUSTOM_URDU_PROGRESS_REPORT.md`):** custom-only Ridge = `63.1%` Macro-F1 [55.9, 69.8] on the frozen custom test fold 0 (public model `43.4%`); weights `kaggle_custom/results_phase4/models/custom_only_ridge_dense.npz`. NOT shipped (needs user approval). Simulated streams: the clip Ridge alone gives ≤ 3% Distress event recall at ≤ 1 FA/h. Experiment 4 (2026-12-07, `custom/stream_whisper.py`) is a stream-trained YAMNet + short-window Whisper-tiny Ridge on every window. On the frozen test streams it gives `50.0%` [38.0, 62.0] at 0.38 FA/h and `75.0%` [63.4, 84.5] at 0.75 FA/h. Experiment 5 (`custom/stream_boost.py`) is the best: it adds harder simulated audio, a Ridge+MLP ensemble and 3-window smoothing. It gives `62.5%` [50.3, 73.6] with 0 false alarms (strict point) and `80.6%` [69.5, 88.9] at 1.88 FA/h with 92.3% alarm precision (10/h point). Both are simulated, not phone-tested, and their real false-alarm rate is uncertain. Experiment 6 (2026-12-10, `custom/stream_mix.py`: varied augmentation + 5-MLP vote) passed validation (73.6) but gave no alarm gain on the frozen test (strict 58.3 %, medium 79.2 % at 6 FA), so experiment 5 stays the demo default (`--detector mix` for 6). Do not retry hard-example weighting or more simulated variety; the next lever is Whisper base (local `base.pt` is corrupt, needs a re-download) or real shouted recordings. Code: `shealert_audio_pipeline/custom/`; Kaggle runs: `kaggle_custom/`. Fold 0 of `dataset_splits.csv` is frozen: never tune on it.
- **Next engineering priorities:** (1) Re-recorded test through a phone + new live recordings (the stream results are simulated and the same test streams were reused across experiments 3–5), (2) "confirm before sending" alert design, (3) Measure Whisper-tiny speed/size on a phone and decide always-on vs second-check, (4) Real-phone test of the Android app `shealert_android/` (native Kotlin: experiment-5 judge + motion_rf_v2 + tiered fusion, contacts, safe zones, SMS SOS. Final version for the 28 Dec presentation, 2026-12-22: Standard sensitivity by default, every automatic alarm asks first with a ringing "Are you safe?" check (30 s, strong sign 15 s), "I'm safe" SMS; 91 Kotlin tests. Real-phone use 18-22 Dec found false alarms from talk and stairs, see `docs/FUSION_AND_PHONE_RESULTS.md` section 5; the lock-screen ringing and checks per hour still need a real-phone test; releasing it needs team approval), (5) Subject-disjoint Motion IMU + real synchronised fusion data (simulated tiered fusion study done: `docs/FUSION_AND_PHONE_RESULTS.md`). Motion augmentation (2026-12-15, motion `findings.md` 24): augmented LSTM alone 81.7 % threats / 94.5 % falls at 5.2 everyday FA/h (forest 69.4 / 96.1 / 7.6), but in fusion 1.69 false SOS/h vs 0.04 for the forest, so the app keeps motion_rf_v2; more own kameez everyday recordings are the next lever. Stream-style training and the Whisper keyword check are done (keyword check rejected). Plain-language overview and audit: `docs/PROJECT_EXPLAINED.md`.

## What to commit (so nobody has to email files)
Both teammates already have the datasets. Everything the code GENERATES that another person needs to run it goes through git:
- **Commit (always):** trained heads and models the demos or evaluations load (`*_dense.npz`, `*_scaler.npz`, `*.keras`, `*.tflite`), their settings/validation JSON, and result CSV/JSON files. They are small (heads ~25 KB, the biggest MLP ~6 MB). Example: `output/stream_boost/models/`, `output/stream_whisper/models/`, `output/whisper_compare_tiny/models/`.
- **Do not commit:** audio or recordings, the Kaggle package and zips, `_handoff/`, feature caches and cached training windows (each 20+ MB, regenerable: `cached_embeddings/`, `train_stream_windows_fold*.npz`, `hard_negatives_train.npz`), and any single file over about 10 MB. If a script needs one of those, it must say how to regenerate it.
- **Before you push:** run the script you changed, then `git status`; if a demo or script reads a file that is not tracked, commit that file. Before you start work: `git pull`.
- A model file you changed must keep a settings/validation JSON next to it that says which run produced it.

## Commands (from `F:\SheAlert-Women-Safety-System`)
- Run all tests (`pytest.ini` targets `shealert_audio_pipeline/tests`): `pytest`
- Single test file: `pytest shealert_audio_pipeline/tests/<file>.py`
- Head benchmark: `python shealert_audio_pipeline/head_experiments.py`

## Token & Accuracy Rules
- **Search before reading:** Locate symbols with Grep/Glob first; read only needed line ranges (never load giant logs or legacy reports wholesale).
- **Verify everything:** Run `pytest` after edits; report only directly observed file paths, symbols, and outputs.
- **Full read/edit access (exercise judgment):** There are no file or folder restrictions — you may read and edit any file in the project (including `audio data set fyp/`, `splits.csv`, `verified_splits.csv`, and model/output artifacts) whenever needed for the task. Avoid accidental or silent baseline breaks.
