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
- **Custom Urdu data (2026-12-05, `docs/CUSTOM_URDU_PROGRESS_REPORT.md`):** custom-only Ridge = `63.1%` Macro-F1 [55.9, 69.8] on the frozen custom test fold 0 (public model `43.4%`); weights `kaggle_custom/results_phase4/models/custom_only_ridge_dense.npz`. NOT shipped (needs user approval). Simulated streams: ≤ 3% Distress event recall at ≤ 1 FA/h — continuous listening not yet usable. Code: `shealert_audio_pipeline/custom/`; Kaggle runs: `kaggle_custom/`. Fold 0 of `dataset_splits.csv` is frozen: never tune on it.
- **Next engineering priorities:** (1) Re-recorded test + "confirm before sending" alert design, (2) Android/Flutter integration of the approved Ridge + PIN/SOS flow, (3) Stream-style training / keyword spotting for continuous listening, (4) Subject-disjoint Motion IMU + Late Fusion, (5) Physical device benchmarks.

## Commands (from `F:\SheAlert-Women-Safety-System`)
- Run all tests (`pytest.ini` targets `shealert_audio_pipeline/tests`): `pytest`
- Single test file: `pytest shealert_audio_pipeline/tests/<file>.py`
- Head benchmark: `python shealert_audio_pipeline/head_experiments.py`

## Token & Accuracy Rules
- **Search before reading:** Locate symbols with Grep/Glob first; read only needed line ranges (never load giant logs or legacy reports wholesale).
- **Verify everything:** Run `pytest` after edits; report only directly observed file paths, symbols, and outputs.
- **Full read/edit access (exercise judgment):** There are no file or folder restrictions — you may read and edit any file in the project (including `audio data set fyp/`, `splits.csv`, `verified_splits.csv`, and model/output artifacts) whenever needed for the task. Avoid accidental or silent baseline breaks.
