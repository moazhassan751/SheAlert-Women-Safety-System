# SheAlert - Quick Project Overview

> **Updated 2026-12-09:** the test count and two "not present" items were corrected. This file describes the Stage 1 public-data model and is not current for the custom-data, Whisper or continuous-listening work. For the current state read `CLAUDE.md`, `docs/CUSTOM_URDU_PROGRESS_REPORT.md` and `docs/PROJECT_EXPLAINED.md`.

## What SheAlert is

SheAlert is a planned passive Android women-safety system. It is designed to combine motion, audio, optional camera data, and context-aware fusion, offer a cancellation window, and send an emergency SOS with location and media.

The repository currently contains strong Python audio, cascade, fusion, testing, model-export, and Kotlin handover components. It does not yet contain a complete Flutter app or backend.

## What exists

### VERIFIED

- Public dataset consolidation and 5-fold group split
- 30,201 corrected unified retained audio clips
- 22,305 public/OOD manifest rows
- 340 ambiguous UrduSpeech rows explicitly quarantined
- Frozen YAMNet 2048-dimensional mean+max embedding baseline
- Ridge decision head
- Ridge FP32/FP16 TFLite exports
- Real-audio ridge Keras/TFLite class agreement
- 189 passing project tests (updated 2026-12-09)
- Python cascade and fusion unit tests
- Kotlin audio, cascade, fusion, cancellation, and SOS payload handover classes

### IMPLEMENTED BUT NOT FULLY VERIFIED

- 3-second center-crop audio cache
- Ridge temperature calibration
- Android E2E TFLite wrapper
- SOS JSON and SMS formatting
- Late-fusion weights and fallbacks
- Stage 2 synthetic/dry-run pipeline

### PLANNED OR NOT PRESENT

- Flutter application
- Android foreground monitoring service
- Motion model inside the app and fusion with audio (a motion pipeline and a TFLite LSTM exist in `shealert_motion_pipeline/` but are not joined to audio and results are weak)
- Camera/MobileNet implementation
- Firebase and SMS delivery
- Complete FastAPI backend
- Real geofencing and GPS integration
- Physical Android device tests
- Continuous false-alarm-per-hour measurements on a live phone (simulated-stream measurements exist: see `docs/CUSTOM_URDU_PROGRESS_REPORT.md`)

## Current verified ridge model

- Public 3-fold train/1-fold val/1-fold test protocol
- 5 folds and seeds 11, 29, 43
- Pooled macro-F1: 73.2984%
- Pooled weighted-F1: 73.3619%
- Pooled accuracy: 73.5529%
- Distress P/R/F1: 70.4808% / 62.6996% / 66.3629%
- Aggression P/R/F1: 75.3998% / 77.6991% / 76.5322%
- Normal P/R/F1: 74.3858% / 79.8048% / 77.0001%

The verified MLP baseline macro-F1 was 71.6431%, so ridge improved macro-F1 by 1.6553 percentage points.

## Matched-FAR results

| Normal FAR | Distress recall |
|---:|---:|
| 1% | 19.14% |
| 5% | 42.87% |
| 10% | 55.65% |
| 20% | 70.53% |

These are validation-selected threshold estimates, not monitoring-hour false-alarm measurements.

## TFLite

- FP16 size: 6.18 MB
- Host mean latency: 13.73 ms
- FP32 real-clip class agreement: 100%
- FP16 real-clip class agreement: 100%
- FP16 maximum probability difference: 0.01005989
- Android device latency: NOT MEASURED

## RealWorld-Urdu OOD

- 76 clips
- 37 Aggression
- 39 Normal
- 0 Distress
- Ridge accuracy: 43.42%

OOD cannot verify assault-distress recognition.

## Main limitations

- UrduSpeech labels include 340 ambiguous rows quarantined from verified evaluation.
- Distress recall is low at 5% Normal FAR.
- No continuous stream false-alarm estimate exists.
- Motion, camera, Flutter, Firebase, SMS, and backend are missing or unverified.
- Full corrected fine-tuning across folds has not been completed.
- Stage 2 lacks real custom Urdu field recordings.

## Best next five actions

1. Create one canonical model report and remove superseded historical metrics from active claims.
2. Human-verify or permanently quarantine remaining ambiguous Urdu labels.
3. Build continuous Normal/ambient streams and measure false alarms per hour.
4. Complete corrected multi-crop and temporal-smoothing evaluation.
5. Integrate the ridge TFLite and mock/modular sensor interface into one Android prototype.

## SRS/SDS reconciliation

The SRS/SDS is an intended-system specification, not current implementation evidence.

- Motion and camera modules are planned, not verified implementations.
- Flutter, Firebase, SMS integration, and FastAPI backend source are missing.
- Original Stage 2 Urdu recordings are absent.
- The SRS's older 22,368/22,291 corpus totals and 75.38%/75.79% model claims are historical.
- Use `docs/CURRENT_MODEL_STATUS.md` for the ridge candidate and `SHEALERT_COMPLETE_PROJECT_STATUS.md` for full module status.
