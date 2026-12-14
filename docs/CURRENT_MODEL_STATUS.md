# SheAlert Current Model Status

**Status date:** 2026-11-30 (section 11 added 2026-12-05, section 12 added 2026-12-09)

This document is the canonical source for current Stage 1 audio-model claims. Historical and rejected experiment values remain in archived audit reports and must not be presented as current.

## 1. Authoritative model

Current validated candidate:

- Frozen YAMNet 1024-dimensional frame embeddings
- Mean pooling plus max pooling
- 2048-dimensional feature vector
- StandardScaler
- Ridge classification head
- Three classes: Distress, Aggression, Normal
- 3-second center-crop input
- 16 kHz, 48,000 float32 samples

The ridge head is not YAMNet fine-tuning and does not alter YAMNet weights.

## 2. Verified data split

- Public datasets only
- 22,229 clips in the verified five-fold public-CV split
- 21,889 clips used in the corrected 5-fold verified-CV ridge comparison
- 76 RealWorld-Urdu clips held out from model selection
- 340 ambiguous UrduSpeech clips excluded and quarantined
- Nested 3-way rotations
- Three seeds: 11, 29, 43
- Threshold and calibration fitting are validation-only

The 340 quarantined rows are not silently relabeled or hidden in the test set. They remain documented in `output/label_assignment_audit.csv`.

## 3. Validated performance

Three-seed ridge result:

| Metric | Value |
|---|---:|
| Pooled macro-F1 | 73.2984% |
| Pooled weighted-F1 | 73.3619% |
| Pooled accuracy | 73.5529% |

Per-class pooled performance:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Distress | 70.4808% | 62.6996% | 66.3629% |
| Aggression | 75.3998% | 77.6991% | 76.5322% |
| Normal | 74.3858% | 79.8048% | 77.0001% |

Verified frozen MLP baseline:

- Pooled macro-F1: 71.6431%
- Ridge improvement: +1.6553 percentage points

These values supersede older 22,291-clip and full-clip results for the corrected, deployment-matched public-CV protocol.

## 4. Matched-FAR results

Mean validation-fitted temperature: 0.5592.

| Normal false-alarm rate target | Distress recall | Distress precision |
|---:|---:|---:|
| 1% | 19.14 +/- 4.50% | 90.95% |
| 5% | 42.87 +/- 4.52% | 82.37% |
| 10% | 55.65 +/- 4.20% | 74.28% |
| 20% | 70.53 +/- 3.25% | 63.99% |

Distress ROC-AUC: 0.8356 +/- 0.0121.

Distress PR-AUC: 0.7398 +/- 0.0183.

These are clip-window results. False alarms per monitoring hour and k-of-n temporal smoothing are not yet measured because continuous held-out streams are unavailable.

## 5. TFLite deployment

| Artifact | Size | Host mean latency |
|---|---:|---:|
| Ridge FP32 TFLite | 12.311 MB | 13.78 ms |
| Ridge FP16 TFLite | 6.178 MB | 13.73 ms |
| Ridge Keras head | 0.165 MB | Not applicable |

Real-audio parity:

- 100 real held-out Fold 2 clips
- FP32 class agreement: 100%
- FP16 class agreement: 100%
- FP16 maximum probability difference: 0.01005989

Physical Android latency is NOT MEASURED.

## 6. Out-of-distribution result

RealWorld-Urdu:

- 76 clips
- 37 Aggression
- 39 Normal
- 0 Distress
- Ridge accuracy: 43.42%

This set cannot validate assault-distress recall. It is retained as an independent domain-shift check only.

## 7. Files

- Keras candidate: `shealert_audio_pipeline/output/models/shealert_verified_ridge_head.keras`
- FP32 candidate: `shealert_audio_pipeline/output/models/shealert_verified_ridge_fp32.tflite`
- FP16 candidate: `shealert_audio_pipeline/output/models/shealert_verified_ridge_fp16.tflite`
- Three-seed CV result: `shealert_audio_pipeline/output/verified_head_variants.json`
- Matched-FAR result: `shealert_audio_pipeline/output/ridge_matched_far.json`
- Real-audio parity: `shealert_audio_pipeline/stage1_verification/verified_ridge/real_audio_parity.json`
- Reproduction script: `shealert_audio_pipeline/export_verified_ridge_head.py`

## 8. Rejected historical results

Do not use these as current model claims:

- 75.97% and 75.79% historical aggregate accuracy/F1
- 87.52% historical safety-gated distress recall
- 78.61% full-clip cached baseline
- 46.72% center-crop baseline
- 44.67% fine-tuned macro-F1
- 72.78% fine-tuned Normal FAR
- Fine-tuned 68% FP16 class agreement

These values describe older datasets, splitting protocols, full-clip pooling, or rejected fine-tuned artifacts.

## 9. Follow-up benchmarks (2026-11-25 to 2026-11-26)

### 9.1 Head experiments & calibrated ensembles (`shealert_audio_pipeline/head_experiments.py`)

Evaluated across the exact same 5-fold nested 3-way rotation and 3 seeds (`11, 29, 43`, 15 runs per experiment) on verified 2048-d center-crop embeddings (`shealert_audio_pipeline/output/head_experiments/results_table.md`):

| Experiment | Description | Pooled Macro-F1 | Recall @ 5% FAR | Recall @ 10% FAR | OOD Accuracy |
|---|---|---:|---:|---:|---:|
| `R0` | Ridge baseline (`alpha` in `[0.1, 1, 10]`) | 73.30% | 43.54% | 56.39% | 43.42% |
| `L1` | Logistic Regression (`C` tuned on val) | 73.70% | 45.39% | 58.06% | 46.05% |
| `M0` | Frozen MLP (`2048-256-64-3`, scaled) | 74.51% | 46.92% | 60.43% | **47.37%** |
| `E1` | Calibrated average (`R0` + `M1`) | 73.82% | 47.95% | 60.38% | **47.37%** |
| **`E2`** | **Calibrated average (`R0` + `M0`)** | **75.05%** | 48.16% | 60.35% | 44.74% |
| `E3` | Calibrated average (`L1` + `M0`) | 74.70% | **48.32%** | **60.40%** | **47.37%** |

`R0` remains the exported single-head TFLite candidate (`shealert_verified_ridge_fp16.tflite`); `E2` is the strongest offline calibrated ensemble on the verified frozen embeddings.

### 9.2 Fair Kaggle Step 1B fine-tuning rerun (`kaggle_step1b_retry/`, `result_kaggle/`)

Reran Step 1B (`layer13` + `layer14` fine-tuning, batch size 32, differential LR `1e-5`/`1e-4`, Stage 1 BN `training=True` → Stage 2 BN frozen `training=False`, source-balanced sampling, training-fold-only noise mixing) across all 5 folds on Kaggle T4 GPU (seed 11, `result_kaggle/comparison_summary.csv`):

| Model (5-fold mean ± std, seed 11) | Macro-F1 | Recall @ 5% FAR | Recall @ 10% FAR | UrduSER | UrduSpeech | AudioSet | OOD Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Ridge (Verified)** | **73.31 ± 1.04%** | **43.48 ± 5.27%** | **56.44 ± 4.88%** | 35.33% | 42.32% | 77.02% | 43.42% |
| Frozen MLP (Notebook) | 71.11 ± 1.98% | 41.09 ± 8.76% | 54.66 ± 8.29% | **37.80%** | **44.51%** | 78.27% | 45.00% |
| Step 1B Fine-tuned | 66.96 ± 2.56% | 37.29 ± 5.80% | 52.21 ± 5.14% | 25.80% | 35.67% | **79.06%** | **49.73%** |

**Decision: `KEEP RIDGE`.** Even under fair training conditions (with all 54 YAMNet BN and 2 head BN stats verified bit-identical), Step 1B trailed Ridge on Macro-F1 (`-6.35 pts`), 5%/10% FAR recall, UrduSER, and UrduSpeech, despite higher OOD (`+6.31 pts`) and AudioSet (`+2.04 pts`) recall.

## 10. Current limitation

The current model does not cover custom assault-specific Urdu phrases such as bachao, madad karo, and choro mujhe. Those phrases are not in the public-corpus model and remain outside public-data Stage 1.

## 11. Custom Urdu data results (2026-12-05)

Full details: `docs/CUSTOM_URDU_PROGRESS_REPORT.md`. Source files: `kaggle_custom/results_phase4/`, `results_phase5/` and `results_hardneg_latest/`.

- **Data:**
  - 1,238 clips, 72 speakers;
  - frozen test set = fold 0 of `dataset_splits.csv` (14 speakers, 255 clips, all recorded in the quiet room), SHA-256 `cd7d12c8…`.
- **Environment:** Kaggle. The public R0 reference reproduced at 73.31 % (official 73.30).
- **Clip results, frozen test, scored once** (Macro-F1 %, 95 % speaker-bootstrap CI):

| Model | Clean | Moderate noise | Hard noise | RealWorld-Urdu |
|---|---|---|---|---|
| Public only (Ridge) | 43.4 [39.8, 47.3] | 36.0 [28.6, 43.0] | 33.4 [27.9, 37.5] | 25.6 [19.2, 32.6] |
| **Custom only (Ridge, alpha 1000, balanced, 100 % aug v2)** | **63.1 [55.9, 69.8]** | **58.6 [50.8, 65.5]** | **50.2 [43.4, 56.2]** | **37.5 [29.4, 44.9]** |
| Public + custom (MLP × 3) | 60.4 [52.0, 68.3] | 50.8 [43.6, 57.2] | 44.4 [38.6, 48.9] | 34.6 [26.4, 41.5] |

- **Custom only vs public + custom:** no clear difference (CIs overlap). Custom only is chosen as the simplest: a 12 KB FP16 head.
- **Alerting on clips:** at the validation 5 %-FAR threshold, Distress recall is 61.6 %, with Normal false alarms 2.9 % and precision 86 %.
- **Simulated continuous streams:** at most about 3 % of Distress events are caught at ≤ 1 false alarm/hour, and about 15 % at 3–10 FA/h. For the clip Ridge alone, continuous listening is **not usable**. Tier 2, a 4th Background class and hard negatives were all tested; none was adopted. Later stream-trained YAMNet + Whisper detectors are in section 12.
- **Not shipped:** the custom-only head is a candidate only. A TFLite export and app integration need explicit approval. The shipped Stage 1 model is unchanged (sections 1–5).

## 12. YAMNet + Whisper and stream-trained detectors (2026-12-06 to 2026-12-07)

Full details and caveats: `docs/CUSTOM_URDU_PROGRESS_REPORT.md` (sections 4.1, 4.2, 5.6-5.8) and `CHANGELOG.md`. A plain-language guide: `docs/PROJECT_EXPLAINED.md`. Source files: `shealert_audio_pipeline/output/whisper_compare_tiny/`, `whisper_keywords_tiny/`, `two_stage/`, `stream_whisper/`, `stream_boost/`. The Android prototype (`shealert_android/`, section 13) runs experiment 5; no release has been approved.

- **YAMNet + Whisper-tiny encoder features (clips), frozen custom test, scored once** (Macro-F1 %, 95 % CI): clean **97.2 [93.5, 99.6]**, moderate noise 92.5 [84.5, 97.6], hard noise 84.5 [78.3, 89.1], RealWorld-Urdu 40.1 [32.2, 47.5] (no clear difference from 37.5). Part of the gain is recognising the scripted sentences (sentence-held-out validation check: +28.9 instead of +36.7).
- **Whisper keyword check:** rejected on validation (declared rule not met); the frozen test was not used.
- **Simulated continuous streams** (frozen test streams, 2.67 h, 72 Distress events; chosen on validation streams):

| Detector | Event recall at the strict point | Event recall at the medium point |
|---|---|---|
| Experiment 3, two-stage with Whisper confirmer | 4.2 % at 0 false alarms | 26.4 % at about 1 FA/h; 68.1 % at about 16 FA/h |
| Experiment 4, YAMNet + Whisper on every window | 50.0 % [38.0, 62.0] at 0.38 FA/h | 75.0 % [63.4, 84.5] at 0.75 FA/h |
| **Experiment 5 (best)**, harder audio + Ridge/MLP + 3-window smoothing | **62.5 % [50.3, 73.6] at 0 false alarms** | **80.6 % [69.5, 88.9] at 1.88 FA/h** (5 alarms) |

- **Caveats:** streams are simulated, not phone-tested; the same test streams were scored by notebooks 03-05 and experiments 3-5, so later designs were made after seeing earlier test results; 72 events over 2.67 h means wide CIs (0 false alarms only bounds the rate below about 1.4 FA/h); Whisper-tiny costs about 316 ms per 3 s window on a laptop CPU (YAMNet about 20 ms), unmeasured on a phone.

## 13. Android prototype (2026-12-12 to 2026-12-14)

- `shealert_android/` (native Kotlin) runs, offline: WebRTC voice check → experiment-5 judge (YAMNet + Whisper-tiny encoder + Ridge/MLP, one 22.6 MB FP16 TFLite; FP32 and FP16 100 % class agreement with Python, FP16 p(Distress) within 0.0015) → tiered fusion with the motion_rf_v2 forest (Kotlin port ≤ 4e-9 vs scikit-learn).
- Complete app (contacts, safe zones, PIN countdown, SOS by SMS with location updates, siren, statistics), tested on an Android 15 emulator; 15 Kotlin unit tests pass.
- Physical Android latency, battery and real false alarms per hour are **NOT MEASURED**. Host CPU time for the judge is 60-100 ms per window (not a phone figure). Details: `docs/FUSION_AND_PHONE_RESULTS.md`.
