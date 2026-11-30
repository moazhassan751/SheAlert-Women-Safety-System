# SheAlert - Complete Project Status Audit

**Audit date:** 2026-11-23

**Evidence policy:** This report uses repository files, Git history, test output, manifests, model artifacts, and measured benchmark JSON/CSV files. It does not assume a feature works merely because code or documentation exists.

## 1. Executive Summary

SheAlert is a proposed passive women-safety system combining motion sensing, microphone analysis, camera checking, multimodal fusion, cancellation windows, location, and emergency notification. The repository is primarily an audio/AI research implementation plus Kotlin handover classes.

The strongest verified work is in the public-audio corpus, frozen-YAMNet audio pipeline, three-way nested evaluation, ridge decision-head experiment, TFLite export, and fusion/cascade unit tests.

The complete Flutter application, Android foreground service, motion model implementation, camera implementation, Firebase/SMS/backend integration, geofencing service, and real multimodal evaluation are not present as a complete working application in this repository.

## 2. Project Objective

The project seeks to reduce dependence on manual SOS activation. The proposed system uses accelerometer/gyroscope, microphone, optional camera information, and context-adaptive fusion to detect distress and dispatch an SOS after cancellation windows.

The implemented repository demonstrates many component-level ideas. It does not demonstrate the full emergency workflow on a device or prove real-world detection performance.

## 3. Historical Development Timeline

### 2026-09-30 - Initial repository

- Earliest Git commit: `a6295fe`, 2026-09-30 21:18:43 +0500.
- Added project specifications, the initial audio consolidation pipeline, and the unified manifest.
- Commit `332562d` added initial configuration, loader, utility, and manifest tests.

### 2026-10-02 - Dataset consolidation and Stage 1

- Added dynamic clipping QC and robust decoding.
- Added dedicated UrduSpeech loading and label auditing.
- Added split-seed search and balanced group/fold optimization.
- Added ambient subsampling and 5-fold stratified group splitting.
- QC rejected 1,692 files in the historical manifest process.
- Historical unified manifest: 30,264 clips.
- Historical training manifest: 22,368 clips.
- Historical five-fold split: 22,291 clips plus 77 OOD clips.
- Implemented YAMNet loading, 2048-dimensional mean+max pooling, offline embedding cache, and 5-fold head training.
- Added OOD and TFLite export tools.

### 2026-10-07 - Cascade, fusion, fine-tuning, and handover

- Implemented spectral noise reduction, Tier 1 VAD, Tier 2 DSP filter, microphone watchdog, and cascade coordination.
- Implemented context-adaptive late fusion and fallback logic.
- Implemented Step 1B YAMNet fine-tuning and Stage 2 synthetic/dry-run infrastructure.
- Exported standalone raw-waveform TFLite models.
- Added Android Kotlin handover classes.
- Added simulator and unit/integration tests.
- Created technical audit, Android guide, Stage 1 report, Stage 2 protocol, and defense documents.

### 2026-10-07 - Fine-tuning audit

- The end-to-end fine-tuned model was found inferior to frozen YAMNet in Fold 2 matched-FAR evaluation.
- Fold 2 distress recall fell from 70.34% to 53.48%.
- Normal-speech false alarms rose from 42.75% to 72.78%.
- Macro-F1 fell from 46.72% to 44.67%.
- The fine-tuned artifact was rejected.
- A later exact-content audit found 46 duplicate groups across folds in the frozen split, including 16 involving Fold 2.

### 2026-11-22 to 2026-11-23 - Corrections and verified ridge

- Rebuilt manifests and splits after exact-content deduplication.
- Corrected result: 30,201 unified clips and 22,305 public/OOD training rows.
- Five-fold public CV: 22,229 clips; RealWorld-Urdu: 76 clips in the corrected OOD state.
- Quarantined 340 ambiguous UrduSpeech rows.
- Re-measured center-3-second frozen-head baseline on the label-quarantined verified split: 71.6431% macro-F1.
- Promoted a verified StandardScaler/ridge head:
  - Pooled macro-F1: 73.2984%
  - Pooled weighted-F1: 73.3619%
  - Pooled accuracy: 73.5529%
- TFLite FP16: 6.18 MB, host mean latency 13.73 ms.
- Matched-FAR results: 5% FAR/42.87% distress recall; 10% FAR/55.65%; 20% FAR/70.53%.
- Corrected fine-tuning code for batch size, BatchNorm, weight=1.0, threshold penalization, and named checkpoint restoration.
- Added root pytest configuration and corrected test discovery.

### 2026-11-25 to 2026-11-26 - Head experiments benchmark & fair Kaggle Step 1B rerun

- Benchmarked 8 frozen-feature head variants in `shealert_audio_pipeline/head_experiments.py` (15 fold-seed runs each): `E2` (calibrated `Ridge R0 + MLP M0`) reached **75.05% pooled macro-F1** (48.16% recall @ 5% FAR); `E3` (`L1 + M0`) reached **74.70%**.
- Executed a fair 5-fold Kaggle T4 rerun of Step 1B (`kaggle_step1b_retry/step1b_retry.ipynb`, results in `result_kaggle/`): `66.96 ± 2.56%` macro-F1 vs Ridge `73.31 ± 1.04%` (`KEEP RIDGE`).

## 4. Repository Inventory

| Area | Exact path | Purpose | Status | Importance |
|---|---|---|---|---|
| Head experiments | `shealert_audio_pipeline/head_experiments.py` | 15-run benchmark of R0, R1, L1, M0, M1, E1, E2, E3 | IMPLEMENTED AND VERIFIED | High |
| Head results | `shealert_audio_pipeline/output/head_experiments/` | Benchmark CSV/MD tables and calibrated probability cache | VERIFIED | High |
| Kaggle Step 1B retry | `kaggle_step1b_retry/` | Export, verification, and fair 5-fold GPU notebook | IMPLEMENTED AND VERIFIED | High |
| Kaggle Step 1B outputs | `result_kaggle/` | 5-fold logs, metrics, comparison table, and fold checkpoints | VERIFIED (`KEEP RIDGE`) | High |
| Dataset config | `shealert_audio_pipeline/config.py` | Paths, labels, dataset roots, QC and split settings | IMPLEMENTED AND VERIFIED for local manifest operations | Critical |
| Consolidation | `shealert_audio_pipeline/consolidate.py` | Collect, QC, deduplicate, subsample, and split data | IMPLEMENTED AND VERIFIED | Critical |
| Audio QC | `shealert_audio_pipeline/utils.py` | Duration, SNR, clipping and decoding | IMPLEMENTED AND VERIFIED by unit tests | Critical |
| Public loaders | `shealert_audio_pipeline/loaders/` | Parse CREMA-D, RAVDESS, SEMOUR+, UrduSER, UrduSpeech, ambient and RealWorld-Urdu | IMPLEMENTED AND VERIFIED at loader level | Critical |
| YAMNet model | `shealert_audio_pipeline/models/yamnet_classifier.py` | YAMNet loader and safety heads | IMPLEMENTED AND VERIFIED structurally | Critical |
| Embedding cache | `shealert_audio_pipeline/cache_embeddings.py` | Full/3-second YAMNet embedding caching | IMPLEMENTED AND VERIFIED | High |
| Stage 1 training | `shealert_audio_pipeline/train_stage1.py` | 5-fold cached-embedding head training | IMPLEMENTED AND VERIFIED partly | High |
| End-to-end fine-tuning | `shealert_audio_pipeline/train_stage1_e2e.py` | Raw-waveform YAMNet/MLP fine-tuning | IMPLEMENTED, CORRECTED; FULL RUN NOT VALIDATED | High |
| Ridge export | `shealert_audio_pipeline/export_verified_ridge_head.py` | Train and package validated ridge head | IMPLEMENTED AND VERIFIED | Critical candidate |
| Ridge matched FAR | `shealert_audio_pipeline/evaluate_ridge_operating_points.py` | Temperature scaling and fixed Normal-FAR evaluation | IMPLEMENTED AND VERIFIED | High |
| Cascade | `shealert_audio_pipeline/cascade/` | Noise reduction, VAD, DSP rules, microphone watchdog | IMPLEMENTED AND VERIFIED by unit tests | Critical |
| Fusion | `shealert_audio_pipeline/fusion/late_fusion.py` | Audio/motion weighted fusion and fallbacks | IMPLEMENTED AND VERIFIED by unit tests | Critical |
| Simulator | `shealert_audio_pipeline/simulate_pipeline.py` | Synthetic multi-modal demonstration | IMPLEMENTED, NOT REAL-WORLD VERIFIED | Medium |
| Android handover | `shealert_audio_pipeline/android_handover/kotlin/` | Standalone classifier, cascade, confirmation, payload, and fusion examples | IMPLEMENTED, NOT INTEGRATED AND NOT DEVICE VERIFIED | High |
| Stage 2 ingestion | `shealert_audio_pipeline/stage2_ingest_and_qc.py` | Custom recording ingestion and QC | IMPLEMENTED, NO REAL DATA VERIFIED | Medium |
| Stage 2 training | `shealert_audio_pipeline/train_stage2_urdu.py` | Custom Urdu adaptation and synthetic dry-run | IMPLEMENTED, NOT REAL-DATA VERIFIED | High future |
| Tests | `shealert_audio_pipeline/tests/` | Unit and integration-style test suite | 82 tests passing | Critical |

## 5. Complete System Architecture

Designed flow:

1. Sensor and microphone collection.
2. 2-second/50%-overlap motion windows and 3-second audio windows.
3. Motion LSTM, if present.
4. Audio noise reduction, VAD, and DSP cascade.
5. YAMNet/ridge classification.
6. Context-adaptive late fusion.
7. 20-second cancellation window.
8. Camera check.
9. Location/audio/camera SOS payload.
10. FCM primary and SMS fallback.

The repository demonstrates the audio, cascade, fusion, and payload components. It does not contain the full Flutter app or backend implementation.

## 6. Audio Pipeline

### 6.1 Dataset sources

Public sources represented in the corrected manifest:

- SEMOUR+
- UrduSpeech
- CREMA-D
- UrduSER
- AudioSet screaming
- RAVDESS
- URDU-Dataset-master
- ESC-50
- UrbanSound8K
- RealWorld-Urdu

Historical corrected counts:

- Unified retained: 30,201
- Training: 22,305 public/OOD rows
- Public CV: 22,229
- RealWorld-Urdu: 76
- Distress 7,453
- Aggression 6,618
- Normal 8,234

The final historical report also contains inconsistent older totals. Those are historical, not current evidence.

### 6.2 Integrity

Verified:

- 0 missing manifest paths in raw probe
- 0 unreadable manifest files
- 0 silent files
- 0 exact duplicate content groups after rebuild
- 0 cross-fold duplicate hits
- 0 group/speaker fold overlap
- 0 CV/RealWorld-Urdu path overlap

Unproven:

- Human-semantic correctness of every clip
- 340 UrduSpeech ambiguous records
- 100% ground-truth class correctness

### 6.3 Preprocessing

`cache_embeddings.py` loads audio, converts to mono, resamples to 16 kHz, pads shorts, peak-normalizes, crops center-3-second windows, and extracts YAMNet mean/max embeddings.

Verified status: IMPLEMENTED AND VERIFIED for cache generation and nested-CV experiments.

### 6.4 Cascade

Tier 1: WebRTC VAD.

Tier 2:

- RMS > 1,500 int16
- Pitch > 300 Hz
- ZCR > 0.30
- 2 of 3 required

The Python and Kotlin implementations exist. Unit tests exist. Real battery consumption and real mobile cascade latency are NOT MEASURED.

### 6.5 Classification

Current promoted candidate:

- Frozen YAMNet
- 2048-dimensional mean+max embedding
- StandardScaler
- Ridge classifier converted to a 2048→3 softmax-compatible Keras head

Latest three-seed verified result:

- Macro-F1: 73.2984%
- Weighted-F1: 73.3619%
- Accuracy: 73.5529%
- Distress P/R/F1: 70.4808% / 62.6996% / 66.3629%
- Aggression P/R/F1: 75.3998% / 77.6991% / 76.5322%
- Normal P/R/F1: 74.3858% / 79.8048% / 77.0001%

OOD:

- Corrected 76-clip RealWorld-Urdu accuracy: 43.42%
- Aggression recall: 10.81%
- Normal recall: 74.36%
- No distress labels

Matched FAR:

| Normal FAR | Distress recall | Distress precision |
|---:|---:|---:|
| 1% | 19.14 ±4.50% | 90.95% |
| 5% | 42.87 ±4.52% | 82.37% |
| 10% | 55.65 ±4.20% | 74.28% |
| 20% | 70.53 ±3.25% | 63.99% |

### 6.6 TFLite

Ridge exports:

- FP32: 12.311 MB
- FP16: 6.178 MB
- Host mean latency: 13.73 ms
- FP32 real-clip class agreement: 100%
- FP16 real-clip class agreement: 100%
- FP16 max probability difference: 0.01005989

Physical Android/ARM latency: NOT MEASURED.

## 7. Fine-Tuning Audit

Historical fine-tuning was rejected:

| Metric | Frozen | Fine-tuned | Change |
|---|---:|---:|---:|
| Distress recall | 70.34% | 53.48% | -16.86 pp |
| Normal FAR | 42.75% | 72.78% | +30.03 pp |
| Macro-F1 | 46.72% | 44.67% | -2.05 pp |
| Threat ROC-AUC | 0.7584 | 0.6028 | -0.1556 |

Probable root causes:

- Batch size-one BatchNorm updates
- Distress weight 1.3
- Wrong checkpoint objective
- One-actor Fold 2 bias
- Cross-fold duplicate contamination
- Probability saturation

Corrections are implemented. One epoch/small smoke completed with no metric change. Full corrected fine-tuning is NOT VALIDATED.

## 8. Dataset Integrity

The technical dataset pipeline is reliable enough for manifest and split integrity. Semantic label reliability remains incomplete.

- 340 ambiguous UrduSpeech rows quarantined
- 21,889 CV rows in verified split
- 76 OOD rows
- 21,965 included audited rows

Near-duplicates: NOT MEASURED.

Conflicting-label duplicates: exact-content audit found no retained exact duplicate after rebuild.

## 9. Motion Detection

Status: PLANNED / NOT IMPLEMENTED.

No motion training script or TFLite model exists in this repository. No participant/sample/class distribution or measured motion performance exists.

## 10. Camera Detection

Status: PLANNED / NOT IMPLEMENTED.

No MobileNet, camera permissions, bounding-box processing, camera test, or camera-model weights exist in the repository. The Kotlin/SOS classes contain optional camera snapshot fields only.

## 11. Multimodal Fusion

Status: IMPLEMENTED AND VERIFIED by unit tests, NOT REAL-WORLD MULTIMODALLY VALIDATED.

Python and Kotlin fusion formulas differ in default thresholds and implementations:

- Python standard threshold: 0.50
- Kotlin standard commute threshold: 0.35
- Kotlin audio threat can trigger independently
- No actual sensor model supplies `s`
- No real app supplies both modalities
- No combined evaluation dataset exists

The project cannot claim multimodal detection performance.

## 12. Flutter, Backend, Firebase, and Emergency Workflow

Status: PLANNED or PARTIAL HANDOVER ONLY.

No Flutter/Dart project, Android Gradle application, FastAPI backend, Firebase configuration, SMS network implementation, geofence service, or permission UI is present.

Implemented:

- Kotlin payload builder
- Kotlin cancellation manager
- Kotlin cascade classifier wrapper
- Kotlin fusion class

Not demonstrated:

- Foreground microphone service
- Sensor collection
- Camera capture
- Firebase delivery
- SMS fallback
- GPS collection
- Trusted contact storage
- App navigation
- Real cancellation UI
- Ack timer
- Offline behavior
- Privacy/security implementation

## 13. Testing

Current project suite:

- 82 tests collected
- 82 passed
- 12 warnings
- 0 skipped

Coverage by type:

- Manifest and loader tests
- Cascade tests
- Fusion unit tests
- Simulator/synthetic tests
- YAMNet architecture tests
- Ridge and matched-FAR artifact tests
- Stage 2 synthetic tests
- TFLite loading smoke tests

No real-device hardware tests, Flutter tests, backend tests, Firebase/SMS delivery tests, motion data tests, camera tests, or end-to-end emergency tests exist.

## 14. Achievement Register

| Achievement | Result | Validity |
|---|---|---|
| Public dataset consolidation | 30,201 unified historical retained clips | VALID AFTER corrected rebuild |
| Dataset split repair | 0 cross-fold group overlaps | VERIFIED |
| Frozen YAMNet baseline | 71.64% macro-F1 on quarantined verified CV subset | CURRENT |
| Ridge head | 73.30% pooled macro-F1 | CURRENT, validated |
| Real TFLite parity | 100% class agreement on 100 clips for ridge | VERIFIED |
| OOD evaluation | 43.42% accuracy on 76 clips | VALID, limited no distress |
| Cascade unit implementation | 82 test suite includes cascade tests | VERIFIED COMPONENT |
| Python fusion | Unit-tested fallback and weight logic | VERIFIED COMPONENT |
| Android Kotlin handover | 5 handover Kotlin classes | IMPLEMENTED, NOT INTEGRATED |
| Stage 2 dry-run | Synthetic tests pass | VERIFIED DRY-RUN ONLY |
| Motion and camera | No implementation artifact | NOT ACHIEVED |
| Full app/backend | No project source | NOT ACHIEVED |

## 15. Failed and Outdated Experiments

- 1.3-weight YAMNet fine-tuning: FAILED
- Full-clip vs center-crop conflation: CORRECTED
- 46 cross-fold duplicate split: CORRECTED
- Historical 78.61% full-clip result: NOT DEPLOYMENT-COMPARABLE
- Historical fine-tuned TFLite FP16: FAILED parity
- Corrected five-crop E1 cache: INCOMPLETE on CPU
- Augmentation, focal loss, source balancing and label cleaning variants: NON-BEST / FAILED relative to baseline
- Five-fold fine-tuned CV aggregate: the current summary contains only Fold 2 and therefore is not a valid five-fold aggregate; it is obsolete as a five-fold claim.

## 16. Numerical Scorecard

Rubric:

- Architecture 15%
- Dataset 15%
- Audio model 20%
- Motion 10%
- Camera 10%
- Fusion 10%
- Mobile/backend 10%
- Testing/reproducibility 10%

| Category | Score | Evidence |
|---|---:|---|
| Architecture | 70 | Strong documentation and component design; missing app implementation |
| Dataset quality | 55 | Strong technical integrity, weak semantic verification |
| Audio model | 68 | Ridge improvement validated, low low-FAR distress recall |
| Motion | 0 or NOT ASSESSABLE | No implementation/evaluation |
| Camera | 0 or NOT ASSESSABLE | No implementation/evaluation |
| Fusion | 45 | Unit-tested engine, no real multimodal data |
| Mobile/backend | 25 | Kotlin handover only |
| Testing/reproducibility | 75 | 82 tests and artifacts, but hardware/end-to-end gaps |

Overall evidence-weighted readiness: approximately 47/100 for a complete research/deployed system, but this is not a university grade.

## 17. Current Limitations

- 340 UrduSpeech ambiguous labels
- OOD no Distress
- 42.87% distress recall at 5% Normal FAR
- No continuous false-alarm/hour stream
- No physical Android latency
- No corrected multicrop cache
- No full fine-tuning across corrected splits
- No motion/camera implementations
- No Flutter/backend integration
- No real multimodal evaluation

## 18. Pending Work

Priority work:

1. Establish a human-verifiable public and custom ground-truth label protocol.
2. Correct and complete five-crop, threshold, and temporal-smoothing evaluation.
3. Implement and evaluate the motion modality.
4. Implement or honestly defer camera.
5. Build the Flutter/Android monitoring service.
6. Implement backend/Firebase/SMS.
7. Run real end-to-end tests and FPR/latency/battery studies.
8. Prepare final thesis and reproducibility documentation.

## 19. Step-by-Step Roadmap

### Phase 1 - Correctness

- Freeze the verified ridge model and split.
- Resolve label ambiguity or quarantine as policy.
- Create one canonical model report and remove conflicting historical claims.
- Add continuous audio benchmark streams.

### Phase 2 - Dataset and audio

- Human listen and verify ambiguous UrduSpeech samples.
- Add authentic custom Urdu recordings only after collection.
- Complete multi-crop evaluation.
- Calibrate thresholds and temporal smoothing.
- Measure false alarms per hour.

### Phase 3 - Motion and camera

- Implement subject-disjoint motion pipeline.
- Evaluate LSTM and ablation baselines.
- Add real camera/person detection if needed.
- Do not claim camera reliability until measured.

### Phase 4 - Multimodal app

- Implement Android foreground service and modality interfaces.
- Integrate one source of truth for thresholds.
- Add real geofencing, cancellation, GPS, payload, and dispatch.
- Add fallback behavior and offline handling.

### Phase 5 - Validation

- Real user/instrumented testing.
- Matched-FAR end-to-end ablation.
- Battery, latency, network failure, and hardware watchdog testing.

### Phase 6 - Submission

- Update thesis tables.
- Create reproducible commands.
- Document limitations and negative results.

## 20. Next Five Actions

1. Create canonical current-model documentation and remove conflicting historical metrics from quickstart claims.
2. Human-verify or permanently quarantine UrduSpeech ambiguity.
3. Build continuous Normal/ambient monitoring streams and measure false alarms per hour.
4. Complete corrected multi-crop training and compare against ridge.
5. Start one integrated Android prototype with the verified ridge TFLite and a mock sensor interface before any backend expansion.

## 21. Final Honest Assessment

SheAlert has a strong dataset/experiment documentation foundation and a useful component-level Python implementation. The ridge audio result is a validated improvement over the frozen MLP, but distress recall remains limited at low false-alarm rates.

The project is not yet a complete mobile safety system. Motion, camera, application, backend, and real multimodal integration are the major gaps. The strongest next move is disciplined end-to-end integration and real-world evaluation, not additional speculative model complexity.

## 22. SRS/SDS Reconciliation

The SRS/SDS describes the intended complete system; it must not be read as proof that all requirements are implemented.

| Module | Repository evidence | Audit status |
|---|---|---|
| M1/M2 Motion | No motion model, subject-disjoint result, or Android sensor implementation | PLANNED / UNKNOWN |
| M3 Audio | Python cascade and Kotlin handover; unit tests and synthetic integration | IMPLEMENTED, NOT DEVICE VERIFIED |
| M4 Audio | Public corpus, caches, ridge candidate, matched-FAR and TFLite | PUBLIC DATA VERIFIED; STAGE 2 BLOCKED |
| M5 Fusion | Python/Kotlin fusion and unit tests | IMPLEMENTED, NOT MULTIMODALLY VERIFIED |
| M6 Confirmation | Kotlin countdown/PIN class | IMPLEMENTED, NOT APP VERIFIED |
| M7 Camera | No camera model or application integration | PLANNED |
| M8 SOS | Kotlin payload builder and SMS text formatter | PARTIALLY IMPLEMENTED |
| M9 Flutter | No Dart/Flutter or Android application source tree | PLANNED |

Major SRS conflicts:

- The SRS uses older 22,368/22,291 corpus totals. The corrected rebuild uses 22,305 public/OOD manifest rows and 22,229 public-CV clips.
- The SRS uses older 75.38% or 75.79% MLP results. The latest label-quarantined ridge result is 73.2984% macro-F1.
- The SRS says one-unit 71/71 tests; the actual project suite now contains 82 tests.
- The SRS marks original field data as collected; repository evidence finds no real custom recordings.
- The SRS marks backend/API implementation status unknown in Appendix C; no FastAPI source or deployment exists.

The canonical current model source is [docs/CURRENT_MODEL_STATUS.md](/F:/SheAlert-Women-Safety-System/docs/CURRENT_MODEL_STATUS.md).
