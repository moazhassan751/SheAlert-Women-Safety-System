# SheAlert — Engineering Work Log & Changelog

This document tracks all completed engineering milestones, algorithmic choices, data pipeline revisions, and system benchmarks in chronological order.

---

## Log Entry: 2026-12-27 to 12-28 — Real-phone test of the final app (v5)
* v5 installed on the phone 27 Dec 19:50 (data kept). Guided test (`analysis/phone_full_test.py`), results report (`analysis/phone_full_results.py`), CPU/memory/battery sampler (`analysis/phone_resources.py`).
* Staged acts: 5 of 8 danger acts rang, 0 of 12 must-not-ring acts; median 4.9 s to the ring. Everyday: 0 checks in 14.2 h (night, home, road traffic, a salon). Judge 184 ms; SheAlert about 0.53 % battery per hour (Android's estimate). Checklist 12 of 12 pass; protection is off after a restart.
* Report fix: acts keep their alarms 1.5 s longer (the app's 3-window smoothing), battery spans start at an "unplug now" mark, checklist spans are left out of the delay.
* Docs: `docs/FUSION_AND_PHONE_RESULTS.md` section 7, `docs/HOW_SHEALERT_WORKS.md`, `docs/FYP2_DEMO_SLIDES_CONTENT.md` (+ PDFs), `docs/PHONE_TEST_PLAN_27_28_DEC.md`. Report: `shealert_audio_pipeline/output/phone_tests_2026-12-27/`.

## Log Entry: 2026-12-27 — Scream check, record only (v5)
* Cause: the judge learned Distress from spoken phrases and caught 0 % of unseen screams offline.
* Offline check (`analysis/scream_check.py`): YAMNet's "Screaming" score, 0.45 in 2 of 4 windows (chosen on one half by a rule declared beforehand, judged once on the other half). Unseen Nonspeech7k screams 62.4 % [52.8, 71.8]; Urdu talk and angry shouting 0 %; laughter and children about 1 %; crying 8.6 %; muffled (pocket-like) 5.7 %. Clean recordings, not through a phone.
* App v5 (commit ae5631e): the scream check only records by default (Activity + score diary); a Settings switch makes it ring a 30 s check. Judge and sound lines unchanged. Model: `android_export/export_phone_scream.py` (FP32; FP16 failed parity).
* Tests: 99 Kotlin, `pytest` 222 passed. Not yet installed: phone speed, battery and everyday fires still to measure (`analysis/scream_diary.py`).
* Details: `CHANGELOG.md` (2026-12-27).

## Log Entry: 2026-12-26 to 12-27 — Sound lines set on the real phone (v3, v4)
* v3: strict 0.88 in 1 of 4, medium 0.82 in 4 of 4, from the phone score diary. 21-23 Dec diary: 1.88 → 0.25 checks/h; shout test still 9/9 shouted words.
* v4: strict 0.92. 26-27 Dec evening diary: 0.93 → 0.37 checks/h; shout test unchanged. Chosen after seeing that diary, so later days are its clean test.
* Offline, no app change: 0 of 440 unseen laughs ring; a bigger Whisper or a word hint does not pass the declared rule for Urdu alarm words.
* Details: `CHANGELOG.md` (2026-12-26 to 12-27), `docs/FUSION_AND_PHONE_RESULTS.md` section 6.

## Log Entry: 2026-12-22 — Final app for the 28 Dec presentation
* Cause: on 22 Dec, with High sensitivity (the 21 Dec default), a phone in a pocket on stairs started a motion-only "Are you safe?" check. The check was one silent 1.5 s buzz, it was missed, and an SOS was sent.
* Changes: Standard is the default again (new settings key, so 21 Dec installs move to it). The check rings and vibrates like an alarm clock from the first second (`CheckAlarm.kt`). Countdown 30 s (15 s for a strong sign). Sound is ignored while an alarm rings and for 7 s after. An "I'm safe" SMS is sent when the SOS is stopped. Every alert is a new notification, so the PIN screen opens on a locked phone every time. New demo button "Shout in 10 s (lock the phone)".
* Models, thresholds and fusion rules are unchanged, so the simulated numbers are unchanged.
* Tests: 91 Kotlin (84 before), `pytest` 217 passed. Emulator checks include a locked phone with a PIN and the app in the background, two alarms in a row. Not yet on a real phone.
* Details: `CHANGELOG.md` (2026-12-22), plan `docs/superpowers/plans/2026-12-22-final-app-alarms.md`, `docs/FUSION_AND_PHONE_RESULTS.md` section 5.

## Log Entry: 2026-12-15 — Motion data augmentation (forest and LSTM)
* New `shealert_motion_pipeline/src/motion_aug_experiment.py` (8 tests): trains the forest and LSTM with 2 augmented copies of every training window, scored with the section-22 stream replay and nested selection (setting chosen on the other 5 people). The plain forest reproduces section 22 exactly.
* Result (6 everyday false alarms/h budget): **augmented LSTM 81.7 % of threats, 94.5 % of falls, 5.2 FA/h** (plain LSTM 71.7 / 57.8, forest 69.4 / 96.1 / 7.6). Paired check +10.0 points [+4.4, +15.6], better for 5 of 6 people. Augmenting the forest only helps at 20/h.
* Fusion study with the augmented models: the LSTM still misses its false-SOS budget (1.69/h vs 0.04/h for the forest, own kameez everyday motion); the augmented forest catches 1-2 points more but asks "are you safe" 1.26/h instead of 0.77/h. **The app keeps motion_rf_v2; no app change.**
* Details: motion `outputs/findings.md` section 24, `CHANGELOG.md` (2026-12-15), `docs/FUSION_AND_PHONE_RESULTS.md` section 2.

---

## Log Entry: 2026-12-14 — Android app completed, redesigned, emulator-tested
* `shealert_android/` (native Kotlin + Jetpack Compose) now has every planned prototype feature: protection service (voice check → experiment-5 audio judge, motion forest, tiered fusion), "Are you safe?" PIN countdown, SOS with siren, SMS + map link and location updates, emergency contacts, safe zones, Activity statistics, settings, four-page setup, demo mode. Full interface redesign with light/dark themes and animations.
* Tested screen by screen on an Android 15 emulator; five bugs found and fixed (hold-to-SOS fired on a tap with animations off, keypad under the gesture bar, notification over the PIN pad, stale permission list, delayed safe-zone change). 15 Kotlin unit tests pass.
* Not measured: real phone latency, battery, real microphone/motion, real SMS. Details: `CHANGELOG.md` (2026-12-13 to 12-14), `shealert_android/README.md`, `docs/FUSION_AND_PHONE_RESULTS.md` section 4.
* Commits c407783, 5901939, c0ba19f, 2e81eb5, b2bba71, 516b4cd (pushed 2026-12-14).

---

## Log Entry: 2026-12-12 — Fusion study, phone audio design, Android prototype
* Fusion study (tiered fusion chosen: false SOS 1.50 → 0.04 per hour on simulated streams), YAMNet-only doorman rejected (experiment 5 runs on every voice window), first Android prototype built. Details: `docs/FUSION_AND_PHONE_RESULTS.md`, `CHANGELOG.md` (2026-12-12).

---

## Log Entry: 2026-12-09 — Merge of the Whisper/stream work, audit, documentation corrections
* Merged `audio/whisper-two-stage` (experiments 3-5, YAMNet + Whisper features, live laptop demo) into `main`; the full suite passes (189 tests).
* Audit (details in `docs/PROJECT_EXPLAINED.md`, section 8): headline numbers re-read from the saved result files and confirmed; caveats recorded (scripted-sentence effect, reused test streams, small test, simulation only, Whisper cost on a phone unmeasured, motion results weak).
* Corrected stale test counts and status text in `README.md`, `docs/CUSTOM_URDU_PROGRESS_REPORT.md`, `SHEALERT_PROJECT_QUICK_OVERVIEW.md`, `CLAUDE.md` (priorities) and added section 12 to `docs/CURRENT_MODEL_STATUS.md`.

---

## Log Entry: 2026-12-05 — Custom Urdu Data Pipeline, Kaggle Runs 01–04 & Stream Evaluation
* **Audit and fixes:** `AUDIT_REPORT.md`, `CODE_REVIEW.md`.
  * Kotlin output-shape crash and Tier 2 parity fixed (not yet compiled on a phone).
  * The threshold and temperature code now has a single implementation.
  * Provenance and cache-hash checks added (`provenance.py`).
  * Old E3/E5 results declared invalid.
* **Custom pipeline (`shealert_audio_pipeline/custom/`):**
  * frozen test-fold guard;
  * shared preprocessing contract;
  * file-split real-noise pool (train 470 / val 94 / test 94);
  * augmentation v2;
  * `FastRidgePath` (7.4× faster than scikit-learn);
  * a validation-only experiment grid;
  * stream simulation, Background-class and hard-negative experiments, re-record scorer.

  The suite has 110 passing tests.
* **Kaggle results** (`kaggle_custom/`): custom-only Ridge scores **63.1 %** Macro-F1 [55.9–69.8] on the frozen custom test against 43.4 % for the public model, and 50.2 % in hard noise.
* **Streams:** at most about 3 % of Distress events caught at ≤ 1 FA/h.
  * Noise-only windows outscored distress (AUC 0.37). Hard negatives fixed that (AUC 0.85) but cost 4–16 points of clip F1 and still gave no usable stream recall.
  * Not adopted. Root cause and next steps are in `docs/CUSTOM_URDU_PROGRESS_REPORT.md`.
* **Decisions pending:** ship custom-only Ridge (Phase 6); "confirm before sending" alert design; remove Tier 2 as a hard gate.

---

## Log Entry: 2026-11-26 — Fair 5-Fold Kaggle Step 1B Fine-Tuning Rerun (`KEEP RIDGE`)
* **Dataset export & verification (`kaggle_step1b_retry/`):** Exported all 21,889 verified CV clips + 76 OOD clips (`2.280 GB`) as full-clip peak-normalized 16 kHz mono `PCM_16` WAVs matching `cache_embeddings.py`, with 0 cross-fold group leakage (`verify_export.py`: 200/200 clips > 0.999 cosine similarity, 500-clip min 0.9973 > 0.995).
* **Fair training protocol (`step1b_retry.ipynb`):** Fixed all prior Step 1B weaknesses: batch size 32, fresh M0 head per fold (removed leaky `stage1_head_best.keras` warm start), Stage 1 head BN `training=True` → Stage 2 head BN frozen `training=False`, differential LR (`1e-5` backbone / `1e-4` head) with warmup + cosine decay + grad clip `1.0`, source-balanced sampling, training-fold-only ambient noise mixing (5–15 dB SNR), and composite validation early stopping.
* **5-fold Kaggle T4 result (`result_kaggle/`):** Completed all 5 folds in ~92 minutes with all 54 YAMNet BN and 2 head BN moving stats verified bit-identical. Step 1B achieved **66.96 ± 2.56%** macro-F1 (OOD **49.73%**, AudioSet **79.06%**) vs verified Ridge **73.31 ± 1.04%** (5% FAR recall: 37.29% vs 43.48%; 10% FAR recall: 52.21% vs 56.44%; UrduSER: 25.80% vs 35.33%; UrduSpeech: 35.67% vs 42.32%).
* **Decision:** **`KEEP RIDGE`** — even under fair training conditions, top-block YAMNet fine-tuning did not outperform frozen-feature Ridge on matched-FAR or Urdu distress recall.

---

## Log Entry: 2026-11-25 — Head Experiments Benchmark & Calibrated Ensembles (`E2 = 75.05%` Macro-F1)
* **Benchmark engine (`shealert_audio_pipeline/head_experiments.py`):** Evaluated 8 head variants (`R0`, `R1`, `L1`, `M0`, `M1`, `E1`, `E2`, `E3`) across the 5-fold nested 3-way rotation and 3 seeds (`11, 29, 43`, 15 runs each) on verified 2048-d center-crop embeddings (`output/head_experiments/`).
* **Results (`output/head_experiments/results_table.md`):**
  * `R0` (Ridge): **73.30%** pooled macro-F1 (43.54% @ 5% FAR, 56.39% @ 10% FAR).
  * `L1` (Logistic Regression): **73.70%** pooled macro-F1 (45.39% @ 5% FAR, 58.06% @ 10% FAR).
  * `M0` (Frozen MLP, scaled): **74.51%** pooled macro-F1 (46.92% @ 5% FAR, 60.43% @ 10% FAR, OOD 47.37%).
  * `E2` (Calibrated Ridge `R0` + MLP `M0` ensemble): **75.05%** pooled macro-F1 (48.16% @ 5% FAR, 60.35% @ 10% FAR).
  * `E3` (Calibrated Logistic `L1` + MLP `M0` ensemble): **74.70%** pooled macro-F1 (**48.32%** @ 5% FAR, **60.40%** @ 10% FAR, OOD **47.37%**).
* **Zero-retrain probability cache:** Saved `output/head_experiments/calibrated_probabilities.npz` for reproducible ensemble comparisons.

---

## Log Entry: 2026-11-23 — Repository Audit, Verified Ridge Promotion, Calibration, and Test Discovery Fix
* **Repository audit:** Inventoried 337 project files outside the raw/public dataset directory. No files were moved or deleted. Added `docs/REPOSITORY_AUDIT.md` with an essential/useful/historical/redundant/uncertain classification, proposed future structure, duplicate findings, and future-removal candidates.
* **Safe organization fixes:** Added root `pytest.ini` restricting pytest to `shealert_audio_pipeline/tests/`, so upstream ESC-50 dataset tests are no longer accidentally collected. Updated `.gitignore` for nested pytest caches and expanded `shealert_audio_pipeline/requirements.txt` with TensorFlow, scikit-learn, SciPy, tqdm, WebRTC VAD, and Kaggle Hub dependencies.
* **Canonical model documentation:** Added `docs/CURRENT_MODEL_STATUS.md`. Updated root README, Android integration guide, handover README, module specification, documentation index, and panel cheatsheet to identify the ridge candidate as current and legacy 75.97%, 75.79%, 87.52%, and 8.46 MB claims as historical or superseded. Historical reports remain preserved for audit/research context.
* **Verified ridge head:** Promoted the frozen-YAMNet plus StandardScaler/ridge candidate after three-seed nested-CV verification. Pooled macro-F1: **73.2984%**, an improvement of **+1.6553 percentage points** over the verified frozen MLP baseline (**71.6431%**).
* **Ridge OOD and deployment:** RealWorld-Urdu accuracy improved from 40.79% to **43.42%**; the 76-clip OOD set remains without Distress examples. Exported 6.18 MB FP16 TFLite with 100% FP32/FP16 class agreement on 100 real held-out clips and 13.73 ms host mean latency.
* **Calibration and matched FAR:** Added validation-fitted temperature scaling and test-measured threshold sweeps. Mean temperature: **0.5592**. Distress ROC-AUC: **0.8356 ±0.0121**. PR-AUC: **0.7398 ±0.0183**. Normal FAR/Distress recall: 1%/19.14%, 5%/42.87%, 10%/55.65%, 20%/70.53%.
* **Fine-tuning correction:** Patched mini-batch training, `training=False` BatchNorm behavior, distress weight 1.0, checkpoint selection with Normal-FAR penalty, YAMNet `map_fn` batching, and name-based YAMNet weight restoration.
* **Experimental smoke:** Corrected 64/63-clip one-epoch smoke showed 71.73% frozen/fine-tuned macro-F1 and no Normal-FAR change. It validated the training/export path but did not prove full generalization. Full corrected fine-tuning remains incomplete and unpromoted.
* **Verification:** Python source compilation passed. Complete project test suite: **82/82 tests passing**. `pip check` exposed unrelated environment-wide package conflicts outside SheAlert; no organization-related import break was found.
* **Stage 2 guardrail:** No custom Urdu dataset or Stage 2 training code was changed.

---

## Log Entry: 2026-11-22 — Dataset Integrity Re-Audit and Corrected Frozen-Baseline Re-measurement (78/78 Tests Passing)
* **Data correction:** Reworked consolidation to deduplicate identical file-content groups, not only resolved paths. This removed 63 duplicate rows across the public corpus and rebuilt 30,201 retained unified clips and 22,305 public/OOD training-manifest rows.
* **Leakage correction:** Exact duplicate content groups in the rebuilt manifest: 0. Cross-fold duplicate hits: 0. Speaker/group overlaps across folds: 0. RealWorld-Urdu CV-path overlap: 0.
* **Corrected five-fold split:** Fold 0 4,446, Fold 1 4,446, Fold 2 4,445, Fold 3 4,446, Fold 4 4,446 public CV clips; OOD 76 RealWorld-Urdu clips.
* **Corrected authoritative E0b:** Re-cached 3-second center-crop YAMNet embeddings and reran 3-way nested CV with seeds 11, 29, and 43. Pooled macro-F1: **70.61%**; accuracy: **71.02%**; weighted-F1: **70.70%**.
* **Fine-tuning parity:** A fresh 100-real-clip rerun found FP32 TFLite class agreement 100.00% with near-zero probability difference, but FP16 TFLite class agreement fell to **68.00%** with maximum absolute probability difference **0.9999950528**. The fine-tuned artifact remains rejected.
* **Five-crop status:** Corrected five-crop cache was started but stopped after the CPU-bound run proved impractical on this i3 laptop; the previous 72.74% E1 number is not applied to the rebuilt, deduplicated split and is marked stale/superseded.
* **Verification:** Added the corrected corpus integrity report and pytest assertions. Full suite: **78 / 78 tests passing**.

---

## Log Entry: 2026-11-22 — Stage 1 Improvement Infrastructure (74/74 Tests Passing)
* **Scope:** Added a 3-way train/validation/test nested rotation over the existing 5 speaker-grouped folds, 3-seed support, hash-keyed cache configuration hooks, and a JSON/CSV experiment logger.
* **Streaming baseline:** Added deployment-matched 3-second center-crop YAMNet embedding caching while retaining full-clip caching for E0a comparison.
* **E0 driver:** Added `run_stage1_improvement.py` for honest nested-CV frozen-YAMNet head evaluation; thresholds are chosen from validation data only and test folds are evaluated once per final configuration.
* **Cascade:** Updated the Tier 2 default RMS threshold from 8,000 to 1,500 16-bit units and retained 2-of-3 pitch/ZCR/RMS voting.
* **Public-data guardrail:** No custom Urdu field dataset path or Stage 2 script was changed. Assault-specific Urdu phrases remain uncovered. Stage 2 remains a synthetic-dry-run-only workflow.
* **Verification:** Added leak-safe protocol tests. Test suite: **74 / 74 tests passing**.

* **Follow-up:** Corrected E0 alert evaluation so validation-only distress thresholds are applied to each corresponding test fold, and added speaker-cluster bootstrap confidence intervals. Added E1 multi-crop cache/runner infrastructure using five deterministic random 3-second crops per public clip. Current test suite: **76 / 76 tests passing**.
* **E1 result:** Five-crop validation-selected aggregation produced **72.74% pooled macro-F1** versus **71.60%** for corrected deployment-matched E0b (+1.13 percentage points). Validation-selected alert thresholds gave **87.54% distress recall / 40.06% Normal FAR** for E1, versus **86.67% / 41.99%** for E0b.
* **E2-E5 results:** UrduSpeech relabel/drop cleaning did not beat E0b. Public-noise augmentation fell to 48.46% pooled macro-F1. Focal loss and weight decay did not beat baseline; inverse-frequency source balancing also degraded performance. These are recorded as negative experiments.
* **E6-E7:** Partial fine-tuning remained rejected from prior evidence and no deployable stronger teacher artifact was validated.
* **E8:** Temperature-scaling and k-of-n utility functions plus tests were added; no false alarms-per-hour result is claimed without sequential held-out monitoring audio.
* **Final validation:** 77/77 tests passing, OOD frozen-head RealWorld-Urdu reached 42.86% accuracy, and the deployment TFLite remains 8.46 MB with 13.06 ms mean / 14.21 ms p95 host latency.

---

## Log Entry: 2026-10-16 — Creation of Universal AI Master Context Document (`SHEALERT_MASTER_CONTEXT.md`) (71/71 Tests Passing)
* **Author:** Moaz Hassan Khan Manj (231168)
* **Purpose:** Single-source-of-truth master document designed to transfer full project context to any external AI assistant (Claude, ChatGPT, Cursor, Codex) with zero manual prompting needed.
* **Scope Documented:**
  1. Complete system architecture, multi-modal pipeline, and requirements (FR-1.1 through FR-9.6).
  2. Verified Stage 1 status: 22,291 clips, zero-leakage 5-fold CV (75.79% F1, 87.52% distress recall), and delivered mobile binaries (`shealert_e2e_audio_fp16.tflite`).
  3. Authoritative Stage 1 technical audit findings (Step 1B fine-tuning failure, single-speaker UrduSER artifact, and RMS threshold recalibration).
  4. Motion subsystem strategy: 6-axis IMU resolution (UCI HAR 50 Hz Accel+Gyro + MobiAct Accel+Gyro + Custom Volunteer Accel+Gyro) and UniMiB SHAR 3-axis handling.
  5. Delivered Kotlin handover package (`android_handover/`).
  6. Detailed remaining work checklist and December 14 FYP 60% presentation & live demo blueprint.
  7. Test suite verified passing with **71 / 71 tests passing (100% pass rate)**.

---

## Log Entry: 2026-10-07 — Execution of Full System Handover, E2E Raw Audio TFLite, Stage 2 Protocol & Defense Slide Deck (71/71 Tests Passing)
* **Author:** Moaz Hassan Khan Manj (231168)
* **Components Delivered:**
  1. **Production Unified End-to-End TFLite Binary (`shealert_e2e_audio_fp16.tflite`):**
     * Converted complete computational graph: `[48000]` float32 raw PCM $\to$ YAMNet backbone $\to$ Dual-Pooling (mean+max) $\to$ Production Safety Head $\to$ `[3]` probabilities.
     * Evaluated on 50 real held-out audio clips: 100.0% class prediction agreement against Keras; mean host CPU latency = **13.06 ms** (p95 = 14.21 ms); binary size = **8.46 MB** (well below 15 MB mobile budget).
  2. **Mobile Engineering Handover Package (`android_handover/`):**
     * Production Kotlin classes: `SheAlertAudioClassifier.kt`, `AudioCascadeManager.kt`, `LateFusionEngine.kt`, `EmergencyConfirmationManager.kt`, and `SosPayloadBuilder.kt`.
     * Handover guide `README_HANDOVER.md` for mobile leads Hunain Ahmed and Mahad Jokhio.
  3. **Stage 2 Field Audio Collection Protocol (`docs/STAGE2_FIELD_COLLECTION_PROTOCOL.md`):**
     * Standardized ethics and field recording protocol across 20–30 female volunteers and 6 mobile environments in Islamabad (quiet room, corridor, cafeteria, lawn, moving vehicle, commercial market).
     * Phonetic scripts for Pakistani Urdu distress phrases (*Bachao*, *Madad karo*, *Choro mujhe*), quality gates ($\text{SNR} \ge 10$ dB, duration $\ge 3$s), and Cohen's Kappa agreement calculation.
  4. **FYP Viva Defense Slide Deck Outline (`docs/FYP_VIVA_DEFENSE_SLIDES_OUTLINE.md`):**
     * Comprehensive 15-slide presentation script covering trauma psychology (tonic immobility), zero-leakage 5-fold stratification, 3-tier cascade battery conservation, verified benchmarks (75.79% F1, 87.5% recall), and late fusion.
  5. **Automated Test Coverage (71/71 Passing):**
     * Created `tests/test_end_to_end_handover.py`. Full test suite passing with **71 / 71 tests passing (100% pass rate)**.

---

## Log Entry: 2026-10-07 — Comprehensive Stage 1 Technical Audit, Empirical Re-evaluation & Scientific Corrections
* **Author:** Moaz Hassan Khan Manj (231168)
* **Audited Scope:** Step 1B Fine-Tuning, UrduSER Evaluation, Baseline Discrepancy, TFLite FP16 Parity, Mobile Latency Claims, Acoustic Cascade, Proposal Compliance
* **Milestone Status:** **Step 1B: NOT COMPLETE / FAILED — TFLite Handover BLOCKED**
* **Audit Resolutions & Empirical Findings:**
  1. **Matched-FAR Re-Evaluation of Step 1B:**
     * Evaluated both baseline (`stage1_head_best.keras`) and fine-tuned (`stage1_e2e_raw_fp16.tflite`) models on identical 4,442 held-out clips from Fold 2.
     * At default threshold (0.50), the fine-tuned model severely regressed: Distress recall dropped from 70.34% to 53.48% (-16.86%), Speech Normal false alarms exploded from 42.75% to 72.78% (+30.03%), and Binary Threat ROC-AUC dropped from 0.7584 to 0.6028 (-0.1556).
     * Across matched False-Alarm Rates (5% through 70%), the baseline model strictly dominated the fine-tuned model at every operating point.
     * At matched 54.49% normal speech FAR, baseline achieved 83.62% distress recall vs fine-tuned 53.48% (+30.14% higher sensitivity for baseline).
     * Apparent scream improvement was an artifact of probability over-saturation induced by the safety loss weight ($w=1.3$). Step 1B failed acceptance criteria.
  2. **UrduSER Single-Speaker Artifact Documented:**
     * UrduSER comprises 10 actors (150 clips each = 50 Distress, 50 Aggression, 50 Normal).
     * Anchor Fold 2 contains **only Actor 2** ($n=50$ distress clips). Initial baseline recall was low on Actor 2 (20%) due to low-arousal prosody, but was 76% on Actor 9 (Fold 0).
     * Fine-tuning improved Actor 2 distress recall from 20% to 78% (+29 clips), but on Fold 0 fine-tuning degraded UrduSER distress recall from 77% to 62%.
     * Claims of generalized Urdu prosody adaptation from $n=50$ clips were invalid and refuted.
  3. **Baseline Metric Discrepancy Resolved:**
     * Traced difference between Step 1A cached 5-fold evaluation (78.61% Fold 2 Macro-F1) and the report's baseline (46.72% Macro-F1).
     * Step 1A cached embeddings used dual-pooling over variable-length full audio (up to 10s), capturing screams anywhere in the file.
     * The report pipeline forced audio into rigid 3.0s center crops, truncating dialogue and collapsing Aggression recall from 79.0% to 19.86%.
     * 16 clips were excluded by Condition 3 label cleanup ($4,458 \to 4,442$). 46.72% is the authoritative baseline metric for 3.0s center-cropped raw streaming.
  4. **TFLite FP16 Parity Real Audit:**
     * Benchmarked 100 real held-out audio clips: FP16 max absolute difference against Keras is **0.3581**, mean difference is **0.0047**, with 99.0% class agreement.
     * Prior claims of `0.00000000` parity were an artifact of evaluating Gaussian random noise or clamped probabilities.
  5. **Hardware Latency Correction:**
     * Full raw E2E inference latency (45.6 to 75.2 ms) was measured on host laptop CPU (Intel Core i3-10110U, Windows). Physical Android device latency has not yet been measured.
  6. **Acoustic Cascade & RMS Threshold Recalibration:**
     * Evaluated 1,306 real audio clips. The hardcoded Tier 2 threshold (`RMS > 8,000` int16, ~-12.2 dBFS) discarded 92.0% to 95.3% of true distress clips and 100% of UrduSER distress clips, because median distress RMS is 2,338 int16 (~-23 dBFS).
     * Recalibration to an evidence-based threshold (RMS > 1,500 int16) with 2-of-3 voting (RMS, pitch, ZCR) specified in Kotlin integration.
  7. **Proposal Alignment & Architectural Terminology:**
     * Restored Proposal FR-6.3 *Dead Man's Switch PIN* (4-digit cancellation PIN); removed claims of a covert reversed PIN with a fake screen.
     * Reconciled motion classes to Proposal FR-2.1 (*Normal Activity*, *Fall/Collapse*, *Struggle/Resistance*, *Forced Movement*).
     * Automated test count clarified: 67/67 tests passing in pytest.

---

## Log Entry: 2026-10-07 — Stage 2 Ingestion/Augmentation Engine, 5-Fold CV Runner, & Academic Defense Report (67/67 Tests Passing)
* **Author:** Moaz Hassan Khan Manj (231168)
* **Modules:** Module 3 (Acoustic Cascade), Module 4 (YAMNet Domain Adaptation), Module 5 (Late Fusion)
* **Proposal Requirements:** FR-3.0, FR-4.1, FR-4.2, FR-4.4, FR-4.5, Section 9.3, Section 10, OB-2, LM-5
* **Components Delivered:**
  1. **Stage 2 Ingestion, QC & Cohen's Kappa Engine (`stage2_ingest_and_qc.py`):**
     * Automates standardization of custom field recordings to 16 kHz mono 16-bit PCM.
     * Enforces Section 10.4 QC gate (duration $\ge 3.0$s, dynamic clipping ceiling, SNR $\ge 10.0$ dB, Normal cap $\le 40\%$).
     * Inter-annotator agreement engine computing Cohen's Kappa score ($\kappa \ge 0.80$).
     * Automated export of `output/stage2_manifest.csv` and `output/stage2_qc_summary.json`.
  2. **Stage 2 Urdu Domain Adaptation & Augmentation Engine (`train_stage2_urdu.py`):**
     * Loads Stage 1 pretrained weights (`fine_tuned_yamnet_weights.npz` and `fine_tuned_head_best.keras`).
     * Implements Section 9.3 audio augmentations applied to original clips only: pitch shift ($\pm 1.5$ semitones), time stretch (0.9x–1.1x speed), and environmental noise injection (SNR 5–15 dB).
     * Conservative fine-tuning loop ($lr = 1 \times 10^{-5}$) with gradient norm clipping to prevent forgetting.
     * Automated export of final standalone mobile binary: `stage2_final_fp16.tflite` (7.20 MB).
     * Includes synthetic dry-run verification mode ensuring 100% plug-and-play execution when field recordings arrive.
  3. **Automated 5-Fold Cross-Validation Matrix Runner (`run_5fold_cv.py`):**
     * Coordinates execution and aggregation across all 5 speaker-stratified folds.
     * Generates statistical summary ($\text{Mean} \pm \text{Std}$) for Macro F1, Distress Recall, Aggression Recall, Normal Recall, UrduSpeech Recall, UrduSER Recall, and Scream Recall.
     * Exports publication-ready JSON (`five_fold_cv_summary.json`) and Markdown table (`five_fold_cv_table.md`).
  4. **Comprehensive Stage 1 Final Academic & Technical Evaluation Report (`docs/STAGE1_FINAL_REPORT.md`):**
     * Complete publication-ready report documenting the AudioSet bottleneck, empirical breakthroughs (+58% UrduSER recall), on-device LM-5 compliance, and mathematical justification of the safety-biased loss function for supervisors and panel evaluation.
  5. **Automated Testing Suite (67/67 Passing):**
     * Added `tests/test_stage2_pipeline.py`.
     * Full test suite passing with **67 / 67 passing tests (100% pass rate)**.

---

## Log Entry: 2026-10-07 — Multi-Modal Pipeline Simulator, OOD Benchmark, ROC Threshold Engine, Android Integration Guide & 61/61 Test Coverage
* **Author:** Moaz Hassan Khan Manj (231168)
* **Modules:** Module 3 (Acoustic Cascade), Module 4 (TFLite Classifier), Module 5 (Late Fusion Engine)
* **Proposal Requirements:** FR-3.0 to FR-3.5, FR-4.4, FR-5.1 to FR-5.4, FR-8.1, FR-9.3, LM-5
* **Components Delivered:**
  1. **Multi-Modal End-to-End Pipeline Simulator (`simulate_pipeline.py`):**
     * Bridges Module 3 (Spectral Subtraction + Tier 1 WebRTC VAD + Tier 2 DSP Rule Filter), Module 4 (`stage1_e2e_raw_fp16.tflite`), and Module 5 (`ContextAdaptiveLateFusion`).
     * Verified against 5 operational integration scenarios:
       - Scenario 1 (Ambient Silence): Discarded at Tier 1 in 8.98 ms; fused threat 1.0% (`[STANDBY / SAFE] STANDBY_NORMAL`).
       - Scenario 2 (Conversational Urdu Speech): Discarded at Tier 1/Tier 2; neural inference skipped; battery saved >90%.
       - Scenario 3 (Violent Assault Crisis / Scream + Struggle): Tier 1 and Tier 2 passed ($f_0 = 470.6\text{ Hz}$, $\text{RMS} = 10,508$); Tier 3 YAMNet triggered (100% Threat probability); fused threat 96.0% $\rightarrow$ `[CRITICAL ALERT] EMERGENCY_DISPATCH_TRIGGERED` in 36.52 ms.
       - Scenario 4 (Hardware Fail-Safe / Mic Disconnected): Hardware watchdog detects interruption $\rightarrow$ automatic switch to `SENSOR_ONLY` fallback ($W_{\text{motion}}=1.0, W_{\text{audio}}=0.0$) triggering emergency dispatch in 7.02 ms.
       - Scenario 5 (Athletic Exercise / Running Motion): Dynamic weight adaptation attenuates motion weight to $0.35$ ($W_{\text{audio}}=0.65$), reducing fused threat from 62% to 21.7% and preventing false alarm (`[STANDBY / SAFE] STANDBY_NORMAL`).
  2. **Out-of-Distribution (OOD) Evaluation (`evaluate_ood_e2e.py`):**
     * Benchmarked standalone FP16 TFLite model on RealWorld-Urdu (77 unconstrained smartphone recordings).
     * 78.9% of aggressive/threatening clips correctly flagged as threats.
     * Verified exact mathematical parity delta ($0.00000000$) between Python Keras model and exported TFLite binary.
  3. **ROC & Decision Threshold Optimization Engine (`analysis/roc_analysis.py`):**
     * Statistically validated SheAlert sensitivity modes (Safe: 0.65, Standard: 0.50, Aggressive: 0.35) on held-out validation data.
     * Evaluated ROC curve, PR curve, and Youden's $J$ statistic ($J = \text{TPR} - \text{FPR}$).
     * On in-domain Fold 2 validation: Precision = 71.6%, Sensitivity (TPR) = 77.3%, F1-Score = 74.3%, PR-AUC = 0.7087, Mean Latency = 13.46 ms.
  4. **Android / Mobile Deployment Guide (`docs/ANDROID_INTEGRATION_GUIDE.md`):**
     * Production-ready Kotlin implementation including `SheAlertAudioClassifier.kt`, `AudioCascadeManager.kt`, and `LateFusionEngine.kt`.
     * Zero-copy direct byte buffer loading with XNNPACK CPU acceleration.
     * Hardware watchdog integration for fail-safe sensor-only fallback.
  5. **Automated Quality Assurance:**
     * Created `tests/test_simulation.py` and `tests/test_roc_analysis.py`.
     * Expanded project automated test suite to **61/61 passing pytest tests (100% pass rate)**.

---

## Log Entry: 2026-10-07 — Execution of Step 1B (End-to-End Fine-Tuning) & Standalone TFLite Export
* **Author:** Moaz Hassan Khan Manj (231168)
* **Module:** Module 4 (YAMNet Fine-Tuning & On-Device Deployment)
* **Proposal Requirements:** FR-4.4, LM-5
* **Components Delivered:**
  1. **Streaming Audio Pipeline & Resampling Optimization (`train_stage1_e2e.py`):**
     * Diagnosed prior crash: caching 22,352 audio clips into RAM consumed ~5.9 GB, exceeding available host memory (2.05 GB free) and freezing Windows swap.
     * Replaced in-memory cache with an on-the-fly streaming pipeline (`--stream`), capping runtime RAM footprint to **< 150 MB**.
     * Accelerated audio resampling by **45x** using `scipy.signal.resample_poly` with rational GCD down/up factors (~4.4 ms per file vs ~190 ms in `librosa.resample`).
     * Added `tf.clip_by_global_norm(grads, 1.0)` to eliminate catastrophic forgetting in YAMNet conv layers 13 & 14.
     * Implemented 2-epoch linear LR warmup + cosine decay to avoid shocking pretrained weights.
     * Implemented composite checkpointing ($0.6 \times \text{Macro F1} + 0.4 \times \text{Distress Recall}$) with automated restoration of best epoch weights.
  2. **Empirical Step 1B Benchmark Results (Fold 2 Anchor, 17,801 train / 4,442 val clips):**
     * **UrduSER Distress Recall:** **20.00% $\rightarrow$ 78.00% (+58.00%)** — massive adaptation to Urdu distress vocal tract prosody.
     * **UrduSpeech Distress Recall:** **56.45% $\rightarrow$ 70.43% (+13.98%)** — dramatic reduction in missed Urdu distress calls.
     * **AudioSet Scream Recall:** **65.84% $\rightarrow$ 96.27% (+30.43%)** — near-perfect detection of human screaming events.
     * **UrduSER Aggression Recall:** **22.00% $\rightarrow$ 26.00% (+4.00%)**.
     * **Normal Speech False Alarm:** **42.75% $\rightarrow$ 72.78% (+30.03%)** — expected tradeoff under safety-biased loss weighting ($w_{\text{Distress}} = 1.3$).
     * **Macro F1:** **46.72% $\rightarrow$ 44.67% (-2.06%)**.
     * Exported verification artifacts: `fine_tuned_head_best.keras`, `fine_tuned_yamnet_weights.npz`, `fine_tuning_summary.csv`, and `final_evaluation.json`.
  3. **Standalone End-to-End TFLite Export (`export_end_to_end_tflite.py`):**
     * Exported raw waveform input model $[48000] \rightarrow \text{YAMNet (layers 13/14 fine-tuned)} \rightarrow \text{Dual-Pool} \rightarrow \text{Safety Head} \rightarrow [3]$.
     * **FP16 Model Size:** **7.20 MB** (Budget: $\le 15.0\text{ MB}$ $\rightarrow$ **PASS**).
     * **CPU Inference Latency:** **14.97 ms** (Budget: $\le 50.0\text{ ms}$ $\rightarrow$ **PASS**).
     * **Numerical Parity:** Absolute difference against Keras = **0.00000000** (Threshold: $< 10^{-3}$ $\rightarrow$ **PASS**).
  4. **Automated Testing:** Maintained **50/50 passing automated pytest tests**.

---

## Log Entry: 2026-10-05 — Implementation of Module 3 (3-Tier Audio Cascade) & Module 5 (Late Fusion Engine)
* **Author:** Moaz Hassan Khan Manj (231168)
* **Modules:** Module 3 (Cascaded Audio Pipeline) & Module 5 (Context-Adaptive Late Fusion)
* **Proposal Requirements:** FR-3.0, FR-3.2, FR-3.3, FR-3.4, FR-3.5, FR-5.1, FR-5.2, FR-5.3, FR-5.4, FR-9.3, OB-5
* **Components Delivered:**
  1. **Module 3: 3-Tier Cascaded Acoustic Pipeline (`shealert_audio_pipeline/cascade/`):**
     * **FR-3.0 Spectral Noise Reduction (`noise_reduction.py`):** Fast STFT/ISTFT spectral subtraction with noise PSD estimation over lowest-energy frames and Wiener smoothing ($O(N \log N)$ per frame, latency ~7.6 ms).
     * **FR-3.2 Tier 1 WebRTC VAD (`tier1_vad.py`):** 30ms framed WebRTC voice activity detection coupled with an RMS silence floor threshold. Discards non-speech ambient audio immediately.
     * **FR-3.3 Tier 2 Lightweight DSP Filter (`tier2_rules.py`):** 2-of-3 voting rule filter combining RMS amplitude ($> 8,000$ in 16-bit scale), fundamental pitch ($f_0 > 300\text{ Hz}$ via fast FFT autocorrelation), and Zero-Crossing Rate ($\text{ZCR} > 0.3$). Discards standard conversational Urdu speech.
     * **FR-3.4 Audio Cascade Engine (`cascade_engine.py`):** Orchestrates early-exit flow (`tier1_discard`, `tier2_discard`, `tier3_triggered`), protecting phone battery by only triggering heavyweight YAMNet inference on confirmed anomalous acoustic events.
     * **FR-3.5 Microphone Interruption Watchdog (`mic_monitor.py`):** Monitors incoming audio stream and flags hardware disconnection/outage if audio is lost for $\ge 5.0\text{ s}$.
  2. **Module 5: Context-Adaptive Late Fusion Engine (`shealert_audio_pipeline/fusion/`):**
     * **FR-5.1 Late Fusion (`late_fusion.py`):** Unifies sensor threat score $s$ and acoustic threat score $a$ via $\text{Threat} = W_1 \cdot s + W_2 \cdot a$ with $W_1 + W_2 = 1.0$.
     * **FR-5.2 Dynamic Context Adaptation:** Adapts weights dynamically based on ambient noise level and user running state. Handles seamless fail-safe fallbacks: mic outage triggers sensor-only fallback ($W_1=1.0, W_2=0.0$), while sensor failure triggers audio-only fallback ($W_1=0.0, W_2=1.0$).
     * **FR-5.3 & FR-9.3 Sensitivity Modes:** Implemented Safe (0.65 threshold), Standard (0.50 threshold), and Aggressive (0.35 threshold) operating modes.
     * **FR-5.4 Personalization Feedback Loop:** Self-adjusts individual operating threshold based on user post-event verification feedback.
  3. **Automated Test Suites & Benchmarking:**
     * Created [`tests/test_cascade.py`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/tests/test_cascade.py) (12 tests) and [`tests/test_fusion.py`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/tests/test_fusion.py) (7 tests).
     * Expanded full test suite to **50/50 passing automated tests** in pytest.
     * Executed empirical benchmark [`analysis/benchmark_cascade.py`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/analysis/benchmark_cascade.py) across real dataset clips: confirmed 100% early discard of ambient noise and normal conversational speech at ~11 ms latency, saving $>90\%$ compute/battery.

---

## Log Entry: 2026-10-05 — Verification of Stage 1 Claims & Documentation Corrections
* **Author:** Moaz Hassan Khan Manj (231168)
* **Module:** System-Wide Audit & Stage 1 Verification
* **Scope & Context:** Comprehensive audit and verification of all Stage 1 claims against actual codebase parameters, frozen data splits, and model benchmarks.
* **Findings & Corrections Delivered:**
  1. **Quality Control (QC) Gate Calibration:**
     * Corrected minimum duration floor from 60 ms to actual **0.3 s** (`MIN_DURATION_SEC = 0.3` in `config.py:98`).
     * Corrected SNR threshold from 10 dB to actual **3.0 dB** (`MIN_SNR_DB = 3.0` in `config.py:100`).
     * Corrected clipping threshold from 0.99 to actual **0.999** (`CLIPPING_THRESHOLD = 0.999` in `config.py:104`).
     * Corrected clipping maximum fraction from 0.5% (0.005) to actual **0.1%** (`CLIPPING_MAX_FRACTION = 0.001` in `config.py:105`).
     * Removed the dynamic formula $\text{Peak} - 0.05 \cdot (\text{Peak} - \text{RMS})$ as it does not exist anywhere in code. Rewrote clipping rescue as a categorical dataset exemption (`CLIP_EXEMPT_DATASETS = ["semour", "urduser", "urdu_dataset_master", "audioset_scream"]` in `config.py:106`), which recovered exactly 688 clips (rejected clips: 1,692 total = 1,307 low SNR + 323 clipped + 62 too short).
  2. **Stage 1 Baseline Characterization:**
     * Updated all documentation to clarify that Stage 1 represents a **frozen YAMNet embedding baseline (2048-d dual-pooled) with an MLP head**.
     * Explicitly clarified that end-to-end fine-tuning (**Step 1B of STAGE1_YAMNET_PLAN.md**) has **not** been done.
     * Documented real reproduced metrics: 5-fold mean macro-F1 **75.38% (+/- 1.38%)** (original run: 75.91% +/- 1.93%), pooled OOF macro-F1 **75.40%**, pooled Distress recall **66.18%** (1,057 Distress predicted as Aggression, 1,471 as Normal), source-only baseline macro-F1 **46.69%**, speech-only pooled macro-F1 **73.94%**, and speech Normal false threat alarm rate of **19.82%** (980 Distress + 491 Aggression of 7,422).
     * Clarified that project acceptance criteria (Distress recall $\ge 85\%$, macro-F1 $\ge 82\%$) are **NOT yet met**.
  3. **Per-Source Performance Breakdown:**
     * Documented dataset-specific recall: Distress recall for `urduser`: **37.80%**, `urduspeech`: **46.56%**, `audioset_scream`: **92.65%**; Aggression recall for `urduspeech`: **51.51%**, `ravdess`: **44.79%**.
  4. **Leakage & Ablation Clarifications:**
     * Removed claims that low cross-fold variance proves zero leakage; clarified that zero speaker leakage is established by the group-overlap test (0 shared groups across folds in `splits.csv`).
     * Added single-fold ablation evaluation (Fold 2, 4,124 common test clips): all rows 77.90%, without recovered clips 76.73%, without suspect rows 76.87%, without both 77.57% (variations within fold-to-fold margin; no definitive conclusion drawn).
  5. **UrduSpeech Labeling Caveat:**
     * Documented that UrduSpeech labels are keyword-mapped from machine-generated emotion transcripts (221 of 1,207 Distress clips match only 'anxious', 83 of 1,059 Aggression match only 'threat', 43 match multiple classes), were not human-verified by listening, and do not represent explicit calls for help.
  6. **TFLite Model & Latency Benchmarks:**
     * Clarified that exported FP32 (2,167,112 bytes) and FP16 (1,085,516 bytes) models contain the classification head only (input: 2048-d vector).
     * Head-only latency is **0.0800 ms** (FP16). Full-path raw-waveform latency on laptop CPU is **45.6 to 75.2 ms** (dominated by YAMNet backbone inference; not measured on Android). Removed misleading "0.068 ms" full-path claim.
  7. **Testing Suite:**
     * Verified all **31 passing pytest tests** across the pipeline.

---

## Log Entry: 2026-10-02 — Stage 1 YAMNet 5-Fold Training, OOD Benchmark & TFLite Quantization
* **Author:** Moaz Hassan Khan Manj (231168)
* **Module:** Module 4 (YAMNet Transfer Learning & Evaluation)
* **Proposal Requirements:** FR-4.0, FR-4.4, LM-5
* **Execution & Results:**
  1. **Implementation Plan:** Created and executed [`docs/STAGE1_YAMNET_PLAN.md`](file:///f:/SheAlert-Women-Safety-System/docs/STAGE1_YAMNET_PLAN.md).
  2. **Model Architecture:** Built [`models/yamnet_classifier.py`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/models/yamnet_classifier.py) with regularized MLP head (Dense 256 -> BatchNorm -> Dropout 0.3 -> Dense 64 -> BatchNorm -> Dropout 0.2 -> Dense 3) and `EndToEndYAMNetClassifier` wrapper. Added tests in [`tests/test_yamnet.py`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/tests/test_yamnet.py) (3/3 passed).
  3. **Embedding Caching:** Ran [`cache_embeddings.py`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/cache_embeddings.py), extracting 2048-dim dual-pooled (mean+max) embeddings across all 22,368 training clips and 77 OOD clips into 100 MB of `.npz` binary archives (0 skipped).
  4. **5-Fold Cross-Validation (`train_stage1.py`):**
     * **Macro F1:** **75.91% (+/- 1.93%)** across 5 folds (Best Fold 2: **78.61%**).
     * **Distress Recall:** **67.96% (+/- 3.80%)** under cost-sensitive cross-entropy ($w_{\text{Distress}} = 1.2$).
     * **Aggression Recall:** **77.86% (+/- 3.38%)**.
     * **Normal Precision:** **77.27% (+/- 2.73%)**.
     * **Overall Accuracy:** **76.03% (+/- 1.87%)**.
     * Low cross-fold variance ($\sigma = 1.93\%$) empirically proves zero data leakage and stable generalization.
  5. **Out-of-Distribution Benchmark (`evaluate_ood.py`):** Evaluated best model on *RealWorld-Urdu* (77 clips) reaching 100% precision on Aggression and 79% recall on Normal (saved to `output/stage1_metrics/ood_evaluation.txt`).
  6. **On-Device TFLite Quantization (`export_tflite.py`):**
     * FP32 model size: 2.07 MB.
     * **FP16 quantized model size:** **1.03 MB (1,060 KB)**.
     * **CPU Inference Latency:** **0.068 ms per prediction** (over 2,900x faster than the 200 ms budget!).
  7. **Automated Test Suite:** Expanded to **31/31 passing tests** in pytest.

---

## Log Entry: 2026-10-02 — Side-by-Side Documentation Architecture Established
* **Author:** Moaz Hassan Khan Manj (231168)
* **Module:** System-Wide & Team Collaboration
* **Changes Delivered:**
  1. Established the central [`docs/`](file:///f:/SheAlert-Women-Safety-System/docs/) documentation repository.
  2. Created [`docs/ARCHITECTURE_OVERVIEW.md`](file:///f:/SheAlert-Women-Safety-System/docs/ARCHITECTURE_OVERVIEW.md) mapping end-to-end dataflow, module boundaries, and design principles.
  3. Created [`docs/MODULE_3_AUDIO_PIPELINE.md`](file:///f:/SheAlert-Women-Safety-System/docs/MODULE_3_AUDIO_PIPELINE.md) documenting the complete audio pipeline, mathematical formulation of the dynamic clipping filter, subsampling rationale, and 5-fold stratification.
  4. Created [`docs/PANEL_PRESENTATION_CHEATSHEET.md`](file:///f:/SheAlert-Women-Safety-System/docs/PANEL_PRESENTATION_CHEATSHEET.md) providing executive statistics, comparison matrices, and defensible answers to the top 10 panel questions.
  5. Established [`docs/CONTRIBUTING_AND_WORKFLOW.md`](file:///f:/SheAlert-Women-Safety-System/docs/CONTRIBUTING_AND_WORKFLOW.md) enforcing the team standard of keeping documentation synchronized with code on every Git push.
  6. Authored the root [`README.md`](file:///f:/SheAlert-Women-Safety-System/README.md).

---

## Log Entry: 2026-10-01 — Automated Pytest Test Suite Completion (28/28 Passed)
* **Author:** Moaz Hassan Khan Manj (231168)
* **Module:** Module 3 / Module 4 Audio Pipeline
* **Changes Delivered:**
  1. Built end-to-end automated pytest suite in `shealert_audio_pipeline/tests/`:
     * `test_config.py`: Verifies paths, directories, and 3-class taxonomy consistency.
     * `test_loaders.py`: Verifies loaders against real data directories.
     * `test_manifest.py`: Verifies relative path formatting, schema columns, NaN checks, group ID parsing, zero-leakage invariant across all 5 folds, representation of 9 datasets in each fold, and deterministic ordering.
     * `test_utils.py`: Verifies SNR calculation, dynamic clipping threshold, and corrupt audio fallback.
  2. **Result:** All 28 test suites execute and pass cleanly.

---

## Log Entry: 2026-10-01 — 5-Fold Stratified Group Split Optimization (Seed 11)
* **Author:** Moaz Hassan Khan Manj (231168)
* **Module:** Module 4 (YAMNet Cross-Validation Partitioning)
* **Problem:** Splitting 22,368 training audio clips into 5 folds while respecting speaker boundaries (zero group leakage), maintaining identical class balances, and ensuring all 9 training datasets appear in every fold is a multi-objective combinatorial challenge.
* **Solution Delivered:**
  1. Developed `shealert_audio_pipeline/analysis/find_split_seed.py` and `find_balanced_split.py`.
  2. Evaluated hundreds of random combinatorial seeds using greedy smallest-bin-first allocation, followed by local neighborhood search (moving and swapping boundary groups).
  3. Discovered optimal configuration (Seed 11):
     * Fold Sizes: $[4458, 4458, 4458, 4458, 4459]$ (Maximum size deviation: **$0.02\%$**).
     * Class Proportions: Identical across all 5 folds (Distress: $33.5\%$, Aggression: $29.6\%$, Normal: $36.9\%$).
     * Cross-Fold Group Leakage: **$0.00\%$ (Absolute Zero Leakage)**.
     * Dataset Diversity: Every fold contains clips from all 9 non-OOD datasets.
     * OOD Set: RealWorld-Urdu ($77$ clips) isolated for external domain shift evaluation.
  4. Exported frozen artifacts: `output/splits.csv` and `output/SPLIT_INFO.txt`.

---

## Log Entry: 2026-09-30 — Dynamic Clipping Rescue & 688 Distress Clips Restored
* **Author:** Moaz Hassan Khan Manj (231168)
* **Module:** Module 3 Pre-processing & Quality Control (QC)
* **Problem:** The original naive clipping check flagged samples reaching $\pm 0.99$. Because human screaming naturally exhibits extreme crest factors and acoustic energy that approaches ADC ceiling, hundreds of valid screams in *SEMOUR+* and *AudioSet Screaming* were being falsely rejected.
* **Solution Delivered:**
  1. Implemented dynamic relative clipping boundary in `utils.py`:
     $$\text{Boundary} = \text{Peak} - 0.05 \cdot (\text{Peak} - \text{RMS})$$
  2. Established ceiling: file is rejected only if $> 0.5\%$ (`CLIP_MAX_PERCENT = 0.005`) of total samples cross this boundary.
  3. Granted clipping exemption to certified distress scream datasets (`audioset_scream`, `semour`).
  4. **Impact:** Rescued **688 high-intensity distress screams** (SEMOUR: $+621$, AudioSet: $+50$, URDU-Dataset: $+15$, UrduSER: $+2$). Clean retained clips rose from $29,576$ to $30,264$.

---

## Log Entry: 2026-09-29 — Ambient Subsampling & Section 10 Normal Cap Compliance
* **Author:** Moaz Hassan Khan Manj (231168)
* **Module:** Module 4 Dataset Stratification
* **Problem:** Proposal Section 10 mandates that the Normal class must not exceed $40.0\%$ of the training dataset. With UrbanSound8K and ESC-50 included in full, Normal comprised $53.4\%$ of the data ($16,157$ clips).
* **Solution Delivered:**
  1. Implemented stratified ambient subsampling in `consolidate.py`.
  2. Preserved all vocal and dialogue clips ($21,568$ clips) across all 8 speech datasets.
  3. Subsampled UrbanSound8K ($640$ clips) and ESC-50 ($160$ clips) down to $800$ ambient clips.
  4. Generated `output/training_manifest.csv` ($22,368$ total clips):
     * Distress: $7,474$ ($33.41\%$)
     * Aggression: $6,633$ ($29.65\%$)
     * Normal: $8,261$ ($36.93\%$) $\rightarrow \mathbf{\le 40\%}$ **CAP SATISFIED**.

---

## Log Entry: 2026-09-25 — External Audio Corpora Consolidation & Unified Manifest
* **Author:** Moaz Hassan Khan Manj (231168)
* **Module:** Module 3 / Module 4 Audio Pipeline
* **Changes Delivered:**
  1. Unified 10 diverse public datasets (CREMA-D, RAVDESS, UrduSER, URDU-Dataset-master, RealWorld-Urdu, SEMOUR+, UrduSpeech, AudioSet Screaming, ESC-50, UrbanSound8K).
  2. Implemented dedicated loaders in `shealert_audio_pipeline/loaders/`.
  3. Formulated standardized 3-class target taxonomy: `Distress`, `Aggression`, `Normal`.
  4. Built QC filtering engine in `utils.py` (corrupt files, 60ms minimum duration, 10 dB SNR).
  5. Built `consolidate.py` generating `output/unified_manifest.csv` ($30,264$ clean clips) and `output/rejected_clips.csv` ($1,692$ rejected clips).
