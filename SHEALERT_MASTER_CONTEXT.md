# SheAlert — Universal AI Master Context & Project Blueprint
> **Document Purpose:** Single-source-of-truth master context file for any AI assistant (Antigravity, Claude, ChatGPT, Cursor, Codex). This document contains the complete architectural specification, empirical findings, current codebase status (71/71 tests passing), delivered TFLite models, mobile handover code, exact remaining tasks, and the December 14 FYP 60% presentation roadmap.
>
> **Project Title:** SheAlert: An Automatic Women Safety System Using Sensors, Audio, and Camera  
> **Academic Institution:** Air University, Islamabad — Department of Creative Technologies (BS Artificial Intelligence)  
> **Target Date for 60% FYP Evaluation:** December 14, 2026  
> **Current Date / Status:** October 16, 2026 — Stage 1 Audio AI Complete & Audited; Mobile Handover Delivered; Stage 2 Audio Automation Verified; Motion Pipeline Architecture Finalized.

---

## Table of Contents
1. [Core Mission & System Overview](#1-core-mission--system-overview)
2. [Team Members, Roles & Module Ownership](#2-team-members-roles--module-ownership)
3. [End-to-End System Architecture](#3-end-to-end-system-architecture)
4. [Functional & Non-Functional Requirements Specification](#4-functional--non-functional-requirements-specification)
5. [Current Implementation State (What is 100% DONE & VERIFIED)](#5-current-implementation-state-what-is-100-done--verified)
6. [The Stage 1 Technical Audit & Empirical Findings (Critical AI Context)](#6-the-stage-1-technical-audit--empirical-findings-critical-ai-context)
7. [Motion Intelligence Subsystem (Modules 1 & 2 Strategy)](#7-motion-intelligence-subsystem-modules-1--2-strategy)
8. [Mobile & System Integration Subsystem (Modules 6 to 9)](#8-mobile--system-integration-subsystem-modules-6-to-9)
9. [Repository Map & File Directory](#9-repository-map--file-directory)
10. [Remaining Work Checklist (What is Left to Implement)](#10-remaining-work-checklist-what-is-left-to-implement)
11. [December 14 FYP 60% Presentation & Live Demo Blueprint](#11-december-14-fyp-60-presentation--live-demo-blueprint)
12. [Strict Engineering Rules & Guardrails for AI Assistants](#12-strict-engineering-rules--guardrails-for-ai-assistants)

---

## 1. Core Mission & System Overview

### The Problem
1. **The Fallacy of Manual Triggers:** Existing commercial women safety apps (e.g., bSafe, Life360) require unlocking the phone, opening an app, tapping a button, or shaking the device. Psychological and trauma literature proves that during violent physical assaults, victims frequently suffer from **tonic immobility** (involuntary neurobiological fear paralysis). Furthermore, assailants immediately pin the victim's wrists or snatch the device.
2. **The Linguistic & Cultural Gap:** Mainstream audio safety models (AudioSet) are trained on English sounds. No commercial safety system understands Pakistani Urdu distress prosody (*"Bachao"*, *"Madad karo"*, *"Choro mujhe"*).
3. **Battery & Hardware Constraints:** Running continuous deep learning on an Android phone drains $>15\%$ battery per hour. SheAlert solves this with an early-exit 3-tier cascade.

### The Solution
SheAlert is a **fully passive**, **on-device**, **multimodal** safety intelligence system running on Android. It operates autonomously in the background:
- Monitors **Motion** (50 Hz Accelerometer + Gyroscope via multiclass LSTM).
- Monitors **Audio** (16 kHz mono microphone via 3-tier cascade + YAMNet).
- Computes a live **Threat Score** using **Context-Adaptive Late Fusion**.
- If Threat $\ge$ Threshold, initiates a **Two-Stage Confirmation Window (10s silent + 10s audible siren)** protected by a **4-digit Dead Man's Switch PIN** (FR-6.3) to prevent attacker cancellation.
- If uncancelled, autonomously dispatches an **Emergency SOS** (GPS location + 5s ambient audio clip + optional camera snapshot) via Firebase Cloud Messaging (FCM) with direct cellular SMS fallback.
- **100% On-Device AI Inference:** Zero cloud dependency for threat detection (LM-5 compliance).

---

## 2. Team Members, Roles & Module Ownership

| Student | Registration No. | Role | Assigned Modules | Current Status |
|---|---|---|---|---|
| **Moaz Hassan Khan Manj** | **231168** | Audio Intelligence & Late Fusion Core | **Module 3, Module 4, Module 5** | Stage 1 100% Complete; TFLite & Handover Delivered; Stage 2 Automated |
| **Mahad Jokhio** | **231242** | Motion & Inertial Sensor AI | **Module 1, Module 2** | Architecture defined; UCI HAR + MobiAct pipeline to execute |
| **Hunain Ahmed** | **231156** | System Integration, App & Dispatch | **Module 6, Module 7, Module 8, Module 9** | Kotlin handover classes received; Flutter/Android UI & Backend in progress |

* **Academic Supervisors:** Dr. Samana Batool (Assistant Professor), Dr. Madiha Yousaf (Assistant Professor)
* **Industrial Supervisor:** Maryam Aamir Ashraf (Associate Data Scientist)

---

## 3. End-to-End System Architecture

```
                    [Outside Home Geofence? (FR-3.6)]
                                  │
          ┌───────────────────────┴───────────────────────────┐
          ▼                                                   ▼
[Motion Stream: Accel + Gyro (50 Hz)]           [Audio Stream: 16 kHz Mono Mic]
          │                                                   │
   [Module 1 (FR-1.2)]                                 [Module 3 (FR-3.0)]
   2.0s Window (100 samples)                           Spectral Subtraction & Wiener Filter
   50% Overlap (1.0s hop)                                     │
   Per-window Z-score norm                                    ▼
          │                                            [Module 3: 3-Tier Cascade]
          ▼                                            Tier 1: WebRTC VAD + Energy Gate (<1 ms)
   [Module 2 (FR-2.1)]                                        │ Voice detected
   Multiclass LSTM (TFLite)                            Tier 2: DSP Rule Filter (~1.2 ms)
   (Normal, Fall, Struggle, Forced)                            (RMS > 1500, Pitch > 300Hz, ZCR > 0.3)
          │                                                   │ 2 of 3 rules pass
          │ Motion Threat (s)                          Tier 3: YAMNet TFLite (13.06 ms)
          │ [0.0 - 1.0]                                (Distress, Aggression, Normal)
          │                                                   │ Audio Threat (a) [0.0 - 1.0]
          └─────────────────────────┬─────────────────────────┘
                                    ▼
                         [Module 5: Late Fusion Engine]
                         Threat = W1 * s + W2 * a  (W1 + W2 = 1.0)
                         Context-adaptive: Running / Traffic Noise / Fallbacks
                                    │
                                    │ Threat >= Threshold (e.g. 0.50)
                                    ▼
                         [Module 6: Confirmation Window]
                         Stage 1: 10s Silent Vibration (Cancel + 4-Digit PIN)
                                    │ Not cancelled
                         Stage 2: 10s Audible Siren & Screen Flash
                                    │ Not cancelled (Dead Man's Switch PIN)
                                    ▼
                         [Module 7: Camera Check (Optional, Fail-Safe)]
                         2-3s MobileNet SSD scan (Never delays or aborts SOS)
                                    │
                                    ▼
                         [Module 8: Autonomous SOS Dispatch]
                         Payload: GPS Coordinates + 5s Audio Clip + Sensor Threat
                         Primary: Firebase Cloud Messaging (FCM) via FastAPI
                         Fallback: Direct Cellular SMS via SmsManager (if no ACK in 60s)
```

---

## 4. Functional & Non-Functional Requirements Specification

### Module 1: Motion Sensor Pipeline (Mahad)
- **FR-1.1:** Continuous collection of 3-axis Accelerometer + 3-axis Gyroscope at **50 Hz** via Android `SensorManager`.
- **FR-1.2:** Sliding window segmentation: **2.0 s window** (100 samples), **50% overlap** (1.0 s hop, 50 samples).
- **FR-1.3:** Per-window z-score normalization using mean ($\mu$) and standard deviation ($\sigma$) pre-computed during training.
- **FR-1.4:** Pipeline latency below 20 ms per window.
- **FR-1.5:** Hardware watchdog: raises `isSensorAvailable = false` if IMU disconnects or stalls.

### Module 2: Motion Threat Classification (Mahad)
- **FR-2.1:** Supervised Multiclass LSTM with 4 target classes:
  - (a) *Normal Activity:* Walking, running, stairs, sitting, standing (from UCI HAR & MobiAct).
  - (b) *Fall/Collapse:* Forward fall, backward fall, sideward fall, collapse (from MobiAct & UniMiB SHAR).
  - (c) *Struggle/Resistance:* Wrist grab, forced pull, push/stumble (from custom volunteer recordings).
  - (d) *Forced Movement:* Walking under physical constraint (MobiAct dynamic ADL + custom).
- **FR-2.2:** Softmax output vector streamed to fusion engine; motion threat score $s = \max(\text{non-Normal probabilities})$.
- **FR-2.3:** Strict **subject-disjoint** train/validation/test splits (zero subject overlap).
- **FR-2.4:** On-device FP16 TFLite inference latency $< 30$ ms on mid-range Android CPU.
- **FR-2.5:** Sensor-only fallback mode ($W_1 = 1.0, W_2 = 0.0$) if microphone is interrupted.

### Module 3: Audio Pipeline & 3-Tier Cascade (Moaz) — [COMPLETED & VERIFIED]
- **FR-3.0:** Noise cancellation: Spectral subtraction + Wiener filter to suppress stationary background noise in $O(N \log N)$.
- **FR-3.1:** Android Foreground Service with `foregroundServiceType="microphone"` (Android 14+ compliant).
- **FR-3.2 (Tier 1):** WebRTC VAD + RMS energy floor. Discards silence and non-speech in $< 1.0$ ms.
- **FR-3.3 (Tier 2):** DSP Rule Filter: RMS amplitude $> 1,500$ int16 ($\approx -26.8$ dBFS), pitch $f_0 > 300$ Hz (autocorrelation), and Zero-Crossing Rate $\text{ZCR} > 0.3$. At least **2 of 3** must match.
- **FR-3.4 (Tier 3):** YAMNet neural inference triggered only if Tier 2 passes. Bypasses deep learning on $>90\%$ of windows to conserve battery.
- **FR-3.5:** Mic interruption detector: flags `isMicAvailable = false` if audio stream drops for $\ge 5$ consecutive seconds.
- **FR-3.6:** Home geofence check via `FusedLocationProviderClient`: pauses mic monitoring inside home radius.

### Module 4: Urdu Distress Dataset & YAMNet Classification (Moaz) — [STAGE 1 COMPLETED]
- **FR-4.0:** Integration of 10 external corpora: UrduSER, UrduSpeech, SEMOUR+, CREMA-D, RAVDESS, AudioSet Screams, ESC-50, UrbanSound8K, RealWorld-Urdu (OOD).
- **FR-4.1 / FR-4.2:** Ingestion of 800–1,000 custom Pakistani Urdu distress clips (*Bachao*, *Madad karo*, *Choro mujhe*).
- **FR-4.4 (Two-Stage Adaptation):**
  - *Stage 1 (Complete):* Unified multi-corpus training (22,291 clips, 5-fold CV, LayerNorm safety head).
  - *Stage 2 (Automated & Ready):* Fine-tuning on authentic Urdu field recordings with pitch/speed/noise augmentation.
- **FR-4.5:** On-device deployment in standalone FP16 TFLite format ($\le 15$ MB budget; achieved **8.46 MB**).

### Module 5: Context-Adaptive Late Fusion Engine (Moaz) — [COMPLETED & VERIFIED]
- **FR-5.1:** Late fusion formula: $\text{Threat} = W_1 \cdot s + W_2 \cdot a$, where $W_1 + W_2 = 1.0$.
- **FR-5.2:** Dynamic context adaptation:
  - *High Environmental Noise ($> 75$ dB):* $W_1 = 0.65$ (motion), $W_2 = 0.35$ (audio).
  - *Athletic Running / Jogging:* $W_1 = 0.35$ (motion suppressed), $W_2 = 0.65$ (audio).
  - *Sensor Hardware Failure (FR-1.5):* $W_1 = 0.0, W_2 = 1.0$ (`AUDIO_ONLY`).
  - *Mic Hardware Failure (FR-3.5):* $W_1 = 1.0, W_2 = 0.0$ (`SENSOR_ONLY`).
- **FR-5.3:** Threshold calibrated via ROC analysis on held-out validation data ($0.50$ default; $0.20$ for high sensitivity).

### Module 6: Two-Stage Confirmation Window (Hunain) — [KOTLIN READY]
- **FR-6.1 (Stage 1 - Silent):** 10-second countdown with discreet haptic vibration and low screen brightness.
- **FR-6.2 (Stage 2 - Audible):** 10-second countdown with loud siren tone and screen strobe flash.
- **FR-6.3 (Dead Man's Switch PIN):** User must enter a 4-digit PIN to cancel the alert during either stage. If an attacker snatches the phone, they cannot dismiss the countdown.

### Module 7: Camera Verification Subsystem (Hunain)
- **FR-7.1 / FR-7.4:** 2 to 3 second scan using MobileNet SSD after confirmation window expires.
- **FR-7.3 (Strict Fail-Safe):** If camera fails, is occluded, or inside a pocket/bag, **SOS proceeds immediately**. Camera never blocks or delays dispatch.

### Module 8: Autonomous SOS Dispatch & Backend (Hunain)
- **FR-8.1:** Emergency payload: GPS coordinates (Google Maps URL), 5-second audio snippet, threat telemetry, timestamp.
- **FR-8.2:** Primary dispatch via Firebase Cloud Messaging (FCM) through a Python FastAPI backend.
- **FR-8.3:** Automatic cellular SMS fallback via Android `SmsManager` if backend ACK is not received within 60 seconds.
- **FR-8.5:** Emergency contacts guard: at least 1 contact must be registered during onboarding.

### Module 9: Mobile UI & Incident Heatmap (Hunain)
- **FR-9.1:** Mandatory onboarding: contacts setup, OEM battery whitelist guide (MIUI, One UI, ColorOS), microphone permission.
- **FR-9.2:** Real-time Dashboard: live threat-score gauge, background service toggle, sensitivity mode.
- **FR-9.3:** Sensitivity profiles: *Safe* ($\text{thresh} = 0.65$), *Standard* ($\text{thresh} = 0.50$), *Aggressive* ($\text{thresh} = 0.20$).
- **FR-9.6:** Anonymous GPS-timestamped incident heatmap.

---

## 5. Current Implementation State (What is 100% DONE & VERIFIED)

The audio intelligence and fusion core (Modules 3, 4, 5) is completely implemented, benchmarked, audited, and packaged for Android:

```
[TEST SUITE STATUS]: 71 / 71 pytest unit & integration tests passing (100% pass rate)
```

### 1. Unified Dataset Consolidation & Ingestion
- Harvested 31,956 raw clips across 10 datasets.
- 30,264 clips retained post-QC (duration $\ge 0.3$s, $\text{SNR} \ge 3$ dB).
- 688 clips recovered via clipping exemption list (`CLIP_EXEMPT_DATASETS = ["semour", "urduser", "urdu_dataset_master", "audioset_scream"]`).
- Subsampled ambient audio to enforce Section 10 proposal cap: **Normal capped at 36.93%** ($\le 40\%$).
- Final training volume: **22,368 clips** (33.41% Distress, 29.65% Aggression, 36.93% Normal).

### 2. Group-Stratified 5-Fold Cross-Validation (Zero-Leakage Invariant)
- 786 speaker/actor groups partitioned into 5 folds using combinatorial bin-packing and local swap optimization:
  `Fold sizes: [4,458, 4,458, 4,458, 4,458, 4,459]` (0.02% variance).
- **Strict 0.0% speaker leakage** verified mathematically by `test_zero_group_leakage` across all folds.
- Production 5-fold evaluation metrics (pooled out-of-fold across 22,291 clips):
  - **Macro F1-Score:** **75.79% ($\pm 1.66\%$)**
  - **Overall Accuracy:** **75.97%**
  - **Distress Recall (Safety Gated $P \ge 0.20$):** **87.52%** (Exceeds proposal target $\ge 85\%$)
  - **Aggression Recall:** **76.04%**
  - **Normal Precision:** **75.77%**
  - **AudioSet Screams Recall:** **93.86%**

### 3. Production TFLite Binaries Delivered
Located in `shealert_audio_pipeline/android_handover/models/`:
- **`shealert_e2e_audio_fp16.tflite` (8.46 MB):**
  - Input: Raw PCM time-domain float32 `[48000]` ($16$ kHz mono, 3.0s window).
  - Graph: Raw Waveform $\to$ YAMNet backbone $\to$ Dual-Pooling (mean + max) $\to$ LayerNorm Safety Head $\to$ Softmax `[3]`.
  - Host CPU latency: **13.06 ms** (p95 = 14.21 ms).
  - Real-audio numerical parity vs Keras: **100.0% class prediction agreement**; mean absolute difference = **0.0064**.
- **`stage1_head_fp16.tflite` (2.30 MB):**
  - Input: 2048-d pre-computed embedding $\to$ Softmax `[3]`. Latency: **0.18 ms**.

### 4. Production Android Handover Package Delivered
Located in `shealert_audio_pipeline/android_handover/kotlin/`:
1. `SheAlertAudioClassifier.kt`: TFLite wrapper with 2-thread XNNPACK CPU acceleration.
2. `AudioCascadeManager.kt`: 3-tier cascade early-exit filter (WebRTC VAD + RMS $>1500$ + Pitch $>300$Hz + ZCR $>0.3$).
3. `LateFusionEngine.kt`: Dynamic context-adaptive late fusion ($W_1 \cdot s + W_2 \cdot a$).
4. `EmergencyConfirmationManager.kt`: 20s two-stage countdown (10s silent + 10s audible siren + 4-digit Dead Man's Switch PIN).
5. `SosPayloadBuilder.kt`: Formats Firebase JSON telemetry and SMS cellular fallback string.
6. `README_HANDOVER.md`: Integration guide for Android Studio.

### 5. Stage 2 Audio Automation Verified
- `stage2_ingest_and_qc.py`: Standardization to 16 kHz mono 16-bit PCM, duration $\ge 3$s, SNR $\ge 10$ dB, and multi-annotator Cohen's Kappa score ($\kappa \ge 0.80$).
- `train_stage2_urdu.py`: Domain adaptation fine-tuning loop with audio augmentations (pitch shift, time stretch, noise injection) and export to `stage2_final_fp16.tflite`. Verified with synthetic dry-run mode.

---

## 6. The Stage 1 Technical Audit & Empirical Findings (Critical AI Context)

During development, an independent scientific audit was performed to verify claims and resolve discrepancies. Any AI working on this repo must understand these resolutions:

1. **Step 1B End-to-End Fine-Tuning Failed & Was Rejected:**
   - Naive fine-tuning of the YAMNet backbone on Anchor Fold 2 collapsed representation quality.
   - Distress recall dropped from $70.34\%$ to $53.48\%$ ($-16.86\%$), and Speech Normal false alarms exploded from $42.75\%$ to $72.78\%$ ($+30.03\%$).
   - Across all matched False-Alarm Rates ($5\%$ to $70\%$), the frozen baseline strictly dominated the fine-tuned model.
   - *Verdict:* Step 1B was rejected. The production model uses frozen YAMNet features with an optimized LayerNorm classification head. Backbone fine-tuning is strictly reserved for Stage 2 when authentic Pakistani Urdu field audio arrives.
2. **UrduSER Improvement was a Single-Speaker Artifact:**
   - Prior claims of $+58\%$ UrduSER distress improvement were traced to Fold 2 containing only Actor 2 ($n=50$ distress clips), where baseline recall was $20\%$ due to low-pitch dialogue. Fine-tuning merely overfit to Actor 2 while degrading Fold 0 UrduSER recall from $77\%$ to $62\%$.
3. **Tier 2 Acoustic Cascade Threshold Recalibration:**
   - The initial proposal draft specified a hardcoded RMS threshold of $> 8,000$ int16 ($\approx -12.2$ dBFS).
   - Real-audio empirical evaluation across 1,306 clips proved that this discarded $92.0\%$ to $95.3\%$ of true distress audio and $100\%$ of UrduSER distress audio (median distress RMS is $2,338$ int16).
   - Recalibrated to evidence-based threshold: **$\text{RMS} > 1,500$ int16** ($\approx -26.8$ dBFS) with 2-of-3 voting (RMS, pitch $>300$Hz, $\text{ZCR} > 0.3$).
4. **Proposal Terminology Corrected:**
   - Dead Man's Switch PIN (FR-6.3) is an emergency cancellation 4-digit PIN (reject any mention of covert reverse PINs).
   - Motion classes reconciled to FR-2.1: *Normal Activity, Fall/Collapse, Struggle/Resistance, Forced Movement*.

---

## 7. Motion Intelligence Subsystem (Modules 1 & 2 Strategy)

### The Sensor Channels Resolution
A key design question was handling accelerometer vs gyroscope across datasets:
- **UCI HAR:** Recorded on Samsung Galaxy S II at **50 Hz** with **BOTH 3-axis Accelerometer + 3-axis Gyroscope** (6 channels: `ax, ay, az, gx, gy, gz`).
- **MobiAct (v2):** Recorded on Samsung Galaxy S3 with **BOTH 3-axis Accelerometer + 3-axis Gyroscope** (6 channels: `ax, ay, az, gx, gy, gz`).
- **Custom Volunteer Recordings:** Recorded via Android at **50 Hz** with **BOTH 3-axis Accelerometer + 3-axis Gyroscope**.
- **UniMiB SHAR:** Contains only 3-axis Accelerometer (no gyroscope).

**Engineering Decision:**
- The primary SheAlert motion pipeline operates on **6 channels at 50 Hz (`[ax, ay, az, gx, gy, gz]`)**.
- UCI HAR provides Normal activities (walking, running, stairs, sitting, standing).
- MobiAct provides Falls (4 types across 66 subjects) and dynamic ADLs.
- Custom recordings provide Struggle/Resistance and Forced Movement.
- UniMiB SHAR can be excluded from the 6-channel pipeline, OR padded with zero gyroscope readings for an ablation study in the thesis.

### Motion Pipeline Implementation Spec
1. **Input Tensor:** Shape `[1, 100, 6]` (batch = 1, timesteps = 100 [2.0s at 50 Hz], features = 6).
2. **Preprocessing:** Per-channel z-score normalization: $\hat{x} = \frac{x - \mu}{\sigma}$ using training set statistics.
3. **Model Architecture:**
   - 2-layer Bidirectional LSTM (e.g., 64 units per layer) or standard LSTM (128 units).
   - Dropout ($0.3$) + Dense Layer + Softmax output `[4]` (Normal, Fall, Struggle, Forced).
4. **TFLite Conversion:** FP16 quantization $\to$ `shealert_motion_fp16.tflite` (target size $< 500$ KB, latency $< 5$ ms).
5. **Android Integration:** Kotlin service listening to `Sensor.TYPE_ACCELEROMETER` and `Sensor.TYPE_GYROSCOPE` at `SENSOR_DELAY_GAME` (50 Hz), buffering 100 samples with 50-sample hop.

---

## 8. Mobile & System Integration Subsystem (Modules 6 to 9)

### Android App Architecture (Kotlin / Flutter)
- **Foreground Service:** Runs continuously with persistent notification (`SheAlert is actively monitoring your safety`). Keeps CPU wake lock for sensors and mic outside home geofence.
- **Audio Loop:** 16 kHz mono `AudioRecord` buffer $\to$ `AudioCascadeManager.kt` $\to$ `SheAlertAudioClassifier.kt` $\to$ Audio Threat $a \in [0, 1]$.
- **Motion Loop:** 50 Hz `SensorEventListener` buffer $\to$ `shealert_motion_fp16.tflite` $\to$ Motion Threat $s \in [0, 1]$.
- **Fusion Execution:** `LateFusionEngine.kt` computes $\text{Threat} = W_1 \cdot s + W_2 \cdot a$.
- **Countdown Trigger:** If $\text{Threat} \ge 0.50$, invokes `EmergencyConfirmationManager.kt`:
  - 0–10s: Stage 1 silent vibration.
  - 10–20s: Stage 2 audible siren + flashlight strobe.
  - Cancel requires 4-digit PIN.
- **Dispatch Execution:** If timer expires, triggers `SosPayloadBuilder.kt`:
  - Calls `FusedLocationProviderClient` for latest latitude/longitude.
  - Sends HTTP POST JSON alert to FastAPI backend (`/api/v1/sos`).
  - Starts 60-second ACK timer. If backend does not ACK within 60s, executes `SmsManager.sendTextMessage()` with GPS Google Maps link to registered contacts.

---

## 9. Repository Map & File Directory

```
SheAlert-Women-Safety-System/
├── SHEALERT_MASTER_CONTEXT.md          <-- THIS MASTER FILE (Universal Context)
├── SHEALERT_CONTEXT.md                 <-- Original proposal specification
├── README.md                           <-- High-level project README
├── docs/
│   ├── WORK_LOG.md                     <-- Chronological engineering changelog
│   ├── STAGE_1_VALIDATION_AUDIT.md     <-- Authoritative Step 1B audit & resolutions
│   ├── STAGE1_FINAL_REPORT.md          <-- Academic Stage 1 evaluation report
│   ├── ANDROID_INTEGRATION_GUIDE.md    <-- Android integration blueprint
│   ├── PANEL_PRESENTATION_CHEATSHEET.md <-- Fast viva defense Q&A & statistics
│   ├── FYP_VIVA_DEFENSE_SLIDES_OUTLINE.md <-- 15-slide presentation script
│   ├── MODULE_3_AUDIO_PIPELINE.md      <-- Deep acoustic cascade specification
│   └── STAGE2_FIELD_COLLECTION_PROTOCOL.md <-- Custom Urdu recording protocol
├── shealert_audio_pipeline/
│   ├── config.py                       <-- Master paths, thresholds, and hyperparameters
│   ├── utils.py                        <-- Audio QC gate, SNR, and clipping calculator
│   ├── consolidate.py                  <-- Multi-corpus harvester and 5-fold partitioner
│   ├── train_stage1.py                 <-- Stage 1 training script
│   ├── run_5fold_cv.py                 <-- 5-fold cross-validation runner
│   ├── simulate_pipeline.py            <-- Multi-modal end-to-end crisis simulator
│   ├── stage2_ingest_and_qc.py         <-- Stage 2 field recording QC & Cohen's Kappa
│   ├── train_stage2_urdu.py            <-- Stage 2 domain adaptation fine-tuner
│   ├── export_shealert_e2e.py          <-- Production E2E TFLite exporter
│   ├── cascade/                        <-- Noise reduction, VAD, and DSP rules
│   ├── fusion/                         <-- Context-adaptive late fusion engine
│   ├── loaders/                        <-- 10 dataset parsers
│   ├── models/                         <-- YAMNet backbone & classification heads
│   ├── tests/                          <-- 71/71 passing pytest test suites
│   └── android_handover/               <-- Delivered mobile integration package
│       ├── README_HANDOVER.md
│       ├── models/
│       │   ├── shealert_e2e_audio_fp16.tflite (8.46 MB, E2E Raw Waveform)
│       │   └── stage1_head_fp16.tflite (2.30 MB, Head-only)
│       └── kotlin/
│           ├── SheAlertAudioClassifier.kt
│           ├── AudioCascadeManager.kt
│           ├── LateFusionEngine.kt
│           ├── EmergencyConfirmationManager.kt
│           └── SosPayloadBuilder.kt
```

---

## 10. Remaining Work Checklist (What is Left to Implement)

### A. Motion Pipeline (Mahad — Modules 1 & 2)
- [ ] Build dataset ingestion script for **UCI HAR** (Normal ADL) and **MobiAct** (Falls + Dynamic ADL).
- [ ] Implement 50 Hz, 2.0s sliding window (100 samples, 50% overlap) and z-score normalization.
- [ ] Build and train supervised Multiclass LSTM (4 classes, subject-disjoint 5-fold CV).
- [ ] Convert model to `shealert_motion_fp16.tflite`.
- [ ] Implement Android `SensorEventListener` service streaming 50 Hz IMU data into the TFLite model.
- [ ] Collect 15–20 volunteer struggle recordings using Physics Toolbox / Android recorder app and fine-tune.

### B. Mobile Application & Backend (Hunain — Modules 6, 7, 8, 9)
- [ ] Import `android_handover/` Kotlin files and `shealert_e2e_audio_fp16.tflite` into Android Studio / Flutter project.
- [ ] Implement Background Foreground Service linking audio mic buffer and motion IMU stream.
- [ ] Build Dashboard UI: Live Threat-Score Gauge, Sensitivity toggle (Safe / Standard / Aggressive), Monitoring switch.
- [ ] Build Emergency Contacts Manager UI (local SQLite / Room database).
- [ ] Implement Two-Stage Confirmation Screen with 4-digit Dead Man's Switch PIN dialog.
- [ ] Wire `FusedLocationProviderClient` for GPS location and `SmsManager` for direct SMS cellular dispatch.
- [ ] Create lightweight FastAPI backend (`POST /api/v1/sos`) and test Firebase Cloud Messaging (FCM).

### C. Audio Pipeline (Moaz — Modules 3, 4, 5)
- [ ] Support Hunain in testing real-time microphone streaming with `AudioCascadeManager.kt` on physical Android hardware.
- [ ] Coordinate collection of authentic Pakistani Urdu field distress clips per `docs/STAGE2_FIELD_COLLECTION_PROTOCOL.md`.
- [ ] Run `python stage2_ingest_and_qc.py` to validate recordings and Cohen's Kappa score ($\kappa \ge 0.80$).
- [ ] Run `python train_stage2_urdu.py` to produce final Stage 2 model (`stage2_final_fp16.tflite`).

---

## 11. December 14 FYP 60% Presentation & Live Demo Blueprint

### What Constitutes 60% Implementation for the Panel:
1. **SRS Document:** Finalized with all use cases, sequence diagrams, and requirements (FR-1.1 to FR-9.6).
2. **Audio Intelligence:** Stage 1 TFLite model running on Android; 3-tier cascade verified.
3. **Motion Intelligence:** Multiclass LSTM trained on public data (UCI HAR + MobiAct), converted to TFLite, running on Android `SensorManager`.
4. **Late Fusion:** Running in Kotlin ($W_1 \cdot s + W_2 \cdot a$), dynamically reacting to sensor and audio inputs.
5. **Two-Stage Confirmation Window:** Functional UI countdown (10s silent + 10s audible) with 4-digit PIN cancellation.
6. **SOS Dispatch:** GPS coordinate retrieval and direct SMS message delivered to a phone.

### The 3-Minute Live Viva Demo Script:
1. **Step 1 (Monitoring):** Show the app running on a physical Android device in background mode with persistent notification. The live threat score gauge is sitting near zero.
2. **Step 2 (Motion Trigger):** Drop or shake the phone (simulating a fall or struggle). The motion threat gauge spikes ($s \approx 0.85$).
3. **Step 3 (Audio Trigger):** Shout *"Bachao!"* or play an authentic distress scream. The audio threat gauge spikes ($a \approx 0.90$).
4. **Step 4 (Fusion & Countdown):** Fused threat crosses threshold ($0.50$). The app launches the **Stage 1 (Silent Countdown)** screen with soft haptic vibrations.
5. **Step 5 (Dead Man's Switch PIN Defense):** Demonstrate tapping 'Cancel'. The app prompts for the 4-digit PIN. Explain to the panel: *"If an attacker snatches the phone, they cannot dismiss the alert without the secret PIN."*
6. **Step 6 (Dispatch):** Allow countdown to expire into Stage 2 (audible siren) and finish. An SMS notification containing exact GPS coordinates (Google Maps link) immediately appears on a supervisor's or teammate's phone.

---

## 12. Strict Engineering Rules & Guardrails for AI Assistants

When assisting on this codebase, any AI must adhere strictly to these rules:

1. **Never Re-introduce Step 1B Fine-Tuning:** The frozen YAMNet dual-pooling backbone with LayerNorm head (`shealert_e2e_audio_fp16.tflite`) is the authoritative Stage 1 model. Never replace it with broken end-to-end fine-tuned weights.
2. **Preserve Zero-Leakage Group Stratification:** Never use naive random cross-validation. All splits must enforce strict zero speaker/subject overlap.
3. **Preserve Automated Test Coverage:** Always ensure `pytest` runs and passes **71/71 tests**. Never commit changes that break existing invariants.
4. **Mobile Resource Budget (LM-5):** Total model size must remain strictly under $15.0$ MB (current is $8.46$ MB). Inference latency on CPU must remain $< 50$ ms (current is $13.06$ ms).
5. **Tier 2 Cascade Threshold:** The Tier 2 RMS threshold is **$\text{RMS} > 1,500$ int16** ($\approx -26.8$ dBFS). Do NOT revert to the obsolete $8,000$ value.
6. **Audio Input Format:** Standard across all modules is **16 kHz mono float32** normalized to `[-1.0, 1.0]`, window length **3.0 seconds** (48,000 samples).
7. **Motion Input Format:** Standard across all modules is **50 Hz 6-channel IMU (`[ax, ay, az, gx, gy, gz]`)**, window length **2.0 seconds** (100 samples), 50% overlap.
8. **Documentation Integrity:** Whenever modifying architecture, thresholds, or code, update [`docs/WORK_LOG.md`](file:///f:/SheAlert-Women-Safety-System/docs/WORK_LOG.md) side-by-side per team collaboration protocol.
