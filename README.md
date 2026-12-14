# SheAlert: An Automatic Women Safety System Using Sensors, Audio, and Camera

[![Tests](https://img.shields.io/badge/pytest-82%20passed-brightgreen.svg)]()
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)]()
[![Platform](https://img.shields.io/badge/Platform-Android%20%7C%20Flutter-purple.svg)]()
[![Institution](https://img.shields.io/badge/Air%20University-Islamabad-red.svg)]()

> **Final Year Project (FYP) — BS Artificial Intelligence**  
> Department of Creative Technologies, Faculty of Computing & Artificial Intelligence  
> Air University, Islamabad, Pakistan  

---

## 📌 Executive Summary

Existing women safety applications suffer from a fundamental flaw: they require an active physical action—such as unlocking the screen, tapping an SOS button, or shaking the phone. In real-world violent encounters, victims often suffer from **tonic immobility (fear-induced paralysis)**, are physically restrained, or have their phone snatched immediately.

**SheAlert is a fully passive, on-device safety intelligence system.** It operates in the background on an Android device, fusing motion sensors (accelerometer & gyroscope) and acoustic signatures (microphone). When an abnormal pattern of physical resistance or acoustic distress is detected outside the user's home perimeter, SheAlert calculates a unified threat score via context-adaptive late fusion. If a threat is confirmed, the system initiates a two-stage cancellation window (10s silent + 10s audible siren, protected by a 4-digit Dead Man's Switch PIN, FR-6.3) before autonomously dispatching an emergency alert package (GPS coordinates, 5-second audio snippet, and optional camera snapshot) to pre-registered trusted contacts.

---

## 👥 Project Team & Module Ownership

| Team Member | Reg. No. | Role & Module Responsibilities |
|---|---|---|
| **Mahad Jokhio** | 231242 | **Motion & Sensor AI**: Module 1 (Sensor Acquisition & Normalization), Module 2 (Multiclass Motion LSTM, TFLite deployment, placement study). |
| **Moaz Hassan Khan Manj** | 231168 | **Audio AI & Fusion Logic**: Module 3 (Noise Cancellation & Cascaded VAD), Module 4 (Urdu Distress Audio Pipeline & Stage 1 Frozen YAMNet Classifier / Fine-Tuning Audit), Module 5 (Context-Adaptive Late Fusion). |
| **Hunain Ahmed** | 231156 | **System Intelligence & Validation**: Module 6 (Confirmation Window & Dead Man's Switch PIN), Module 7 (Camera Fail-Safe), Module 8 (Alert Package & FCM/SMS Dispatch), Module 9 (Flutter App & User Feedback). |

**Supervisory Committee:**
* **Dr. Samana Batool** (Supervisor, Assistant Professor)
* **Dr. Madiha Yousaf** (Co-Supervisor, Assistant Professor)
* **Ms. Maryam Aamir Ashraf** (Industrial Supervisor, Associate Data Scientist)

---

## 🏛 System Architecture Overview

```mermaid
flowchart TD
    subgraph GeoCheck ["Geofencing Layer (FR-3.6)"]
        OutsideHome["User Outside Home Geofence?"]
    end

    subgraph MotionStream ["Motion Modality (Mahad Jokhio)"]
        IMU["IMU: Accel + Gyro (50 Hz)"] --> M1["[M1] 2.0s Sliding Window\n(50% Overlap, Z-Score Norm)"]
        M1 --> M2["[M2] Multiclass LSTM (TFLite)\n(Fall-Collapse / Struggle-Resistance / Forced Movement / Normal)"]
        M2 --> SMotion["s = max non-Normal prob"]
    end

    subgraph AudioStream ["Acoustic Modality (Moaz Hassan)"]
        Mic["Microphone (16 kHz Mono)"] --> M3_0["[FR-3.0] Pre-processing &\nSpectral Noise Reduction"]
        M3_0 --> M3_Tier1["[FR-3.2] Tier 1: WebRTC VAD + RMS\n(Voice Activity Check)"]
        M3_Tier1 -- Voice Absent --> Sleep["Low-Power Idle"]
        M3_Tier1 -- Voice Present --> M3_Tier2["[FR-3.3] Tier 2: Rule-Based Filter\n(Pitch, Energy, Zero-Crossing)"]
        M3_Tier2 -- Normal Speech --> Drop["Discard Window"]
        M3_Tier2 -- 2 of 3 Anomalies Pass --> M4_Tier3["[FR-3.4 / M4] Tier 3: YAMNet (TFLite)\nStage 1 Distress Classifier (Frozen YAMNet + MLP Head)"]
        M4_Tier3 --> SAudio["a = audio confidence score"]
    end

    subgraph FusionEngine ["Late Fusion Engine (Moaz Hassan)"]
        SMotion --> M5["[M5] Context-Adaptive Late Fusion\nThreat = W1*s + W2*a\n(W1 + W2 = 1.0)"]
        SAudio --> M5
        M5 --> ThresholdCheck{"Threat >= Threshold?"}
    end

    subgraph ConfirmationUI ["Two-Stage Cancellation (Hunain Ahmed)"]
        ThresholdCheck -- Yes --> M6_1["[M6] Stage 1: 10s Silent Window\n(Discreet Cancel / Dead Man's Switch PIN)"]
        M6_1 -- Not Cancelled --> M6_2["[M6] Stage 2: 10s Audible Window\n(Beep + Strobe Flash)"]
    end

    subgraph AlertDispatch ["Dispatch & Relay (Hunain Ahmed)"]
        M6_2 -- Not Cancelled --> M7["[M7] Camera Check (2-3s MobileNet SSD)\n(Fail-Safe: SOS proceeds regardless)"]
        M7 --> M8["[M8] Emergency Dispatch\n(GPS + 5s Audio + Camera Snapshot)"]
        M8 --> FCM["Primary: Firebase Cloud Messaging\nFastAPI Backend"]
        M8 --> SMS["Fallback: Direct SMS Relay\n(Triggered if unacked after 60s)"]
    end

    OutsideHome -- Yes --> IMU
    OutsideHome -- Yes --> Mic
```

---

## 📂 Repository Directory Layout

```
SheAlert-Women-Safety-System/
├── README.md                          # Root project guide (this file)
├── SHEALERT_CONTEXT.md                # System specification & proposal requirements
├── docs/                              # Living side-by-side engineering documentation
│   ├── README.md                      # Documentation index portal
│   ├── ARCHITECTURE_OVERVIEW.md       # High-level architecture & design principles
│   ├── MODULE_3_AUDIO_PIPELINE.md     # In-depth audio pipeline & mathematical specs
│   ├── PANEL_PRESENTATION_CHEATSHEET.md # FYP panel defense guide with exact numbers
│   ├── CONTRIBUTING_AND_WORKFLOW.md   # Teammate collaboration & documentation standard
│   └── WORK_LOG.md                    # Chronological engineering work log
├── shealert_audio_pipeline/           # Module 3 & 4 Audio Machine Learning Pipeline
│   ├── config.py                      # Dataset paths, taxonomy, thresholds
│   ├── utils.py                       # Audio QC gate (SNR, dynamic clipping, corrupt handling)
│   ├── consolidate.py                 # Ingestion, QC filtering, manifest generation, 5-fold split
│   ├── cascade/                       # Module 3 3-Tier Cascaded Acoustic Pipeline (FR-3.0 - FR-3.5)
│   ├── fusion/                        # Module 5 Context-Adaptive Late Fusion Engine (FR-5.1 - FR-5.4)
│   ├── loaders/                       # Loaders for 10 acoustic datasets
│   ├── analysis/                      # Empirical benchmarks, seed search, and verification
│   ├── output/                        # Manifests, splits, and verification summaries
│   │   ├── unified_manifest.csv       # 30,264 clean clips post-QC
│   │   ├── training_manifest.csv      # 22,368 clips (ambient subsampled to <=40% Normal)
│   │   ├── splits.csv                 # 5-fold group-stratified splits (0 leakage)
│   │   ├── rejected_clips.csv         # 1,692 rejected clips with exact reasons
│   │   ├── SPLIT_INFO.txt             # Split verification and checksums
│   │   └── corpus_summary.txt         # Comprehensive dataset & fold distribution metrics
│   ├── tests/                         # Automated pytest test suites (189 tests as of 2026-12-09)
│   └── requirements.txt               # Audio pipeline Python dependencies
├── shealert_motion_pipeline/          # Motion data, features and models (motion_rf_v2 forest)
├── shealert_android/                  # Android app (Kotlin + Jetpack Compose), see its README.md
└── audio data set fyp/                # Local raw audio data directories
```

---

## 📊 Audio Pipeline Highlights (Current Completed Work)

* **Multi-Corpus Consolidation:** Unified 10 external datasets (SEMOUR+, UrbanSound8K, UrduSpeech, CREMA-D, ESC-50, UrduSER, AudioSet Screaming, RAVDESS, URDU-Dataset, RealWorld-Urdu) totaling **31,956 raw audio clips**.
* **Adaptive Quality Control (QC):** Built automated filtering in `utils.py` rejecting corrupted files, sub-0.3s fragments (minimum duration 0.3 s), low-SNR noise ($\text{SNR} < 3\text{ dB}$), and severe clipping ($>0.1\%$ samples $\ge 0.999$ full scale). Total 1,692 rejected clips (1,307 low_snr + 323 clipped + 62 too_short).
* **Clipping Exemption:** Applied dataset-level clipping exemption for high-energy vocal corpora (`semour`, `urduser`, `urdu_dataset_master`, `audioset_scream`) where `clip_frac` is recorded for every clip in both manifests, recovering **688 clips** that would otherwise be rejected.
* **Ambient Subsampling ($\le 40\%$ Normal Cap):** Subsampled ambient datasets down to 800 clips (UrbanSound8K: 640, ESC-50: 160), balancing the training manifest ($22,368$ clips) to **33.4% Distress, 29.6% Aggression, 36.9% Normal**.
* **Zero-Leakage 5-Fold Group Stratification:** Combinatorial optimization (Seed 11) partitioned clips into 5 balanced folds with **absolute zero group/speaker leakage across folds** (confirmed by group-overlap test: 0 shared groups) and all 9 datasets represented per fold.
* **Module 3 (3-Tier Audio Cascade):** Implemented Spectral Noise Reduction (FR-3.0), Tier 1 WebRTC VAD (FR-3.2), Tier 2 Lightweight DSP Filter (FR-3.3: RMS, Pitch, ZCR 2-of-3 voting), and Mic Interruption Watchdog (FR-3.5). Cascade audited on 1,306 real clips to establish evidence-based thresholds.
* **Module 5 (Context-Adaptive Late Fusion):** Implemented dynamic weighted fusion ($\text{Threat} = W_1 \cdot s + W_2 \cdot a$), noise and running state modulation, hardware fail-safe fallbacks, and user personalization feedback loop.
* **Stage 1 Technical Audit & Step 1B Status:** Rigorous re-evaluation and a fair 5-fold Kaggle T4 Step 1B rerun (`kaggle_step1b_retry/`, `result_kaggle/`) confirmed Step 1B fine-tuning (`66.96%` macro-F1) still trails frozen-feature Ridge (`73.31%` on seed 11) on matched-FAR and Urdu distress recall (`KEEP RIDGE`).
* **Isolated OOD Partition:** RealWorld-Urdu remains held out as an independent out-of-distribution benchmark. The corrected set contains 76 clips and no Distress labels.
* **Current verified ridge candidate & head benchmarks:** Verified Ridge achieves 73.30% pooled macro-F1 (73.55% accuracy, 6.18 MB FP16 TFLite, 100% real-clip FP16 class agreement). In `shealert_audio_pipeline/head_experiments.py`, calibrated ensemble **E2** (`R0 + M0`) reaches **75.05% pooled macro-F1** (48.16% recall @ 5% FAR). Full details are in `docs/CURRENT_MODEL_STATUS.md`.
* **Custom Urdu data (2026-12-05):** Trained on our own 1,238-clip / 72-speaker Urdu recordings on Kaggle. On the frozen custom test set (14 speakers, scored once), custom-only Ridge reaches **63.1% Macro-F1** [95% CI 55.9–69.8] vs **43.4%** for the public-data model; 50.2% in hard noise. Adding Whisper features to YAMNet lifts the clean test to **97.2%** [93.5–99.6] (part of that is recognising our scripted sentences; no clear gain on 76 real internet clips). The clip model alone is not usable for continuous listening (≤ 3% of distress caught at ≤ 1 false alarm/hour), but the stream-trained YAMNet + Whisper detectors (experiments 3–5) reach **62.5%** [50.3–73.6] with 0 false alarms in 2.67 h and **80.6%** [69.5–88.9] at 1.88 false alarms/hour on **simulated** streams (not phone-tested). Details and caveats: [docs/CUSTOM_URDU_PROGRESS_REPORT.md](docs/CUSTOM_URDU_PROGRESS_REPORT.md); a plain-language guide to the whole project: [docs/PROJECT_EXPLAINED.md](docs/PROJECT_EXPLAINED.md).
* **Android app (2026-12-14):** `shealert_android/` runs the experiment-5 audio judge and the motion forest on the phone, offline, with tiered fusion (a strong scream, or sound and struggle together, sends an SOS; one sign alone asks "Are you safe?" with a PIN countdown). It has emergency contacts, safe zones, SOS by SMS with location updates and a siren, statistics and a demo mode. Tested on an Android emulator; **not yet measured on a real phone**. Build and use: [shealert_android/README.md](shealert_android/README.md); results: [docs/FUSION_AND_PHONE_RESULTS.md](docs/FUSION_AND_PHONE_RESULTS.md).
* **Automated Verification:** 189 automated tests (`pytest`, as of 2026-12-09) cover QC filtering, cross-fold zero leakage, 3-tier cascade early-exits, context-adaptive late fusion, ROC optimization, Stage 1/2 pipeline guards, and verified ridge exports.

---

## 🛠 Quickstart: Running & Verifying the Pipeline

> **Canonical current model status:** [`docs/CURRENT_MODEL_STATUS.md`](docs/CURRENT_MODEL_STATUS.md)
> Historical reports may contain superseded full-clip, fine-tuned, or pre-deduplication values. Use the canonical status document for current claims.

### 1. Environment Setup
```bash
cd shealert_audio_pipeline
pip install -r requirements.txt
```

### 2. Run Automated Verification Tests
```bash
pytest tests/ -v
```
*(All 82 project tests should pass.)*

### 3. Generate or Inspect Manifests
```bash
python consolidate.py
```
This inspects all datasets, applies QC filtering, generates `output/unified_manifest.csv`, subsamples ambient sound, applies the balanced 5-fold split, and prints `corpus_summary.txt`.

---

## 📖 In-Depth Documentation Links

* [Stage 1 Comprehensive Validation Audit](file:///f:/SheAlert-Women-Safety-System/docs/STAGE_1_VALIDATION_AUDIT.md)
* [Architecture Overview](file:///f:/SheAlert-Women-Safety-System/docs/ARCHITECTURE_OVERVIEW.md)
* [Module 3 & 4 Audio Pipeline Specification](file:///f:/SheAlert-Women-Safety-System/docs/MODULE_3_AUDIO_PIPELINE.md)
* [FYP Panel Defense & Presentation Cheatsheet](file:///f:/SheAlert-Women-Safety-System/docs/PANEL_PRESENTATION_CHEATSHEET.md)
* [Android Integration Guide](file:///f:/SheAlert-Women-Safety-System/docs/ANDROID_INTEGRATION_GUIDE.md)
* [Team Collaboration & Workflow Guide](file:///f:/SheAlert-Women-Safety-System/docs/CONTRIBUTING_AND_WORKFLOW.md)
* [Engineering Work Log](file:///f:/SheAlert-Women-Safety-System/docs/WORK_LOG.md)
* [Custom Urdu Data Progress Report (Dec 2026)](docs/CUSTOM_URDU_PROGRESS_REPORT.md)
* [Project Explained: what it is, what we built, audit (Dec 2026)](docs/PROJECT_EXPLAINED.md)
* [Fusion study, phone audio design and Android app status (Dec 2026)](docs/FUSION_AND_PHONE_RESULTS.md)
* [Android app: build, emulator, use](shealert_android/README.md)

