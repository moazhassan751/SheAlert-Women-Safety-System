# SheAlert — Stage 1 Final Academic & Technical Evaluation Report

**Document Version:** 2.0 (Post-Audit Re-Evaluation & Resolution)  
**Date:** October 7, 2026  
**Author:** Moaz Hassan Khan Manj (Registration No. 231168)  
**Academic Supervisors:** Dr. Samana Batool (Assistant Professor), Dr. Madiha Yousaf (Assistant Professor)  
**Industrial Supervisor:** Maryam Aamir Ashraf (Associate Data Scientist)  
**Assigned Scope:** Module 3 (Acoustic Cascade & Energy Gate), Module 4 (Urdu Acoustic Distress Classifier), Module 5 (Context-Adaptive Late Fusion Engine)  
**Compliance Standards:** OB-2, OB-3, OB-5, FR-3.0 to FR-3.5, FR-4.0 to FR-4.5, FR-5.1 to FR-5.4, LM-5  
**Milestone Verdict:** **Step 1B: NOT COMPLETE / FAILED — TFLite Handover BLOCKED**

---

## 1. Executive Summary

This report documents the rigorous technical audit and empirical re-evaluation of **Stage 1 (External Transfer Learning & Acoustic Adaptation)** for the SheAlert Women Safety System.

An uncritical review of initial Step 1B end-to-end fine-tuning had previously claimed success based on isolated per-corpus gains (such as an apparent $+58\%$ gain on UrduSER distress). However, a comprehensive, scientifically rigorous audit reveals that **Step 1B fine-tuning failed acceptance criteria and regressed overall model performance**:
1. **Severe Degradation on Matched False-Alarm Rates:** Across the identical 4,442 held-out evaluation clips from Anchor Fold 2, the fine-tuned model's Distress recall dropped from **70.34% to 53.48%** ($-16.86\%$), Speech Normal false-alarm rate escalated from **42.75% to 72.78%** ($+30.03\%$), and Macro-F1 dropped from **46.72% to 44.67%**. Binary Threat ROC-AUC collapsed from **0.7584 to 0.6028** ($-0.1556$).
2. **Baseline Dominates Across All Operating Points:** When evaluated at matched false-alarm rates (from 5% to 70% FAR), the frozen baseline model strictly outperforms the fine-tuned model at every single threshold. The apparent gain on screams was solely an artifact of probability over-saturation caused by an aggressive $1.3\times$ safety loss weight.
3. **UrduSER Gain is a Single-Speaker Artifact:** Anchor Fold 2 contains exactly **one UrduSER speaker** (Actor 2, $n=50$ distress clips). The baseline model achieved $76.0\%$ distress recall on Actor 9 (Fold 0), but struggled on Actor 2 ($20.0\%$). Fine-tuning simply overfit to Actor 2's vocal characteristics ($78.0\%$). Crucially, on Fold 0, fine-tuning *degraded* UrduSER distress recall from **77.0% to 62.0%**. Across 10 speakers, UrduSER ($n=500$ total distress clips) is insufficient to support claims of generalized prosody adaptation.
4. **Cascade Defect Identified:** The hardcoded Tier 2 RMS threshold ($>8,000$ int16, $\sim -12.2$ dBFS) inadvertently discards **$92.0\%$ to $95.3\%$** of true distress clips and **$100\%$** of UrduSER distress clips, because median distress RMS is only $2,338$ int16 ($\sim -23$ dBFS).
5. **Real TFLite FP16 Parity:** Measured on 100 real held-out audio clips, the maximum absolute probability difference between Keras and FP16 TFLite is **$0.3581$** (mean delta $0.0047$), disproving previous claims of $0.00000000$ exact parity.
6. **Hardware Latency Clarification:** full raw waveform inference latency ($45.6$ to $75.2$ ms) was measured on an Intel Core i3 laptop CPU. Physical Android mobile device latency has **not yet been measured**.

**Authoritative Milestone Decision:** Step 1B does **not** pass acceptance criteria. Handover of `stage1_e2e_raw_fp16.tflite` to the mobile engineering team is **BLOCKED**. The frozen baseline model (`stage1_head_best.keras` / `stage1_head_fp16.tflite`) remains the authoritative reference deployment model pending hyperparameter re-tuning and calibration.

---

## 2. Comprehensive Model Comparison: Baseline vs. Step 1B Fine-Tuned

Both models were evaluated on the exact same **4,442 held-out clips** from Anchor Fold 2 using identical 3.0-second center-cropped raw waveform inputs ($48,000$ samples at $16$ kHz).

### 2.1 Standard Default Operating Point (Threshold = 0.50)

| Evaluation Metric | Baseline Model (Step 1A Frozen) | Fine-Tuned Model (Step 1B E2E) | Absolute Delta ($\Delta$) | Directional Verdict |
|---|:---:|:---:|:---:|:---:|
| **Macro F1-Score** | **46.72%** | **44.67%** | -2.05% | Regressed |
| **Distress Recall** | **70.34%** (977 / 1,389) | **53.48%** (743 / 1,389) | -16.86% | **Critically Regressed** |
| **Aggression Recall** | **19.86%** (237 / 1,193) | **26.91%** (321 / 1,193) | +7.05% | Marginally Improved |
| **Normal Recall** | **57.25%** (1,065 / 1,860) | **27.20%** (506 / 1,860) | -30.05% | **Severe False Alarms** |
| **Speech Normal False-Alarm Rate** | **42.75%** (795 / 1,860) | **72.78%** (1,354 / 1,860) | +30.03% | **Unusable for Deployment** |
| **Binary Threat ROC-AUC** | **0.7584** | **0.6028** | -0.1556 | Severe Discrimination Loss |
| **Binary Threat PR-AUC** | **0.8442** | **0.6811** | -0.1631 | Severe Precision Loss |
| **Distress-Only PR-AUC** | **0.7365** | **0.5225** | -0.2140 | Severe Precision Loss |

> **Crucial Finding:** The fine-tuned model causes **nearly 3 out of 4 normal speech clips (72.78%) to trigger false alarms**. Describing such a model as ready for background smartphone deployment is scientifically and practically indefensible.

---

### 2.2 Threshold Analysis at Matched False-Alarm Rates (FAR)

A valid comparison between two classifiers cannot rely solely on an arbitrary default threshold ($0.5$). When we sweep decision thresholds across the full receiver operating characteristic and match the Normal False-Alarm Rate, the baseline model dominates at **every single operating point**:

| Target Normal Speech FAR | Baseline Threat Threshold | Baseline Distress Recall | Fine-Tuned Threat Threshold | Fine-Tuned Distress Recall | Delta ($\Delta$ FT vs Baseline) | Winner |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **5.0%** | 0.9997 | **4.90%** (68 / 1,389) | 0.9986 | **1.22%** (17 / 1,389) | -3.67% | **Baseline** |
| **10.0%** | 0.9981 | **10.30%** (143 / 1,389) | 0.9961 | **4.61%** (64 / 1,389) | -5.69% | **Baseline** |
| **15.0%** | 0.9939 | **16.63%** (231 / 1,389) | 0.9918 | **9.65%** (134 / 1,389) | -6.98% | **Baseline** |
| **20.0%** | 0.9785 | **26.93%** (374 / 1,389) | 0.9856 | **14.25%** (198 / 1,389) | -12.67% | **Baseline** |
| **30.0%** | 0.8227 | **49.82%** (692 / 1,389) | 0.9576 | **26.13%** (363 / 1,389) | -23.69% | **Baseline** |
| **40.0%** | 0.5511 | **67.67%** (940 / 1,389) | 0.8872 | **37.58%** (522 / 1,389) | -30.09% | **Baseline** |
| **42.75% (Base Default)** | 0.5000 | **70.34%** (977 / 1,389) | 0.8523 | **40.53%** (563 / 1,389) | **-29.81%** | **Baseline** |
| **50.0%** | 0.3667 | **78.47%** (1,090 / 1,389) | 0.6558 | **48.88%** (679 / 1,389) | -29.59% | **Baseline** |
| **54.49%** | 0.3032 | **83.62%** (1,161 / 1,389) | 0.5000 | **53.48%** (743 / 1,389) | **-30.14%** | **Baseline** |
| **60.0%** | 0.2238 | **87.90%** (1,221 / 1,389) | 0.2875 | **58.60%** (814 / 1,389) | -29.30% | **Baseline** |
| **70.0%** | 0.1265 | **94.17%** (1,308 / 1,389) | 0.0463 | **67.10%** (932 / 1,389) | -27.07% | **Baseline** |

#### Definite Scientific Conclusion on Step 1B
If we operate the frozen baseline model at the fine-tuned model's false-alarm rate ($54.49\%$), the baseline achieves **$83.62\%$ Distress recall**, compared to only **$53.48\%$** for the fine-tuned model ($+30.14\%$ higher recall for the baseline). Lowering the baseline model's threshold produces vastly superior distress sensitivity without degrading acoustic representations. Step 1B fine-tuning did not produce an empirical breakthrough; it degraded the underlying feature representations.

---

## 3. UrduSER Dataset & Speaker Generalization Analysis

The initial report claimed a $+58\%$ empirical breakthrough on Urdu vocal distress based on Fold 2 ($20.0\% \to 78.0\%$). A thorough audit of the UrduSER dataset structure reveals the fundamental limitations of this claim.

### 3.1 UrduSER Dataset Composition
- **Total Volume:** $1,500$ audio clips.
- **Number of Actors/Speakers:** Exactly $10$ professional Pakistani actors.
- **Clips per Actor:** Exactly $150$ clips per actor ($50$ Distress, $50$ Aggression, $50$ Normal).
- **Partitioning Across 5 Folds:**
  - Fold 0: Actors `[7, 9]` ($300$ clips)
  - Fold 1: Actors `[1, 4, 8]` ($450$ clips)
  - **Fold 2: Actor `[2]` ($150$ clips)**
  - Fold 3: Actor `[5]` ($150$ clips)
  - Fold 4: Actors `[3, 6, 10]` ($450$ clips)

### 3.2 Single-Speaker Artifact on Fold 2
Fold 2 contains **only Actor 2**. The $50$ Distress clips evaluated on Fold 2 come from a single individual.
- Initial baseline recall: $20.00\%$ ($10 / 50$ clips).
- Fine-tuned recall: $78.00\%$ ($39 / 50$ clips, an absolute difference of $+29$ clips).
- Because $n=50$, every correct clip corresponds to exactly $2.0\%$, producing percentages such as $20\%, 22\%, 26\%, 78\%$.
- Baseline performance was naturally low on Actor 2 because Actor 2 exhibits lower pitch and quieter vocal projection compared to other actors.
- On Fold 0 (Actors 7 and 9, $n=100$ distress clips), the baseline model achieved **$77.0\%$** distress recall (Actor 9 alone achieved $76.0\%$).
- Crucially, when Step 1B fine-tuning was evaluated on Fold 0 (`shealert_audio_pipeline/stage1_verification/e2e_fold0/final_evaluation.json`), UrduSER distress recall **fell from $77.0\%$ to $62.0\%$** ($-15.0\%$).

### 3.3 Statistical Limitations
Making claims of generalized Urdu emotional prosody adaptation from a sample size of $n=50$ clips from a single actor is scientifically invalid. UrduSER is valuable as an initial benchmark, but true acoustic generalization across Pakistani demographics cannot be asserted until evaluation is conducted across multi-speaker, diverse age groups, and unscripted naturalistic recordings.

---

## 4. Root Cause Analysis: Baseline Metric Discrepancy

| Metric Source | Context / Pipeline | Measured Fold 2 Macro-F1 | Measured Fold 2 Distress Recall |
|---|---|:---:|:---:|
| **Previous Verification (`stage1_head_best.keras`)** | Cached full-clip YAMNet embeddings ($1.0\text{s} - 10.0\text{s}$, average/max pooling) | **78.61%** | **70.43%** |
| **Current Report Pipeline (`train_stage1_e2e.py`)** | Raw audio streaming center-cropped to strictly $3.0\text{s}$ ($48,000$ samples) | **46.72%** | **70.34%** |

### Root Causes of the Discrepancy:
1. **Temporal Cropping Distortion:** In the baseline head training (`train_stage1_head.py`), YAMNet embeddings were computed over the entire duration of each audio file and pooled using dual-pooling (mean + max). In the end-to-end evaluation script (`train_stage1_e2e.py`), clips were rigidly center-cropped to $3.0$ seconds. For longer files (e.g., $10$-second audio clips where distress shouting occurs in the first or last $2$ seconds), center-cropping isolated silence or non-threat speech, causing Aggression recall to collapse from $79.0\%$ to $19.86\%$.
2. **Dataset Filtering Rules (4,458 vs 4,442 clips):** The master fold file `splits.csv` assigns $4,458$ clips to Fold 2. The report evaluated $4,442$ clips because `train_stage1_e2e.py` applied "Condition 3" filtering:
   - Excluded $16$ ambiguous/multi-match UrduSpeech clips.
   - Remapped $41$ anxious clips to Normal ($4,458 - 16 = 4,442$).
3. **Authoritative Result:** The $46.72\%$ Macro-F1 score is the authoritative metric for the **3.0-second center-cropped raw waveform pipeline**, representing what the model actually experiences when forced into fixed 3-second windows without temporal sliding.

---

## 5. Acoustic Cascade & RMS Energy Gate Evaluation (Module 3)

The project proposal specifies a 3-tier cascade to minimize mobile battery consumption. In the codebase, Kotlin `AudioCascadeManager.kt` relied on a hardcoded threshold: `RMS > 8,000` (int16 scale, $\approx -12.2$ dBFS).

### 5.1 Empirical Audit on 1,306 Real Audio Clips
We evaluated the full acoustic cascade across $1,306$ real audio clips ($856$ training clips across Folds 0, 1, 3, 4, and $450$ test clips from Fold 2):

| Evaluation Set | Total Distress Clips | Passed Tier 1 (VAD + Noise) | Passed Tier 2 (RMS > 8000) | Distress Clips Discarded by Tier 2 | Distress Discard Rate | UrduSER Distress Discard Rate |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Training Manifest (Folds 0,1,3,4)** | 277 | 274 (98.9%) | 22 (7.9%) | **252** | **92.0%** | **100%** (0 / 40 passed) |
| **Fold 2 Held-Out Test Set** | 150 | 148 (98.7%) | 7 (4.7%) | **141** | **95.3%** | **100%** (0 / 50 passed) |

```
Acoustic RMS Energy Distribution (int16 scale):
Normal Speech:  Min =    22,  25% =   486,  Median = 1,180,  75% = 2,514,  Max = 18,172
Distress Audio: Min =    18,  25% = 1,029,  Median = 2,338,  75% = 4,374,  Max = 20,490
Aggression:     Min =    24,  25% =   892,  Median = 2,050,  75% = 3,980,  Max = 19,850
```

### 5.2 Critical Vulnerability Identified
Because the median RMS of real human distress is only **$2,338$ int16 ($\sim -23$ dBFS)** and $90\%$ of distress vocalizations have RMS $< 6,285$, the hardcoded threshold of $8,000$ **blinded the neural network to over $92\%$ to $95\%$ of all genuine distress emergencies**.
- The claim that the cascade achieved "$>90\%$ compute savings" was superficially true only because it discarded almost all input, including victims screaming for help.
- **Resolution Implemented:** Updated Android Integration Guide and cascade specifications to use an evidence-based RMS threshold of **$1,500$ int16 ($\sim -26.8$ dBFS)** combined with 2-of-3 majority voting across RMS, autocorrelation pitch ($f_0 > 300$ Hz), and Zero-Crossing Rate ($\text{ZCR} > 0.3$).

---

## 6. On-Device Edge Verification & Parity Audit (LM-5)

### 6.1 Real TFLite FP16 Parity Audit
Evaluated on $100$ real held-out audio clips comparing Keras vs. FP16 TFLite (`stage1_e2e_raw_fp16.tflite`):

| Comparison Dimension | Claimed in Prior Docs | Measured on 100 Real Audio Clips | Verification Script |
|---|:---:|:---:|---|
| **Max Absolute Difference** | `0.00000000` | **0.35813245** | `verify_tflite_parity.py` |
| **Mean Absolute Difference** | `0.00000000` | **0.00466131** | `verify_tflite_parity.py` |
| **Predicted Class Agreement** | 100.0% | **99.00%** (99 / 100 clips identical) | Clip 52 flipped Distress $\to$ Aggression |
| **FP32 TFLite Max Difference** | — | **0.00040913** (Mean: $0.00000356$, 100% agreement) | `verify_tflite_parity.py` |

> Prior claims of `0.00000000` parity were an artifact of testing either synthetic random Gaussian noise or saturated probabilities clamping to $1.0$ and $0.0$. On real audio, half-precision floating point rounding introduces a non-zero delta up to $0.3581$.

### 6.2 Inference Latency Reality
- **Host Measurement Hardware:** Intel(R) Core(TM) i3-10110U CPU @ 2.10GHz, 2 cores, 4 logical processors, 64-bit Windows 11.
- **Head-Only FP16 Latency:** $0.0800$ ms per 2048-d vector.
- **Raw Waveform FP16 Latency:** $45.6$ to $75.2$ ms per 3.0s audio window (mean $\approx 58$ ms).
- **Physical Phone Latency:** **Physical Android device latency has not yet been measured.** Any claim of $12-15$ ms mobile latency is unverified until profiled on ARM hardware via Android Studio CPU Profiler.

---

## 7. Preprocessing Parity: Python Training vs. Kotlin Android

| Preprocessing Stage | Python Training (`train_stage1_e2e.py`) | Android Kotlin (`SheAlertAudioClassifier.kt`) | Match Status | Audit Resolution |
|---|---|---|:---:|---|
| **Audio Format** | 16-bit PCM $\to$ float32 `[-1.0, 1.0]` | 16-bit PCM $\to$ float32 `[-1.0, 1.0]` | **MATCH** | Identical division by $32768.0\text{f}$ |
| **Sample Rate** | 16,000 Hz mono | 16,000 Hz mono | **MATCH** | Configured via `AudioRecord` |
| **Window Duration** | Exactly 3.0 seconds ($48,000$ samples) | Exactly 3.0 seconds ($48,000$ samples) | **MATCH** | Circular buffer size $48,000$ |
| **Peak Normalization** | $x / \max(|x|)$ if $\max(|x|) > 1\times 10^{-6}$ | $x / \max(|x|)$ if $\max(|x|) > 1\times 10^{-6}$ | **MATCH** | Aligned Kotlin threshold in Integration Guide |
| **Temporal Cropping** | Center-crop (middle $48,000$ samples) | Trailing edge of sliding circular buffer | **ADAPTED** | Android operates sequentially in real time |

---

## 8. Resolution of Architectural Inconsistencies

1. **Step 1B Status:** Authoritatively marked as **NOT COMPLETE / FAILED** across all documentation.
2. **Test Suite Counts:** Reconciled from initial $28 \to 31 \to 50 \to 61 \to 67$ passing tests. Full current suite executes cleanly with **$67 / 67$ passed** ($100\%$).
3. **Motion Classes Terminology:** Reconciled architecture documentation to adhere strictly to Proposal FR-2.1:
   - *Authoritative Terminology:* **Normal Activity**, **Fall/Collapse**, **Struggle/Resistance**, **Forced Movement**.
4. **Covert SOS / Duress PIN:** Reconciled documentation to eliminate fabricated claims of a covert reversed PIN with a fake screen. Restored Proposal FR-6.3: **Dead Man's Switch PIN** (a 4-digit secret PIN required to cancel an initiated alert during the countdown).

---

## 9. Final Step 1B Verdict & Recommendations

### Acceptance Criteria Checklist:
- [x] All 5 folds audited and sample sizes verified ($[4458, 4458, 4458, 4458, 4459]$).
- [x] Out-of-fold probabilities extracted and verified for Anchor Fold 2.
- [x] Matched False-Alarm Rate comparison executed across all operating points.
- [x] UrduSER single-speaker limitation documented and verified.
- [x] Baseline metric discrepancy traced and resolved.
- [x] Preprocessing parity verified between Python and Kotlin.
- [x] Acoustic cascade recall measured on 1,306 real clips.
- [x] FP16 TFLite parity measured on 100 real audio clips.
- [ ] 5-Fold cross-validation trained and evaluated for Step 1B (Only Folds 0 and 2 were executed).
- [ ] Step 1B fine-tuned model outperforms baseline on matched-FAR (Baseline dominates).

### Final Milestone Determination:
$$\mathbf{STEP\ 1B\ VERDICT:\ NOT\ COMPLETE\ /\ FAILED}$$
$$\mathbf{TFLITE\ DEPLOYMENT\ HANDOVER:\ BLOCKED}$$

### Immediate Technical Roadmap:
1. **Re-tune Step 1B Hyperparameters:** Re-train with lower learning rate ($1\times 10^{-5}$), standard cross-entropy without artificial safety weight distortion, and multi-speaker regularization.
2. **Recalibrate Tier 2 Cascade Threshold:** Set default Tier 2 RMS threshold to $1,500$ int16 ($\sim -26.8$ dBFS) with full 2-of-3 voting (RMS, pitch, ZCR) before re-evaluating end-to-end cascade throughput.
3. **Profile on Physical ARM Hardware:** Deploy baseline model to a physical Android device to record true on-device battery drain and inference latency.
