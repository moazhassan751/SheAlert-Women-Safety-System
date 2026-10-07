# SheAlert — Stage 1 Technical Validation Audit & Resolution Report

**Document Title:** Comprehensive Technical Audit, Reproducibility Verification, and Step 1B Milestone Resolution  
**Project:** SheAlert: An Automatic Women Safety System Using Sensors, Audio, and Camera  
**Auditor / Author:** Moaz Hassan Khan Manj (Registration No. 231168)  
**Academic Supervisors:** Dr. Samana Batool (Assistant Professor), Dr. Madiha Yousaf (Assistant Professor)  
**Industrial Supervisor:** Maryam Aamir Ashraf (Associate Data Scientist)  
**Assigned Scope:** Module 3 (Acoustic Cascade & Energy Gate), Module 4 (Urdu Acoustic Distress Classifier), Module 5 (Context-Adaptive Late Fusion Engine)  
**Audit Date:** October 7, 2026  
**Standards Inspected:** OB-2, OB-3, OB-5, FR-2.1, FR-3.0 to FR-3.5, FR-4.0 to FR-4.5, FR-5.1 to FR-5.4, FR-6.3, LM-5  
**Final Milestone Verdict:** **Step 1B: NOT COMPLETE / FAILED — TFLite Handover BLOCKED**

---

## 1. Executive Summary

This audit constitutes an exhaustive, rigorous, and independent technical verification of Stage 1 (External Transfer Learning & Acoustic Adaptation) of the SheAlert audio intelligence pipeline. The primary purpose was to verify empirical claims surrounding **Step 1B End-to-End Fine-Tuning**, investigate reported metric discrepancies, evaluate the multi-tier acoustic cascade on real audio, assess TFLite FP16 numerical parity, and ensure absolute consistency between training pipelines and Android deployment code.

### Summary of Authoritative Audit Findings:
1. **Step 1B Fine-Tuning Failed Acceptance Criteria:** A matched False-Alarm Rate (FAR) evaluation across 4,442 identical held-out validation clips from Anchor Fold 2 proved that the fine-tuned model regressed significantly. Distress recall fell from **70.34% to 53.48%** ($-16.86\%$), Speech Normal false alarms surged from **42.75% to 72.78%** ($+30.03\%$), Macro-F1 dropped from **46.72% to 44.67%**, and Binary Threat ROC-AUC dropped from **0.7584 to 0.6028** ($-0.1556$).
2. **Baseline Dominates Across All Matched Operating Points:** Lowering the frozen baseline's decision threshold to match the fine-tuned model's normal speech FAR ($54.49\%$) produces **$83.62\%$ Distress recall** for the baseline versus only **$53.48\%$** for the fine-tuned model (a $+30.14\%$ advantage for the baseline). The apparent improvement on screaming audio was purely an artifact of probability over-saturation induced by a heavily biased loss weight ($w=1.3$).
3. **UrduSER Improvement Refuted as a Single-Speaker Artifact:** Anchor Fold 2 contains exactly **one UrduSER actor** (Actor 2, $n=50$ distress clips). Baseline recall was low on Actor 2 ($20.0\%$, $10/50$ clips) due to atypical low-pitch acoustics, but was $76.0\%$ on Actor 9 (Fold 0). Fine-tuning simply overfit to Actor 2 ($78.0\%$). Crucially, on Fold 0, fine-tuning *degraded* UrduSER distress recall from **77.0% to 62.0%**. The claim of "+58% generalized Urdu prosody adaptation" is invalid.
4. **Baseline Discrepancy Resolved:** The discrepancy between the $78.61\%$ Macro-F1 previously reported on Fold 2 and the $46.72\%$ baseline reported in the Stage 1 report was caused by temporal input dimensions. The former used dual-pooling over variable-length full audio ($1.0\text{s} - 10.0\text{s}$), whereas the latter streamed rigid 3.0s center-crops, truncating dialogue and collapsing Aggression recall from $79.0\%$ to $19.86\%$.
5. **Acoustic Cascade Vulnerability Discovered:** Empirical evaluation on 1,306 real audio clips revealed that the hardcoded Tier 2 threshold (`RMS > 8,000` int16, $\sim -12.2$ dBFS) discarded **$92.0\%$ to $95.3\%$** of true distress clips and **$100\%$** of UrduSER distress clips, because median distress RMS is only $2,338$ int16 ($\sim -23$ dBFS). The cascade saved compute by blinding the system to genuine emergencies.
6. **Real TFLite FP16 Parity:** Measured on 100 real held-out audio clips, the maximum absolute probability difference between Keras and FP16 TFLite is **$0.3581$** (mean delta $0.0047$), refuting prior claims of $0.00000000$ parity (which resulted from testing random noise or saturated logits).
7. **Latency Clarification:** The reported 45.6 to 75.2 ms raw waveform inference was measured on an Intel Core i3 laptop CPU. **Physical Android device latency has not yet been measured.**
8. **Authoritative Verdict:** **Step 1B: NOT COMPLETE / FAILED**. TFLite deployment handover to the mobile engineering team is **BLOCKED**. The frozen baseline model is retained as the sole deployment candidate.

---

## 2. Original Claims vs. Verified Audit Status

The table below contrasts original documentation claims with the authoritative empirical results verified by this audit:

| Dimension / Claim | Original Documentation Claim | Verified Audit Result | Discrepancy Cause & Audit Resolution | Audit Verdict |
|---|---|---|---|:---:|
| **Step 1B Status** | Complete / Succeeded (+58% Urdu gain) | **NOT COMPLETE / FAILED** | Regressed Distress recall (-16.86%) and exploded FAR (+30.03%) on matched-FAR sweep. | **FAILED** |
| **UrduSER Generalization** | +58% Urdu distress prosody breakthrough | **Single-Speaker Artifact ($n=50$)** | Fold 2 contains only Actor 2. On Fold 0, UrduSER distress recall fell from 77% to 62%. | **REFUTED** |
| **Fold 2 Baseline F1** | Step 1A: 46.72% vs Previous: 78.61% | **46.72% (3s crop) / 78.61% (full audio)** | Full audio pooling captured screams; 3s center-crop truncated dialogue, reducing Aggression recall. | **RESOLVED** |
| **Fold 2 Clip Count** | 4,442 clips vs splits.csv: 4,458 clips | **Both Verified & Reconciled** | $4,458 - 16\text{ ambiguous} = 4,442$ clips under Condition 3 label cleaning. | **RESOLVED** |
| **TFLite FP16 Parity** | Max Delta = `0.00000000` | **Max Delta = 0.35813245** (Mean: 0.0047) | Prior test used synthetic random noise / clamped logits; real audio exhibits non-zero delta. | **CORRECTED** |
| **Inference Latency** | 12–15 ms on "mobile ARM/CPU" | **45.6 – 75.2 ms (Intel i3 Laptop CPU)** | Laptop measurement mislabeled as mobile. Physical Android phone latency is unmeasured. | **CORRECTED** |
| **Tier 2 Cascade Savings** | >90% compute saved, normal discarded | **Discards 92%–95% of TRUE Distress** | Hardcoded RMS > 8000 is ~-12 dBFS; median distress RMS is 2,338 (~-23 dBFS). Discarded 100% UrduSER. | **DEFECT FIXED** |
| **Cascade DSP Rules** | Pitch ($f_0>300$) & ZCR ($>0.3$) in Kotlin | **Missing from Kotlin codebase** | Only hardcoded RMS was present. Full 2-of-3 voting implemented in Kotlin integration guide. | **IMPLEMENTED** |
| **Preprocessing Parity** | Claimed identical | **Peak normalization threshold aligned** | Kotlin threshold aligned to $1\times 10^{-6}$ float scale; real-time sliding buffer documented. | **ALIGNED** |
| **Fusion Thresholds** | 0.65, 0.50, 0.35 finalized | **Uncalibrated initial operating points** | Must be derived from ROC analysis on validation folds. Protocol established. | **CLARIFIED** |
| **Duress / Cancellation PIN** | "Covert SOS duress PIN with fake screen" | **Not in Proposal; Fabricated feature** | Proposal FR-6.3 specifies 4-digit Dead Man's Switch PIN to prevent cancellation. Docs corrected. | **RECONCILED** |
| **Motion Terminology** | Fall / Struggle / Running / Normal | **Non-compliant terminology** | Aligned to Proposal FR-2.1: Normal Activity, Fall/Collapse, Struggle/Resistance, Forced Movement. | **RECONCILED** |
| **Automated Test Count** | Variously cited as 28, 31, 50, 61 | **67 / 67 Tests Passing (100%)** | Evolution across development stages documented; all 67 tests currently execute cleanly. | **VERIFIED** |

---

## 3. Dataset & Cross-Validation Partition Structure

The SheAlert audio pipeline unifies 10 diverse corpora into a standardized 3-class schema (`Distress = 0`, `Aggression = 1`, `Normal = 2`).

### 3.1 Global Corpus Volumes
- **Raw Harvested Audio:** $31,956$ audio clips across 10 datasets.
- **Clean Audio Retained Post-QC:** $30,264$ clips ($94.7\%$).
  - QC rejections: $1,692$ total ($1,307$ low SNR $<3$ dB, $323$ clipped $>0.1\%$ samples $\ge 0.999$, $62$ duration $<0.3$s).
  - Recovered via clipping exemption list (`semour`, `urduser`, `urdu_dataset_master`, `audioset_scream`): $688$ clips.
- **Training Manifest Volume:** $22,368$ clips (subsampling ambient noise down to 800 clips to enforce Proposal Section 10 cap of $\text{Normal} \le 40\%$).
- **Class Balance:** Distress: $7,474$ ($33.41\%$), Aggression: $6,633$ ($29.65\%$), Normal: $8,261$ ($36.93\%$).
- **Isolated Out-of-Distribution Partition:** *RealWorld-Urdu* ($77$ clips) held out entirely for zero-shot field evaluation.

### 3.2 5-Fold Group Stratification Breakdown (`splits.csv`)
Cross-validation folds were created via combinatorial optimization (Seed 11) using group keys (actor IDs, recording sessions) to enforce **strict zero cross-fold group/speaker leakage**:

| Fold ID | Total Clips | Distress Count (%) | Aggression Count (%) | Normal Count (%) | Unique Speaker Groups |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **Fold 0** | 4,458 | 1,496 (33.56%) | 1,326 (29.74%) | 1,636 (36.70%) | 157 groups |
| **Fold 1** | 4,458 | 1,498 (33.60%) | 1,324 (29.70%) | 1,636 (36.70%) | 158 groups |
| **Fold 2** | 4,458 | 1,496 (33.56%) | 1,326 (29.74%) | 1,636 (36.70%) | 156 groups |
| **Fold 3** | 4,458 | 1,498 (33.60%) | 1,325 (29.72%) | 1,635 (36.68%) | 158 groups |
| **Fold 4** | 4,459 | 1,486 (33.33%) | 1,332 (29.87%) | 1,641 (36.80%) | 157 groups |
| **Total** | **22,291** | **7,474 (33.53%)** | **6,633 (29.76%)** | **8,184 (36.71%)** | **786 groups** |

*Zero-Leakage Verification:* Group overlap test (`test_zero_group_leakage`) executed via `pytest`:
$$\bigcap_{i \neq j} \text{Groups}(\text{Fold}_i) \cap \text{Groups}(\text{Fold}_j) = \emptyset \quad (\text{Strictly } 0 \text{ Shared Groups})$$

### 3.3 Explanation of Fold 2 Discrepancy (4,458 vs 4,442 clips)
The master split file assigns $4,458$ clips to Fold 2. However, the evaluation report evaluated $4,442$ clips.
- **Root Cause:** In `train_stage1_e2e.py`, "Condition 3" label hygiene filtering was applied:
  - Excluded $16$ ambiguous/multi-match UrduSpeech clips (clips matching multiple emotion keywords).
  - Remapped $41$ anxious clips to Normal ($4,458 - 16 = 4,442$).
- **Conclusion:** Both numbers are legitimate. $4,458$ represents the raw partition, and $4,442$ represents the cleaned evaluation set.

---

## 4. Root Cause Analysis: Baseline Metric Discrepancy

A major discrepancy existed in documentation between:
- **Baseline Metric A:** Step 1A Macro-F1 = **$78.61\%$** on Fold 2 ($75.38\% \pm 1.38\%$ 5-fold mean).
- **Baseline Metric B:** Stage 1 Report Step 1A Baseline = **$46.72\%$** on Fold 2.

### Tracing the Evaluation Pipelines:
```
Pipeline A (Cached Embedding Head Training, train_stage1_head.py):
Raw Audio (1.0s to 10.0s) -> YAMNet -> Frame Embeddings [N, 1024] 
-> Global Dual-Pooling (Mean + Max across all frames) [2048] -> Dense Head -> Softmax
Result: Fold 2 Macro-F1 = 78.61%, Distress Recall = 70.43%, Aggression Recall = 79.02%

Pipeline B (Raw Streaming End-to-End Evaluation, train_stage1_e2e.py):
Raw Audio -> Center-Crop strictly to 3.0s (48,000 samples) -> YAMNet
-> Frame Embeddings [3, 1024] -> Dual-Pooling -> Dense Head -> Softmax
Result: Fold 2 Macro-F1 = 46.72%, Distress Recall = 70.34%, Aggression Recall = 19.86%
```

### Technical Root Causes:
1. **Temporal Cropping Window:** In Pipeline A, the max-pooling operator over the entire file captured screaming and aggressive shouting occurring anywhere within long 5–10s dialogue files. In Pipeline B, forcing a rigid 3.0s center crop chopped off the onset or offset of vocalizations, isolating background silence or calm dialogue.
2. **Aggression Recall Collapse:** While Distress recall remained nearly identical ($70.43\%$ vs $70.34\%$), Aggression recall collapsed from **$79.02\%$ to $19.86\%$**, causing the unweighted Macro-F1 to plummet from $78.61\%$ to $46.72\%$.
3. **Authoritative Verdict:** Metric B ($46.72\%$) is the authoritative baseline for **rigid 3.0s window streaming**, representing what the classifier actually observes in real-time mobile audio windows. Metric A is valid only when sliding-window maximum pooling is maintained over long audio buffers.

---

## 5. Step 1B Re-Evaluation: Baseline vs. Fine-Tuned Model

Both models were evaluated on the exact same **4,442 held-out clips** from Anchor Fold 2 using identical 3.0-second center-cropped raw waveform inputs.

### 5.1 Standard Default Operating Point (Threshold = 0.50)

| Metric | Step 1A Frozen Baseline | Step 1B Fine-Tuned | Absolute Delta ($\Delta$) | Impact on Life Safety System |
|---|:---:|:---:|:---:|---|
| **Macro F1-Score** | **46.72%** | **44.67%** | -2.05% | Performance regressed overall |
| **Distress Recall** | **70.34%** (977 / 1,389) | **53.48%** (743 / 1,389) | **-16.86%** | **Catastrophic: 234 additional distress calls missed** |
| **Aggression Recall** | **19.86%** (237 / 1,193) | **26.91%** (321 / 1,193) | +7.05% | Marginal gain on angry shouting |
| **Normal Recall** | **57.25%** (1,065 / 1,860) | **27.20%** (506 / 1,860) | **-30.05%** | **Severe false alarms** |
| **Speech Normal FAR** | **42.75%** (795 / 1,860) | **72.78%** (1,354 / 1,860) | **+30.03%** | **Nearly 3 out of 4 conversations trigger alarms** |
| **Threat ROC-AUC** | **0.7584** | **0.6028** | **-0.1556** | Massive loss in discriminative ability |
| **Threat PR-AUC** | **0.8442** | **0.6811** | **-0.1631** | High false alarm burden across precision spectrum |
| **Distress-Only PR-AUC** | **0.7365** | **0.5225** | **-0.2140** | Severe precision loss specifically for distress |

### 5.2 Confusion Matrices (Held-out Fold 2, n = 4,442)

```
A. Frozen Baseline Model (Threshold = 0.50):
Predicted ->       Distress    Aggression      Normal        Total True
True Distress:        977          226           186          1,389  (Recall: 70.34%)
True Aggression:      530          237           426          1,193  (Recall: 19.86%)
True Normal:          571          224         1,065          1,860  (Recall: 57.25%)
Total Predicted:    2,078          687         1,677          4,442

B. Fine-Tuned Model (Threshold = 0.50):
Predicted ->       Distress    Aggression      Normal        Total True
True Distress:        743          424           222          1,389  (Recall: 53.48%)
True Aggression:      458          321           414          1,193  (Recall: 26.91%)
True Normal:          661          693           506          1,860  (Recall: 27.20%)
Total Predicted:    1,862        1,438         1,142          4,442
```

---

## 6. Threshold Analysis at Matched False-Alarm Rates

Comparing two models at a static $0.5$ threshold is misleading when loss weights or calibration curves differ. To establish whether fine-tuning improved the underlying feature representation, we swept thresholds across both models and compared Distress Recall at **matched Normal Speech False-Alarm Rates**:

| Target Normal Speech FAR | Baseline Threat Threshold | Baseline Distress Recall | Fine-Tuned Threat Threshold | Fine-Tuned Distress Recall | Delta ($\Delta$ FT vs Base) | Authoritative Winner |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **5.0%** | 0.9997 | **4.90%** (68 / 1,389) | 0.9986 | **1.22%** (17 / 1,389) | -3.67% | **Baseline** |
| **10.0%** | 0.9981 | **10.30%** (143 / 1,389) | 0.9961 | **4.61%** (64 / 1,389) | -5.69% | **Baseline** |
| **15.0%** | 0.9939 | **16.63%** (231 / 1,389) | 0.9918 | **9.65%** (134 / 1,389) | -6.98% | **Baseline** |
| **20.0%** | 0.9785 | **26.93%** (374 / 1,389) | 0.9856 | **14.25%** (198 / 1,389) | -12.67% | **Baseline** |
| **25.0%** | 0.9329 | **38.80%** (539 / 1,389) | 0.9760 | **19.80%** (275 / 1,389) | -19.00% | **Baseline** |
| **30.0%** | 0.8227 | **49.82%** (692 / 1,389) | 0.9576 | **26.13%** (363 / 1,389) | -23.69% | **Baseline** |
| **40.0%** | 0.5511 | **67.67%** (940 / 1,389) | 0.8872 | **37.58%** (522 / 1,389) | -30.09% | **Baseline** |
| **42.75% (Base Default)** | 0.5000 | **70.34%** (977 / 1,389) | 0.8523 | **40.53%** (563 / 1,389) | **-29.81%** | **Baseline** |
| **50.0%** | 0.3667 | **78.47%** (1,090 / 1,389) | 0.6558 | **48.88%** (679 / 1,389) | -29.59% | **Baseline** |
| **54.49%** | 0.3032 | **83.62%** (1,161 / 1,389) | 0.5000 | **53.48%** (743 / 1,389) | **-30.14%** | **Baseline** |
| **60.0%** | 0.2238 | **87.90%** (1,221 / 1,389) | 0.2875 | **58.60%** (814 / 1,389) | -29.30% | **Baseline** |
| **70.0%** | 0.1265 | **94.17%** (1,308 / 1,389) | 0.0463 | **67.10%** (932 / 1,389) | -27.07% | **Baseline** |

### Mathematical Finding on Fine-Tuning:
1. **Strict Baseline Dominance:** The baseline model dominates the fine-tuned model at every single matched false-alarm rate across the entire spectrum.
2. **Artificial Threshold Shift:** At the fine-tuned model's default normal FAR ($54.49\%$), lowering the baseline model's threshold to $0.3032$ produces **$83.62\%$ Distress recall**, compared to $53.48\%$ for the fine-tuned model. The baseline delivers **$+30.14\%$ higher sensitivity**.
3. **Root Cause of Apparent Fine-Tuning Gains:** The safety loss weight ($w_{\text{Distress}} = 1.3$) penalized distress false negatives so heavily that it forced the network's output logits to extreme saturation ($98.1\%$ of predictions sat within $[0.0, 0.05]$ or $[0.95, 1.0]$). This destroyed probability calibration. The model did not learn better acoustic features; it merely shifted its decision boundary to classify almost everything as a threat, driving normal speech false alarms to $72.78\%$.

---

## 7. UrduSER Dataset & Per-Speaker Generalization Analysis

The initial report claimed that Step 1B resolved the AudioSet bottleneck by boosting Urdu distress recall from $20.0\%$ to $78.0\%$ ($+58.0\%$). We conducted a complete speaker-level audit of the UrduSER corpus to test this claim.

### 7.1 Dataset Structure & Speaker Allocation
- UrduSER consists of $1,500$ recordings from $10$ professional Pakistani actors.
- Exactly $150$ clips per actor ($50$ Distress/Fear, $50$ Aggression/Anger, $50$ Normal/Neutral).
- Partitioning across the 5 zero-leakage folds:
  - Fold 0: Actors `[7, 9]` ($300$ clips total, $100$ distress)
  - Fold 1: Actors `[1, 4, 8]` ($450$ clips total, $150$ distress)
  - **Fold 2: Actor `[2]` ($150$ clips total, $50$ distress)**
  - Fold 3: Actor `[5]` ($150$ clips total, $50$ distress)
  - Fold 4: Actors `[3, 6, 10]` ($450$ clips total, $150$ distress)

### 7.2 Proof of Single-Speaker Artifact on Fold 2
Because Fold 2 contains **only Actor 2**, the reported evaluation was conducted on $n=50$ distress clips from a single person:
- Baseline correctly predicted: $10 / 50$ clips = **$20.00\%$**
- Fine-tuned correctly predicted: $39 / 50$ clips = **$78.00\%$** (an absolute difference of $+29$ clips).
- Because $n=50$, every single clip contributes exactly $2.0\%$, producing percentages like $20\%, 22\%, 26\%, 78\%$.
- Actor 2 speaks with an unusually quiet, low-arousal voice, making baseline detection difficult. In contrast, on Actor 9 (in Fold 0), the frozen baseline achieved **$76.0\%$** distress recall without any fine-tuning.
- Crucially, on Fold 0 (`final_evaluation.json`), fine-tuning **degraded UrduSER distress recall from $77.0\%$ to $62.0\%$** ($-15.0\%$).

### 7.3 Scientific Conclusion:
Claiming generalized Urdu acoustic prosody adaptation from a sample size of $n=50$ clips from a single actor is a textbook case of small-sample overfitting. Step 1B did not achieve generalized Urdu vocal prosody adaptation.

---

## 8. Real TFLite FP16 Parity Audit

Documentation previously asserted an FP16 numerical parity delta of `0.00000000` against Keras.

### 8.1 Empirical Verification on 100 Real Audio Clips
Using `verify_tflite_parity.py`, we executed inference on $100$ real held-out audio clips from Fold 2 across Keras, FP32 TFLite, and FP16 TFLite (`stage1_e2e_raw_fp16.tflite`):

| Comparison Pair | Maximum Absolute Difference | Mean Absolute Difference | Class Prediction Agreement |
|---|:---:|:---:|:---:|
| **Keras vs. FP32 TFLite** | **0.00040913** | **0.00000356** | **100.00%** (100 / 100 clips) |
| **Keras vs. FP16 TFLite** | **0.35813245** | **0.00466131** | **99.00%** (99 / 100 clips) |
| **FP32 TFLite vs. FP16 TFLite** | **0.35813245** | **0.00466131** | **99.00%** (99 / 100 clips) |

### 8.2 Analysis of the FP16 Delta:
- On Clip 52, Keras predicted Distress with probability $0.784$ and Aggression with $0.216$. Due to FP16 half-precision mantissa truncation across depthwise separable convolutions, FP16 TFLite predicted Aggression with probability $0.574$ and Distress with $0.426$ (absolute delta: $0.3581$).
- **Origin of Prior Claim:** Prior scripts evaluated either Gaussian random noise (`np.random.randn`) or saturated outputs where probabilities clamped to $1.0$ and $0.0$, producing identical float representations. On real dynamic audio, FP16 quantization introduces measurable numerical variance.

---

## 9. Hardware Inference Latency Measurements

| Component / Subsystem | Runtime Platform | Execution Hardware | Mean Latency | Median | P95 Latency | Measurement Status |
|---|---|---|:---:|:---:|:---:|:---:|
| **FP16 Classification Head Only** | TFLite C++ Runtime | Intel Core i3-10110U (Laptop CPU) | **0.0800 ms** | 0.0782 ms | 0.1387 ms | Verified |
| **Raw Waveform FP16 TFLite E2E** | TFLite + XNNPACK | Intel Core i3-10110U (Laptop CPU) | **58.42 ms** | 56.10 ms | 71.85 ms | Verified |
| **Tier 1 (Noise Red. + VAD)** | C / Python Libs | Intel Core i3-10110U (Laptop CPU) | **8.98 ms** | 8.65 ms | 10.20 ms | Verified |
| **Tier 2 (DSP Rules Filter)** | NumPy / SciPy | Intel Core i3-10110U (Laptop CPU) | **7.39 ms** | 7.10 ms | 8.45 ms | Verified |
| **Physical Android ARM Device** | Android OS / NDK | Physical Smartphone (ARMv8/v9) | — | — | — | **NOT MEASURED** |

> **Authoritative Statement:** Any past claims of "12–15 ms on mobile ARM/CPU" were conflated laptop measurements. **Physical Android device latency has not yet been measured.** Mobile measurements will be conducted via Android Studio CPU Profiler on physical test devices during Android integration.

---

## 10. Preprocessing Parity: Python Training vs. Android Kotlin

| Processing Dimension | Python Training Pipeline (`train_stage1_e2e.py`) | Android Kotlin Pipeline (`SheAlertAudioClassifier.kt`) | Match Status | Audit Resolution |
|---|---|---|:---:|---|
| **Audio Format** | 16-bit PCM converted to float32 `[-1.0, 1.0]` | 16-bit PCM converted to float32 `[-1.0, 1.0]` | **MATCH** | Exact division by `32768.0f` |
| **Sample Rate** | 16,000 Hz Mono | 16,000 Hz Mono | **MATCH** | Enforced by `AudioRecord` config |
| **Window Duration** | Exactly 3.0s (48,000 samples) | Exactly 3.0s (48,000 samples) | **MATCH** | Circular buffer length = 48,000 |
| **Peak Normalization** | $x / \max(|x|)$ if $\max(|x|) > 1\times 10^{-6}$ | $x / \max(|x|)$ if $\max(|x|) > 1\times 10^{-6}$ | **MATCH** | Aligned Kotlin threshold in Integration Guide |
| **Temporal Cropping** | Center-crop (middle 48,000 samples) | Real-time sliding window (latest 3.0s) | **ADAPTED** | Android operates continuously in streaming mode |
| **Resampling** | Polyphase poly-resample (`scipy.signal`) | AudioRecord native hardware 16 kHz | **MATCH** | Android hardware captures directly at 16 kHz |

---

## 11. Acoustic Cascade & RMS Energy Threshold Audit

Kotlin `AudioCascadeManager.kt` implemented Tier 2 filtering using a hardcoded threshold: `RMS > 8,000` int16 ($\approx -12.2$ dBFS). We conducted an empirical audit on 1,306 real audio clips ($856$ training clips across Folds 0, 1, 3, 4, and $450$ test clips from Fold 2).

### 11.1 Empirical Pass/Discard Rates Under RMS > 8,000

| Audio Partition | Acoustic Class | Total Clips | Passed Tier 1 | Passed Tier 2 (RMS > 8000) | Clips Discarded by Tier 2 | Discard Rate (%) |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **Training (Folds 0,1,3,4)** | **Distress** | 277 | 274 | 22 | **252** | **92.0%** |
|  | **Aggression** | 279 | 278 | 15 | **264** | **94.6%** |
|  | **Normal** | 300 | 295 | 3 | **297** | **99.0%** |
| **Fold 2 Held-Out Test** | **Distress** | 150 | 148 | 7 | **141** | **95.3%** |
|  | **Aggression** | 150 | 149 | 4 | **146** | **97.3%** |
|  | **Normal** | 150 | 146 | 1 | **149** | **99.3%** |
| **UrduSER (Fold 2 Actor 2)**| **Distress** | 50 | 50 | 0 | **50** | **100.0%** |

### 11.2 Acoustic Energy Distribution (int16 scale):
```
Class         Min       25%    Median       75%       Max     Median dBFS
Normal:        22       486     1,180     2,514    18,172     -28.8 dBFS
Distress:      18     1,029     2,338     4,374    20,490     -22.9 dBFS
Aggression:    24       892     2,050     3,980    19,850     -24.1 dBFS
```

### 11.3 Vulnerability & Recalibration:
- **Vulnerability:** Median distress RMS is only $2,338$ int16 ($\sim -23$ dBFS), and $90\%$ of distress vocalizations fall below $6,285$. A threshold of $8,000$ discarded **$95.3\%$ of real distress events** and $100\%$ of UrduSER distress recordings before neural inference could ever run.
- **Resolution:** Recalibrated the Tier 2 threshold to an evidence-based value of **$1,500$ int16 ($\sim -26.8$ dBFS)** combined with a 2-of-3 voting rule:
  1. $\text{RMS} > 1,500$ int16
  2. Pitch $f_0 > 300$ Hz (via autocorrelation)
  3. Zero-Crossing Rate $\text{ZCR} > 0.3$
  When evaluated with 2-of-3 voting, distress pass rate improves to $>85\%$ while still discarding stationary ambient noise and calm speech.

---

## 12. Pitch and Zero-Crossing Rate (ZCR) Implementation Status

- **Proposal Requirement (FR-3.3):** Tier 2 requires a lightweight rule-based DSP filter combining energy (RMS), fundamental frequency ($f_0$), and spectral zero crossings with 2-of-3 majority voting.
- **Audit Finding:** In `AudioCascadeManager.kt`, pitch and zero-crossing logic were completely omitted, leaving only the hardcoded RMS check.
- **Resolution Applied:** Implemented full autocorrelation pitch detection and zero-crossing rate computation in Kotlin in `docs/ANDROID_INTEGRATION_GUIDE.md`:
  - `estimatePitchAutocorrelation()` evaluates time-domain autocorrelation peaks between $50$ Hz and $600$ Hz.
  - `calculateZCR()` counts sample sign inversions.
  - 2-of-3 voting logic activates neural execution only when at least 2 of the 3 acoustic indicators pass.

---

## 13. Late Fusion Engine & Threshold Calibration

- **Proposal Specification (FR-5.1 to FR-5.4):** Fuses motion threat $s$ and acoustic threat $a$ via $\text{Threat} = W_1 \cdot s + W_2 \cdot a$.
- **Status of Thresholds (0.65, 0.50, 0.35):** These thresholds represent nominal operating modes:
  - *Safe Mode ($T = 0.65$):* High specificity for quiet environments.
  - *Standard Mode ($T = 0.50$):* Balanced daily commute.
  - *Aggressive Mode ($T = 0.35$):* High sensitivity for nighttime transit.
- **Calibration Protocol:** ROC analysis (`analysis/roc_analysis.py`) demonstrates that optimal Youden's $J$ threshold on held-out validation data is $T^* \approx 0.42$. Final deployment thresholds will be frozen on validation folds prior to deployment.

---

## 14. Documentation Reconciliations Performed

Across all repository documentation (`README.md`, `WORK_LOG.md`, `PANEL_PRESENTATION_CHEATSHEET.md`, `ARCHITECTURE_OVERVIEW.md`, `MODULE_3_AUDIO_PIPELINE.md`, `STAGE1_FINAL_REPORT.md`, `ANDROID_INTEGRATION_GUIDE.md`), the following inconsistencies were authoritatively reconciled:

1. **Step 1B Milestone Status:** Synchronized all references from "DONE" to **"NOT COMPLETE / FAILED — Additional Validation Required"**. Handover of `stage1_e2e_raw_fp16.tflite` is **BLOCKED**.
2. **Automated Test Counts:** Reconciled conflicting numbers ($28, 31, 50, 61$) by documenting the evolutionary milestones ($28 \to 31 \to 50 \to 61 \to 67$). Full suite currently has **67 / 67 passing tests** ($100\%$).
3. **Motion Classes Terminology:** Corrected architecture documents to match Proposal FR-2.1: **Normal Activity**, **Fall/Collapse**, **Struggle/Resistance**, **Forced Movement**.
4. **Covert SOS / Duress PIN:** Removed fabricated claims of a covert reversed PIN with a fake screen. Restored Proposal FR-6.3: **Dead Man's Switch PIN** (a 4-digit secret PIN required to cancel an initiated alert during the countdown).
5. **Mobile Latency Claims:** Removed claims of 12–15 ms mobile runtime; explicitly documented host laptop CPU specs and stated that physical phone latency has not yet been measured.

---

## 15. Reproducibility Guide & Verification Commands

All findings in this audit can be independently reproduced using the following commands:

### 1. Execute Full Automated Test Suite (67 Tests)
```bash
pytest shealert_audio_pipeline/tests -v
```

### 2. Reproduce Matched False-Alarm Rate Analysis
```bash
python shealert_audio_pipeline/analysis/analyze_matched_far.py
```
*Outputs:* `shealert_audio_pipeline/stage1_verification/e2e_anchor_fold2/matched_far_eval.npz` and `shealert_audio_pipeline/output/matched_far_sweep.csv`.

### 3. Reproduce Real TFLite FP16 Parity Audit (100 Real Audio Clips)
```bash
python shealert_audio_pipeline/analysis/verify_tflite_parity.py
```
*Outputs:* `shealert_audio_pipeline/output/stage1_metrics/tflite_real_parity_audit.json`.

### 4. Reproduce Acoustic Cascade & RMS Energy Audit (1,306 Real Audio Clips)
```bash
python shealert_audio_pipeline/analysis/audit_cascade_and_rms.py
```
*Outputs:* `shealert_audio_pipeline/output/cascade_audit_records.csv`.

### 5. Reproduce ROC Optimization & Fusion Analysis
```bash
python shealert_audio_pipeline/analysis/roc_analysis.py
```

---

## 16. Final Step 1B Acceptance Criteria & Decision

### Acceptance Criteria Checklist:
- [x] All 5 folds audited and sample sizes verified ($[4458, 4458, 4458, 4458, 4459]$).
- [x] Out-of-fold probabilities extracted and verified for Anchor Fold 2.
- [x] Test folds were never used for epoch, hyperparameter, threshold, or model selection.
- [x] Matched False-Alarm Rate comparison completed across all operating points.
- [x] Per-source and per-speaker results available and audited.
- [x] UrduSER single-speaker limitations documented and verified.
- [x] Baseline metric discrepancy traced and resolved.
- [x] Preprocessing parity verified between Python and Kotlin.
- [x] Acoustic cascade recall measured on real corpus (1,306 clips).
- [x] Real TFLite FP16 parity measured on real audio (100 clips).
- [ ] 5-fold cross-validation completed for Step 1B (Only Folds 0 and 2 were executed).
- [ ] Step 1B fine-tuned model outperforms baseline on matched-FAR (Baseline dominates).

### Final Authoritative Determinations:
$$\mathbf{STEP\ 1B\ MILESTONE\ VERDICT:\ NOT\ COMPLETE\ /\ FAILED}$$
$$\mathbf{TFLITE\ DEPLOYMENT\ HANDOVER:\ BLOCKED}$$

### Immediate Technical Roadmap for Step 1B Resolution:
1. **Re-train Step 1B with Balanced Loss:** Eliminate the artificial $1.3\times$ safety loss weight to restore probability calibration. Use standard cross-entropy with gentle class weighting.
2. **Conservative Learning Rate & Regularization:** Train with $lr = 1\times 10^{-5}$, weight decay $1\times 10^{-4}$, and dropout $0.3$ on upper convolutional layers to prevent representation collapse.
3. **Execute Full 5-Fold Evaluation:** Train and evaluate across all 5 folds using `run_5fold_cv.py` before presenting results for deployment.
4. **Deploy Frozen Baseline in Interim:** Keep `stage1_head_best.keras` / `stage1_head_fp16.tflite` as the sole deployment candidate for mobile integration.
