# SheAlert — Module 3 & 4 Audio Pipeline Specification

**Owner:** Moaz Hassan Khan Manj (Reg. 231168)  
**Status:** Dataset consolidation, QC, split correction, ridge candidate verification, cascade, and fusion components are implemented. Historical fine-tuning failed acceptance criteria and is rejected. Physical Android and real-world battery validation remain pending.

---

## Current Canonical Model Status

The latest validated decision head is the frozen-YAMNet plus StandardScaler/ridge candidate. It must be distinguished from older MLP and fine-tuning experiments.

- Verified public-CV macro-F1: 73.2984%
- Verified public-CV accuracy: 73.5529%
- Distress recall at 5% Normal FAR: 42.87%
- FP16 ridge TFLite size: 6.178 MB
- Host mean latency: 13.73 ms
- FP32/FP16 real-clip class agreement: 100%
- Physical Android latency: NOT MEASURED

The exact canonical metrics and artifact paths are maintained in `../docs/CURRENT_MODEL_STATUS.md`.

## 1. Pipeline Purpose & Scope

The Audio Pipeline consolidates heterogeneous audio corpora into a unified, high-integrity training and evaluation framework for **YAMNet fine-tuning (FR-4.4)**. 

To maintain strict scientific hygiene:
1. **Stage 1 (External Transfer Learning):** Pre-trains and adapts YAMNet on 10 external open-source acoustic corpora (30,264 clips after QC; 22,368 clips in the training manifest).
2. **Stage 2 (Domain Adaptation):** Fine-tunes the resulting network on SheAlert's custom-recorded Urdu distress audio dataset (isolated completely from Stage 1 to prevent data leakage and evaluate real-world transferability).

---

## 2. Integrated Acoustic Corpora

Ten diverse datasets spanning emotional speech, human screams, and ambient acoustic distractors were cataloged, parsed, and mapped:

| Dataset | Format / Structure | Source Content | Raw Count | Retained Post-QC |
|---|---|---|---|---|
| **SEMOUR+** | `Actor_N/Emotion/` (.wav) | Multimodal Pakistani Urdu Emotional Speech | 10,439 | 10,435 |
| **UrbanSound8K** | Metadata CSV driven (.wav) | Real-world urban background sound events | 8,358 | 6,960 |
| **UrduSpeech** | `Aggression/`, `Distress/`, `Normal/` | Authentic Urdu TV/Drama dialogues & calls | 5,611 | 5,608 |
| **CREMA-D** | Filename coded (.mp3) | High/medium intensity emotional vocalizations | 2,542 | 2,534 |
| **ESC-50** | Metadata CSV driven (.wav) | 50 classes of environmental sound recordings | 2,000 | 1,736 |
| **UrduSER** | `Angry/`, `Fear/`, `Neutral/` (.wav) | Pakistani Urdu scripted emotion utterances | 1,500 | 1,500 |
| **AudioSet Screaming** | Flat folder (.wav) | In-the-wild high-arousal human screams | 844 | 830 |
| **RAVDESS** | `Actor_NN/` filename coded (.wav) | Professional vocalizations (anger, fear) | 384 | 384 |
| **URDU-Dataset-Master** | `Angry/`, `Neutral/` (.wav) | Urdu emotional voice dataset from TV serials | 200 | 200 |
| **RealWorld-Urdu** | `Aggressive/`, `Normal/` (.wav) | Field audio from prior FYP projects | 78 | 77 |
| **TOTAL** | — | — | **31,956** | **30,264** |

---

## 3. Unified 3-Class Taxonomy ($FR-4.0$)

All emotional classes and sound events are mapped into a standardized 3-class target taxonomy:

* **Distress (Label 0):** Acoustic signatures indicating acute peril, physical attack, or extreme fear:
  * Screams, shrieks, high-pitched vocal panic (*AudioSet Screaming*, *SEMOUR+ Fearful*, *UrduSER Fear*, *CREMA-D Fear*, *RAVDESS Fear*).
* **Distress (Label 0):** Acoustic signatures indicating acute peril, physical attack, or extreme fear:
  * Screams, shrieks, high-pitched vocal panic (*AudioSet Screaming*, *SEMOUR+ Fearful*, *UrduSER Fear*, *CREMA-D Fear*, *RAVDESS Fear*).
  * Machine-mapped emotional dialogue from *UrduSpeech* (Note: Distress and Aggression labels in UrduSpeech come from the dataset's machine-generated emotion text mapped by keywords; 221 of 1,207 Distress clips match only "anxious", 83 of 1,059 Aggression clips match only "threat", and 43 clips match keywords across several classes. These labels were not verified by listening and do not necessarily represent actual calls for help).
* **Aggression (Label 1):** Threatening acoustic dynamics, shouting, aggressive confrontation, and anger:
  * Angry shouting, verbal assaults (*SEMOUR+ Angry*, *UrduSER Angry*, *CREMA-D Anger*, *RAVDESS Anger*, *UrduSpeech Aggression*, *RealWorld-Urdu Aggression*).
* **Normal (Label 2):** Non-threat baseline acoustic environment:
  * Conversational neutral speech (*UrduSpeech Normal*, *SEMOUR+ Neutral*, *UrduSER Neutral*, *RealWorld-Urdu Normal*).
  * Ambient background noises (*ESC-50*, *UrbanSound8K* excluding gunshots).

---

## 4. Signal Processing & Quality Control (QC) Gate

The raw audio files exhibited significant variance in sampling rates (8 kHz to 48 kHz), formats (.mp3 vs .wav), channel configurations, and recording conditions. The QC gate in [`utils.py`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/utils.py) applies 4 automated filters:

```mermaid
flowchart LR
    RawAudio["Raw Audio File"] --> C1{"File Corrupted / Empty?"}
    C1 -- Yes --> R1["Reject: unreadable"]
    C1 -- No --> C2{"Duration < 0.3s?"}
    C2 -- Yes --> R2["Reject: too_short"]
    C2 -- No --> C3{"SNR < 3 dB?"}
    C3 -- Yes --> R3["Reject: low_snr"]
    C3 -- No --> C4{"Excessive Clipping?\n(Samples >= 0.999 > 0.1%)"}
    C4 -- Yes --> R4["Reject: clipped"]
    C4 -- No --> Pass["Retained in Manifest"]
```

### 4.1 Robust Audio File Reading
Files are initially decoded using `soundfile` for maximum read speed. If header corruption or codec issues occur (common in MP3s), the system seamlessly falls back to `librosa.load(..., sr=None, mono=True)`. Unreadable or 0-byte files are cataloged under `unreadable`.

### 4.2 Minimum Duration Floor ($0.3\text{ s}$)
A conservative floor of $0.3\text{ s}$ eliminates empty files and sub-frame click transients, while preserving abrupt, authentic distress shrieks and gasp onsets that would be destroyed by arbitrary multi-second cuts ($62$ clips dropped as `too_short`).

### 4.3 Signal-to-Noise Ratio (SNR) Estimation
Background noise floor is estimated using the 10th percentile energy envelope across 20 ms frames. Audio with estimated $\text{SNR} < 3\text{ dB}$ is rejected as too contaminated for model convergence ($1,307$ clips dropped, predominantly noisy ambient recordings in UrbanSound8K).

### 4.4 Clipping Detection & Dataset Exemptions
* **Standard Clipping Check:** Audio samples are evaluated against a full-scale threshold of $0.999$. If the fraction of samples with absolute amplitude $\ge 0.999$ exceeds the maximum allowable fraction ceiling of $0.001$ ($0.1\%$), the clip is rejected as `clipped`. The exact fraction of clipped samples (`clip_frac`) is computed and recorded for every clip in both `unified_manifest.csv` and `training_manifest.csv`.
* **Dataset Exemptions:** To preserve authentic recordings across specific critical corpora, a categorical exemption list was configured in `config.py`:
  $$\text{CLIP\_EXEMPT\_DATASETS} = [\text{"semour"}, \text{"urduser"}, \text{"urdu\_dataset\_master"}, \text{"audioset\_scream"}]$$
  For datasets in this list, the clipping rejection is bypassed regardless of `clip_frac`.
* **Impact & Rejection Breakdown:** **688 clips were recovered by this exemption** (total rejected clips dropped from $2,380$ before the exemption to $1,692$). The final QC gate rejected $1,692$ clips total, consisting of:
  * **1,307** `low_snr`
  * **323** `clipped`
  * **62** `too_short`

---

## 5. Ambient Subsampling ($40\%$ Normal Class Cap)

In the raw unified manifest, environmental datasets created heavy class imbalance:
* Raw Normal: $16,157$ clips ($53.4\%$)
* Section 10 Requirement: Normal class must not exceed $40.0\%$ of the training distribution to prevent the model from biasing toward false negatives.

### Subsampling Strategy
1. Retained all $21,568$ speech-based clips from all 8 vocal datasets.
2. Subsampled ambient noise to exactly $800$ total clips:
   * **UrbanSound8K:** 640 clips (stratified proportionally across urban noise categories).
   * **ESC-50:** 160 clips (stratified across natural sound categories).
3. **Resulting Training Manifest (`training_manifest.csv`):**
   * **Total Clips:** $22,368$
   * **Distress:** $7,474$ ($33.41\%$)
   * **Aggression:** $6,633$ ($29.65\%$)
   * **Normal:** $8,261$ ($36.93\%$) $\rightarrow \mathbf{\le 40\%}$ **CAP SATISFIED!**

---

## 6. Speaker Grouping & Zero Leakage Prevention

To guarantee that cross-validation metrics reflect generalizability to unseen humans rather than speaker memorization, grouping keys were engineered across all datasets:

* **CREMA-D:** Actor ID extracted from filename (`cremad_1001` to `cremad_1091`).
* **RAVDESS:** Actor subfolder identifier (`ravdess_actor_01` to `ravdess_actor_24`).
* **SEMOUR+:** Actor folder (`semour_actor_1` to `semour_actor_24`).
* **UrduSpeech:** Speaker ID parsed from filename (`urduspeech_SPEAKER_0001` to `SPEAKER_1001`).
* **UrduSER:** Group mapped across 10 recording sessions (`urduser_0` to `urduser_9`).
* **ESC-50 / UrbanSound8K:** Clustered by original long-form recording takes.

---

## 7. 5-Fold Stratified Group Split Optimization

Partitioning groups into balanced folds is an NP-hard multi-objective combinatorial optimization problem:
$$\min \left( \Delta \text{Fold Size} + \lambda \sum |\Delta \text{Class Proportion}| \right) \quad \text{s.t. } \text{Leakage} = 0$$

### Algorithmic Implementation ([`analysis/find_balanced_split.py`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/analysis/find_balanced_split.py))
1. **Seed Search:** Evaluated hundreds of random combinatorial seeds using greedy smallest-bin-first allocation.
2. **Local Search Refinement:** Selected Seed 11 and executed local move/swap neighborhood searches to rebalance borderline groups.

### Final Verification Results
* **Group Leakage Across Folds:** **0 (Absolute Zero Overlap)**
* **Fold Sizes:** Exactly $[4458, 4458, 4458, 4458, 4459]$ ($0.02\%$ size variation).
* **Class Balance per Fold:**
  * **Fold 0:** 4,458 clips $\rightarrow$ Distress: 33.5%, Aggression: 29.6%, Normal: 36.9%
  * **Fold 1:** 4,458 clips $\rightarrow$ Distress: 33.5%, Aggression: 29.6%, Normal: 36.9%
  * **Fold 2:** 4,458 clips $\rightarrow$ Distress: 33.5%, Aggression: 29.6%, Normal: 36.9%
  * **Fold 3:** 4,458 clips $\rightarrow$ Distress: 33.5%, Aggression: 29.6%, Normal: 36.9%
  * **Fold 4:** 4,459 clips $\rightarrow$ Distress: 33.5%, Aggression: 29.6%, Normal: 36.9%
* **Dataset Representation:** All 9 training datasets are present in every single fold.
* **Reserved OOD Partition:** *RealWorld-Urdu* (77 clips) was isolated as an out-of-distribution benchmark set (`fold = 'ood'`) for evaluating zero-shot domain shift.

---

## 8. Automated Testing & Verification Suite

Located in [`shealert_audio_pipeline/tests/`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/tests/):

* `test_config.py`: Verifies directory paths, taxonomy constraints, and output file locations.
* `test_loaders.py`: Verifies loading mechanics across all 10 dataset loaders.
* `test_manifest.py`: Verifies relative path formatting, group ID extraction, QC rejection outputs, 40% normal cap, fold size equality, and mathematical zero-leakage invariant.
* `test_utils.py`: Unit tests for SNR estimation, clipping detection/exemption, and synthetic audio edge cases.
* `test_yamnet.py`: Unit tests verifying model architecture, probability normalization, and end-to-end waveform inference.

To execute the complete test suite:
```bash
pytest shealert_audio_pipeline/tests -v
```
*(Result: 67 passed).*

---

## 9. Stage 1 Baseline Results & Verification

Stage 1 baseline was evaluated using **frozen YAMNet embeddings (2048-d, mean and max pooled) with an MLP head** (Dense 256 -> BatchNorm -> Dropout 0.3 -> Dense 64 -> BatchNorm -> Dropout 0.2 -> Dense 3).

### 9.1 5-Fold Cross-Validation Metrics (`splits.csv`)
Historical LayerNorm MLP result on the older 22,291-clip split is retained only as historical evidence:

| Metric | Documented (Original Run) | Reproduced (Seed 42) |
|---|:---:|:---:|
| **Mean 5-Fold Macro-F1** | 75.91% (+/- 1.93%) | **75.38% (+/- 1.38%)** |
| **Pooled Out-of-Fold Macro-F1** | — | **75.40%** |
| **Pooled Distress Recall** | — | **66.18%** |
| **Source-Only Baseline Macro-F1** | — | **46.69%** |
| **Speech-Only Pooled Macro-F1** | — | **73.94%** |

*Status against Plan Targets:* The target metrics (Distress recall $\ge 85.0\%$, Macro-F1 $\ge 82.0\%$) are **NOT yet met**; these figures represent the frozen-embedding baseline.

*Distress Misclassification & False Alarm Breakdown:*
* For true Distress clips (pooled recall 66.18%): **1,057** were predicted as `Aggression` and **1,471** were predicted as `Normal`.
* Speech `Normal` clips predicted as threat: **19.82%** (980 predicted as Distress + 491 predicted as Aggression out of 7,422 speech Normal clips).

*Per-Source Findings:*
* **Distress Recall:** `urduser`: **37.80%**, `urduspeech`: **46.56%**, `audioset_scream`: **92.65%**.
* **Aggression Recall:** `urduspeech`: **51.51%**, `ravdess`: **44.79%**.

*Zero-Leakage Invariant:* Zero data leakage is demonstrated by the group-overlap test (0 groups shared across folds in `splits.csv`), not by fold variance.

### 9.2 Step 1B Technical Audit & Re-Evaluation Summary
End-to-end fine-tuning of YAMNet (Step 1B) was subjected to a comprehensive scientific audit:
1. **Matched False-Alarm Rate Regression:** On identical 4,442 held-out clips from Anchor Fold 2, Step 1B fine-tuning regressed severely. Distress recall fell from 70.34% to 53.48%, Normal speech false alarms rose from 42.75% to 72.78%, and Binary Threat ROC-AUC dropped from 0.7584 to 0.6028. At matched false-alarm rates, the baseline frozen model strictly outperforms the fine-tuned model across all operating points.
2. **UrduSER Single-Speaker Limitation:** Fold 2 contains only Actor 2 ($n=50$ distress clips). The apparent +58% gain was a single-speaker artifact; on Fold 0, fine-tuning degraded UrduSER distress recall from 77% to 62%.
3. **Verdict:** Step 1B is **NOT COMPLETE / FAILED**. TFLite deployment handover is **BLOCKED**. The baseline frozen model remains the authoritative deployment candidate.

### 9.3 TFLite Deployment & Latency Benchmarks
The exported models [`stage1_head_fp32.tflite`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/output/models/stage1_head_fp32.tflite) (2,167,112 bytes) and [`stage1_head_fp16.tflite`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/output/models/stage1_head_fp16.tflite) (1,085,516 bytes) contain the classification head only; input is a 2048-d embedding vector. The standalone raw waveform binary is [`stage1_e2e_raw_fp16.tflite`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/output/models/stage1_e2e_raw_fp16.tflite) (7.20 MB, 48,000 samples input).

* **Head-Only Latency (FP16):** **0.0800 ms** (mean over 100 runs on local CPU, p95: 0.1387 ms).
* **Full-Path Latency (Waveform -> YAMNet -> Pool -> Head):** Measured on laptop CPU (Intel Core i3-10110U, Windows) at 45.6 to 75.2 ms.
* **Mobile Runtime Status:** **Physical Android device latency has not yet been measured.**
* **FP16 Real Parity Delta:** Measured on 100 real held-out audio clips, maximum absolute difference is **0.3581** (mean 0.0047, class agreement 99.0%). Claims of 0.00000000 exact parity were synthetic artifacts.
