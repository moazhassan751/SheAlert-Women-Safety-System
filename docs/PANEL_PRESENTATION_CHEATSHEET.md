# SheAlert — FYP Panel Presentation & Defense Cheatsheet

> **Purpose:** A high-impact executive reference designed for FYP panel presentations, supervisor reviews, and viva defenses. It provides instant answers, exact architectural numbers, and defensible technical justifications without needing to inspect raw code files.

---

## 1. The 30-Second Elevator Pitch

> *"Most women safety apps fail when they are needed most because they assume the victim can press a button or shake their phone. In real-world violent encounters, victims experience tonic immobility (fear paralysis), are physically restrained, or have their phone snatched. SheAlert is a **fully passive**, **on-device** safety intelligence system that continuously fuses motion and audio in the background. By combining lightweight multi-tier filtering, Stage 1 Urdu distress acoustic models (frozen YAMNet embeddings with MLP head), a context-adaptive late fusion engine, and a two-stage cancellation window with a 4-digit Dead Man's Switch PIN (FR-6.3) to prevent unauthorized cancellation, SheAlert delivers high-confidence automatic SOS dispatch with zero user action required during an emergency."*

---

## 2. Vital System Statistics at a Glance

| Metric / Dimension | Exact Value | Verification / Reference |
|---|---|---|
| **Raw Harvested Audio Clips** | **31,956 clips** across 10 datasets | Pre-deduplication scan |
| **Clean Audio Retained Post-QC** | **30,264 clips** ($94.7\%$) | Passed duration ($\ge 0.3\text{s}$), SNR ($\ge 3\text{ dB}$), & clipping exemption |
| **QC Rejection Breakdown** | $1,692$ rejected ($1,307$ low SNR, $323$ clipped, $62$ too short) | Documented in `output/rejected_clips.csv` |
| **Training Manifest Volume** | **22,368 clips** | Subsampled ambient to satisfy Section 10 rule |
| **Training Class Balance** | **Distress: 33.41%**, **Aggression: 29.65%**, **Normal: 36.93%** | Normal capped strictly $\le 40.0\%$ |
| **Rescued Clips via Exemption** | **688 clips** recovered via clipping exemption list | `CLIP_EXEMPT_DATASETS` in `config.py` |
| **Cross-Validation Folds** | **5 Folds: [4458, 4458, 4458, 4458, 4459]** | Deviation: **0.02%** (Seed 11 local search) |
| **Group / Speaker Leakage** | **0.00% (Strictly Zero Cross-Fold Leakage)** | Verified by group-overlap test (`test_zero_group_leakage`: 0 shared groups) |
| **Dataset Representation** | **All 9 non-OOD datasets present in every fold** | Verified by `test_every_non_ood_dataset...` |
| **Isolated OOD Benchmark** | **RealWorld-Urdu (77 clips)** | Pure zero-shot out-of-distribution evaluation |
| **Current verified ridge macro-F1** | **73.2984%** | Three-seed verified public-CV result |
| **Current verified ridge accuracy** | **73.5529%** | Pooled across the corrected public-CV result |
| **Distress recall at 5% Normal FAR** | **42.87%** | Validation-selected threshold; proposal target is not met |
| **Stage 1 Handover Status** | **RIDGE CANDIDATE VALIDATED — ARM TEST PENDING** | 6.178 MB FP16 ridge artifact |
| **FP16 TFLite Model Size (LM-5)** | **6.178 MB** (`shealert_verified_ridge_fp16.tflite`) | Raw YAMNet pipeline [48000] $\to$ ridge output |
| **Host CPU Inference Latency** | **13.73 ms** (Laptop CPU) | Physical Android device latency pending ARM profiling |
| **FP16 TFLite Parity on Real Audio** | Max Delta: **0.01005989**; Agreement: **100.0%** | Tested across 100 real held-out clips |
| **Automated Test Coverage** | **82/82 Pytest test suites passing (100%)** | Project suite after corrected discovery |

---

## 3. Top 11 Panel Questions & Defensible Answers

### Q1: "Why build a passive system? Isn't a panic button or shake trigger sufficient and simpler?"
* **Defense:** "Trauma psychology literature demonstrates that high-stress violent assaults frequently induce *tonic immobility*—an involuntary neurobiological paralysis where the victim physically cannot move or scream. Furthermore, in physical grabs, an assailant immediately neutralizes the victim's hands or seizes the device. A safety system that relies on active manual triggers fails in the most violent encounters. SheAlert's passive background detection protects the user even when they cannot react."

### Q2: "Continuous audio AI burns battery quickly. How can an Android phone run this 24/7?"
* **Defense:** "Continuous deep learning inference is battery-prohibitive. SheAlert is architected with a 3-tier cascaded acoustic pipeline (FR-3.0 to FR-3.5):
  1. *Pre-processing (FR-3.0):* Spectral subtraction and Wiener filtering suppress stationary background noise at $O(N \log N)$ complexity.
  2. *Tier 1 (WebRTC VAD + RMS, FR-3.2):* Operates at low power, discarding silence and stationary non-speech.
  3. *Tier 2 (DSP Rule Filter, FR-3.3):* Evaluates RMS amplitude ($> 8,000$ in original draft, recalibration required), fundamental pitch ($f_0 > 300\text{ Hz}$ via autocorrelation), and Zero-Crossing Rate ($\text{ZCR} > 0.3$) with 2-of-3 voting to discard normal conversational speech before invoking neural networks.
  4. *Tier 3 (YAMNet Classifier, FR-3.4):* Heavyweight deep learning inference is triggered only when anomalous acoustic energy passes Tiers 1 and 2.
  *Critical Technical Finding:* Our empirical acoustic audit on 1,306 real clips revealed that the hardcoded Tier 2 RMS threshold of 8,000 int16 (~-12.2 dBFS) erroneously discarded 92% to 95% of real distress clips and 100% of UrduSER distress clips, because median distress RMS is ~2,338 int16 (~-23 dBFS). Recalibration to an evidence-based threshold (~1,500 int16) is required. Furthermore, physical phone runtime latency has not yet been benchmarked on ARM hardware."

### Q3: "Why choose Late Fusion over Early Feature Concatenation?"
* **Defense:** "Sensory modalities fail independently in real-world mobile environments:
  * A phone inside a thick handbag muffled against acoustic input still experiences severe acceleration spikes from a struggle or fall.
  * A user shouting for help while sitting in a car has clear acoustic signals but static motion sensors.
  Early fusion concatenates feature vectors into one model, where one degraded channel corrupts the entire prediction. Late fusion keeps the motion and acoustic classifiers decoupled ($Threat = W_1 \cdot s + W_2 \cdot a$), enabling dynamic context-adaptive re-weighting and robust single-modality fallback."

### Q4: "How do you prove your cross-validation results aren't memorizing specific voices?"
* **Defense:** "Standard random K-Fold splits suffer from severe *speaker leakage*, where identical speakers appear in both training and test sets, artificially inflating test accuracy. We solved this using a **Group-Stratified 5-Fold Partition**:
  * Every actor/speaker (across CREMA-D, RAVDESS, SEMOUR+, UrduSpeech) was assigned a unique global `group_id`.
  * We designed a greedy bin-allocation algorithm followed by local swap optimization (Seed 11) that achieved equal fold sizes (4,458 clips each).
  * Zero leakage is demonstrated conclusively by the group-overlap test (`test_zero_group_leakage`), which verifies that exactly 0 speaker groups are shared across folds."

### Q5: "How does the pipeline handle audio clipping and exemptions?"
* **Defense:** "Standard audio clipping checks reject files where sample peaks reach saturation ($\ge 0.999$) for more than $0.001$ ($0.1\%$) of the clip. However, applying this blanket rule across diverse acoustic corpora discarded valid high-arousal audio from key datasets.
  We configured an explicit dataset exemption list in `config.py`: `CLIP_EXEMPT_DATASETS = ["semour", "urduser", "urdu_dataset_master", "audioset_scream"]`. The fraction of clipped samples (`clip_frac`) is measured and recorded for every clip in both manifests. This exemption recovered **688 clips**, resulting in a final QC rejection total of 1,692 clips (1,307 low SNR, 323 clipped, 62 too short)."

### Q6: "Why is the Normal class capped at 40% in your training manifest?"
* **Defense:** "In raw environmental datasets like UrbanSound8K and ESC-50, non-threat sounds represent over $53\%$ of the total data. Training deep neural networks on predominantly Normal data biases the decision boundary toward the majority class, causing dangerous false negatives (missed distress events). By subsampling ambient audio down to 800 balanced clips, we reduced the Normal fraction to $36.93\%$, satisfying our proposal's Section 10 cap ($\le 40\%$) and enforcing high sensitivity toward Distress."

### Q7: "What if an attacker grabs the phone and cancels the alert?"
* **Defense:** "We designed a **Two-Stage Confirmation Window with a Dead Man's Switch PIN (FR-6.3)**:
  * Stage 1 (0–10s) is completely silent with discreet haptic vibration, allowing the user to abort accidental triggers unnoticed.
  * Stage 2 (10–20s) activates an intense acoustic siren and camera strobe.
  * To abort the countdown, the user must enter a secret 4-digit Dead Man's Switch PIN. If an attacker snatches the phone, they cannot dismiss the alert by merely tapping 'Cancel', ensuring autonomous dispatch proceeds without interruption."

### Q8: "What happens if the phone camera is covered by clothing or the pocket?"
* **Defense:** "The camera verification subsystem (Module 7) is engineered with **strict fail-safe semantics**. It spends a maximum of 2–3 seconds attempting to detect threats via MobileNet SSD. If the lens is occluded, lighting is zero, or camera permissions fail, the system **never aborts or delays** the SOS. The dispatch pipeline proceeds immediately with GPS and audio telemetry."

### Q9: "Why separate Stage 1 and Stage 2 fine-tuning?"
* **Defense:** "Urdu-specific distress recordings are rare and precious. If mixed into the initial 30,000-clip external dataset, the model would overfit on the tiny Urdu slice while training on general audio.
  In Stage 1, YAMNet learns broad acoustic distress representations across 10 diverse public datasets. In Stage 2, the network is calibrated specifically on the authentic Urdu distress corpus. This two-stage transfer learning pipeline prevents catastrophic forgetting and maximizes Urdu phonetic sensitivity."

### Q10: "What if the user is in a basement with zero internet connectivity?"
* **Defense:** "First, all AI inference is $100\%$ on-device and requires zero connectivity. Second, for alert delivery (Module 8), while Firebase Cloud Messaging (FCM) via internet is primary, if backend acknowledgment is not received within 60 seconds, the Android telephony layer automatically falls back to direct SMS cellular broadcast containing cached GPS coordinates."

### Q11: "What was discovered in the Step 1B audit, and what is deployed for Stage 1?"
* **Defense:** "Our technical audit proved that naive end-to-end fine-tuning (Step 1B) suffered from probability saturation and false-alarm regression ($w=1.3$). The reported UrduSER distress recall increase was also shown to be a single-speaker artifact.
  The corrected current candidate keeps YAMNet frozen and uses a validated ridge head. It achieved **73.2984% pooled macro-F1**, **73.5529% pooled accuracy**, and **100% FP32/FP16 real-clip class agreement**. Its FP16 model is 6.178 MB and host mean latency is 13.73 ms.
  At 5% Normal false-alarm rate, distress recall is 42.87%, so the proposal target is not currently met and is not claimed as achieved."

---

## 4. SheAlert vs. Existing Safety Systems

| Feature | Standard Safety Apps (e.g. bSafe, Life360) | Hardware Panic Buttons | SheAlert (Our System) |
|---|:---:|:---:|:---:|
| **Trigger Mechanism** | Manual button tap / screen unlock | Physical button press | **Fully Autonomous (Passive Motion + Mic)** |
| **Incapacitation Protection** | ❌ Fails under panic / restraint | ❌ Fails if button snatched | ✅ **Operates without victim touch** |
| **Acoustic Intelligence** | ❌ None | ❌ None | ✅ **Urdu Distress + Screaming Detection** |
| **Battery Optimization** | ❌ Drains fast if continuous | N/A (Dedicated battery) | ✅ **3-Tier Cascade + Geofencing** |
| **Coercion Resistance** | ❌ Can be cancelled by attacker | ❌ Attacker throws away device | ✅ **Dead Man's Switch PIN (FR-6.3)** |
| **Network Resilience** | ⚠️ Internet dependent | ⚠️ Proprietary cellular / Bluetooth | ✅ **On-Device AI + FCM with SMS Fallback** |

---

## 4b. Android App Demo (final app, 2026-12-22)

- App: `shealert_android/` (native Kotlin). Demo on the phone with **Test mode on** (SOS shown and logged, not sent).
  Sensitivity **Standard** (default), countdown 30 s.
- Show: start protection on Home → **Demo** card:
  - *Shout* → "Are you safe?" **rings and vibrates**, 30 s → enter the PIN (counted as a false alarm).
  - *Strong scream* → the same check, but 15 s → let it run out → **SOS** → stop it with the PIN → the timeline
    shows the "I'm safe" text.
  - *Shout in 10 s (lock the phone)* → tap, lock the phone (or put it in a pocket) → after 10 s it wakes up and rings
    over the lock screen.
  - Finish on the **Activity** tab (checks, false alarms, SOS, timeline).
- Safe zone (only at High sensitivity): *Struggle* inside a zone is skipped; outside it asks "Are you safe?".
- Say why it asks first: "The phone tests (18-22 Dec) showed false alarms from talk and from stairs. So no automatic
  alarm sends an SOS by itself: it rings and asks, like fall and crash detection on phones. If she can't answer,
  the SOS goes after 15-30 s."
- Do not quote emulator or demo numbers as results. The accuracy numbers are from simulated streams. The phone
  use so far is too short to give a false-alarm rate.

## 4c. Motion model numbers (2026-12-15; motion `outputs/findings.md` 22-24)

All numbers are for people the model never saw in training; the alarm setting was chosen on the other 5 people.
Always say the false-alarm rate with the catch rate.

| Motion model (alone) | Threats caught | Falls caught | Everyday false alarms/h |
|---|---|---|---|
| Forest (motion_rf_v2, in the app) | 69.4 % | 96.1 % | 7.6 |
| LSTM | 71.7 % | 57.8 % | 5.1 |
| **LSTM + data augmentation** | **81.7 %** | **94.5 %** | **5.2** |

- Say: "Data augmentation raised the LSTM from 71.7 % to 81.7 % of threats at the same false-alarm level, and it was
  better for 5 of our 6 people."
- If asked why the app still uses the forest: "Inside the full sound + motion system the augmented LSTM still gives
  1.69 false SOS per hour against 0.04 with the forest, because it reacts to everyday movement in a kameez. More
  everyday recordings in kameez are the next step; then we re-test and switch."

## 5. Quick Codebase Tour for Panel Review

If the panel asks to inspect the actual code:
* **Taxonomy & Paths:** [`shealert_audio_pipeline/config.py`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/config.py)
* **Signal Processing & Clipping Math:** [`shealert_audio_pipeline/utils.py`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/utils.py)
* **Dataset Consolidation & Subsampling:** [`shealert_audio_pipeline/consolidate.py`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/consolidate.py)
* **Combinatorial Fold Optimization:** [`shealert_audio_pipeline/analysis/find_balanced_split.py`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/analysis/find_balanced_split.py)
* **Automated Unit & Integration Tests:** [`shealert_audio_pipeline/tests/test_manifest.py`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/tests/test_manifest.py)
* **Verified Split Summary:** [`shealert_audio_pipeline/output/corpus_summary.txt`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/output/corpus_summary.txt)
