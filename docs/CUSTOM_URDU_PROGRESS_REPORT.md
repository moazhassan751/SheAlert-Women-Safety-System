# SheAlert audio module: progress report on the custom Urdu data (December 2026)

**Status date:** 2026-12-10
**Scope:** Module 3, audio distress detection. It covers everything done since the Stage 1 public-data model (`docs/CURRENT_MODEL_STATUS.md`): an audit and code review, bug fixes, a pipeline for our own Urdu recordings, four Kaggle runs, a real-time (stream) evaluation, a local YAMNet + Whisper comparison and a continuous-listening model that checks every window (section 5.7).
**Rule used throughout:** every number below comes from a saved result file listed in section 9. Bad numbers are reported, not hidden.

---

## 1. Summary

| Question | Answer |
|---|---|
| Does the old public-data model work on our own Urdu recordings? | **No.** 43.4 % Macro-F1 on our frozen test set. It almost never recognises Aggression (12 %). |
| Does training on our own recordings fix that? | **Yes, for single clips:** **63.1 %** Macro-F1 [95 % CI 55.9–69.8] on the clean test and 50.2 % in hard noise. The model is tiny: 12 KB head, 0.02 ms. |
| Does adding Whisper (a speech recogniser) help? | **Yes, on our recordings:** **97.2 %** [93.5–99.6] on the clean test and 84.5 % in hard noise, from speakers it never heard. Part of this is recognising our scripted sentences, and on 76 internet clips there is no clear gain. Whisper is about 15× slower than YAMNet, so on a phone it can only double-check (section 4.1). |
| Can it listen continuously on a phone and raise alarms? | **In simulation, now yes; on a phone, not yet tested.** The best detector (section 5.8) catches **62.5 %** of emergencies [50–74] with **no** false alarm in 2.7 h of test audio. At the medium setting it catches **80.6 %** [70–89], with 5 false alarms and 92 % of alarms real. Before Whisper: 4 % and 38 % (section 5.6). Loud background noise lowers recall. |
| Has anything been changed in the Android app? | The Kotlin files had two crash/parity bugs, now fixed. **Nothing has been compiled or tested on a phone.** No new model has been shipped; that needs team approval (section 6). |

What we can honestly claim for the 60 % evaluation:

- A working clip classifier on our own Urdu data, with a +20 point gain over the public model.
- With Whisper features added: 97.2 % on the same test (new speakers, same scripted sentences), with the limits in section 4.1.
- Continuous listening in simulation: from 4 % to **62.5 %** of emergencies caught at the strict setting with no false alarm, and 80.6 % at the medium setting. Chosen on validation and scored once on new speakers (sections 5.7–5.8).
- Live-device testing is the **next phase**.

---

## 2. Where we started

- **Stage 1 model (public data only):** frozen YAMNet embeddings (2048-d, 3 s at 16 kHz) feeding a Ridge classifier, with 3 classes: Distress, Aggression, Normal. Public cross-validation score: **73.30 %** Macro-F1. It is shipped as a 6.18 MB FP16 TFLite model.
- **Our custom dataset:**
  - 1,238 clips from 72 speakers, recorded by the team in Urdu ("bachao", "madad karo", "choro mujhe", shouting, normal talk);
  - split by speaker into 5 folds in `dataset_splits.csv`;
  - **fold 0 is the frozen test set:** 14 speakers, 255 clips (112 Distress, 75 Aggression, 68 Normal). It is never trained on, tuned on or augmented, and it is scored once per final candidate.
- **RealWorld-Urdu:** 76 clips from the internet, with no Distress clips, used only as an out-of-distribution check.

---

## 3. What we did, in order

### 3.1 Audit and code review (`AUDIT_REPORT.md`, `CODE_REVIEW.md`)

We read the whole pipeline against its documentation and saved results.

- **Android Kotlin bugs (fixed):**
  - `SheAlertAudioClassifier.kt` read the model output in the wrong shape and would have **crashed on the first inference**;
  - `AudioCascadeManager.kt`'s Tier 2 rules (RMS / zero-crossing / pitch) did not match the Python version.

  Both are fixed and checked against the Python by `analysis/tier2_kotlin_parity.py`. They are not yet compiled or run on a phone.
- **Duplicated maths (fixed):** two different copies of the "threshold at a given false-alarm rate" and temperature-scaling code existed. Both now live in one place (`experiment_protocol.py`).
- **Reproducibility (added):** every result file now records the data split SHA-256, the cache hash, the seeds and the library versions (`provenance.py`). The code refuses to use a cache whose hash doesn't match.
- **Old results declared invalid:** the earlier E3 (noise augmentation) and E5 (source weighting) experiments had bugs. Noise was not resampled, and the weights did not average to 1. Do not cite them.
- **The old augmentation script has a test-leakage trap:** with `--fold`, the "training" set can include the test fold. The old run happened not to use it (0 test copies, verified). It also used no real background noise. It is left untouched; the new pipeline replaces it.

### 3.2 Checks before training (Phase 0)

- **Dataset integrity:** the manifest and splits match exactly (1,238 clips). No speaker is in two folds, and every file exists.
  - All 255 test clips were recorded in the quiet room, so the clean test says nothing about noise. That is why noisy test sets and streams were added.
- **Zero-shot public model on our test set:** 41.3 % Macro-F1, 9.3 % Aggression recall, 23.5 % of Normal clips called Distress. **Custom training is necessary.**
- **Preprocessing:**
  - Normalising each window separately (as the phone does) instead of the whole clip changes almost nothing: 99.4 % of predictions are identical. It is adopted everywhere.
  - Padding short clips matters a lot, so it was chosen on validation: zero padding won (52.4 vs 51.7 native, 49.3 noise; this difference is within noise).
- **Tier 2 rule filter:** on real recordings it passes **only 7.5 % of Distress windows**. Placed in front of the classifier, it would block most real distress.

### 3.3 New custom-data pipeline (`shealert_audio_pipeline/custom/`)

| File | What it does |
|---|---|
| `custom_data.py` | Loads our dataset and checks the frozen test fold by SHA-256 and speaker list. Fails loudly on any test-speaker leakage. |
| `preprocessing.py` | The **single** audio contract shared by training and the phone: centre 3 s, then pad, then peak-normalise per window. |
| `noise_pool.py` | Real background noise (ESC-50 + UrbanSound8K, vocal and threat sounds excluded), split by file into train 470 / val 94 / test 94. Test noise is never heard in training. |
| `augment_v2.py` | Real noise at 0–20 dB SNR, room echo, phone-mic band (300–3400 Hz), clipping and dropouts, at levels 0/20/30/50/100 %. It cannot augment the test fold. |
| `extract.py` | Resumable YAMNet embedding extraction (runs on Kaggle). |
| `heads.py` | Ridge (`FastRidgePath`: identical to scikit-learn but 7.4× faster), logistic regression, MLP. |
| `experiments.py` | The Phase 4 grid: training data × augmentation level × head. Chosen on **validation only**; the test is scored once, with speaker-bootstrap confidence intervals. |
| `stream_sim.py` | Simulated continuous audio: phrases + background noise, scored every 0.5 s like the phone. Reports Distress event recall and false alarms per hour. |
| `background_class.py` | Experiment: a 4th "Background" class. |
| `hard_negatives.py` | Experiment: add noise-only windows to training, labelled Normal. |
| `rerecord_score.py` | Scores the "re-recorded test" (clips played through a speaker and recorded by the phone; protocol in `SPEAKER_RERECORD_PROTOCOL.md`). |
| `verify_augmentation_v2.py` | Checks leakage, per-level counts, class balance and noise separation. |

Tests: `shealert_audio_pipeline/tests/test_custom_pipeline.py` and the later `test_whisper_*`, `test_two_stage.py`, `test_stream_*` and `test_live_listen.py`. **The full suite (all test files) passes: 189 tests** (checked 2026-12-09 on merged `main`).

### 3.4 Kaggle runs (`kaggle_custom/`)

All training ran on Kaggle (Python 3.13, TensorFlow 2.21, scikit-learn 1.6.1). Each notebook first checks every package file against a SHA-256 manifest.

| Notebook | What it did | Result folder |
|---|---|---|
| 01 | Embeddings for clean, augmented, noisy-validation, noisy-test and RealWorld-Urdu clips | Kaggle output (`cache_custom_v1`) |
| 02 | Public reference, padding choice, full model grid, one test scoring | `kaggle_custom/results_phase4/` |
| 03 | Simulated streams, Tier 2 on/off, Background-class experiment | `kaggle_custom/results_phase5/` |
| 04 (twice) | Hard-negative experiment; the second run saved per-window scores and the full recall-vs-false-alarm curve | `results_hardneg/`, `results_hardneg_latest/` |

Sanity check: the public Ridge reference reproduced at **73.31 %** on Kaggle against the official 73.30 %, so the Kaggle environment is trustworthy.

---

## 4. Results on single clips (notebook 02)

Frozen test set fold 0, scored once. Macro-F1 % with a 95 % speaker-bootstrap CI.

| Model | Clean test | Moderate noise | Hard noise | RealWorld-Urdu |
|---|---|---|---|---|
| Public data only (old) | 43.4 [39.8–47.3] | 36.0 [28.6–43.0] | 33.4 [27.9–37.5] | 25.6 [19.2–32.6] |
| **Custom only, Ridge (chosen)** | **63.1 [55.9–69.8]** | **58.6 [50.8–65.5]** | **50.2 [43.4–56.2]** | **37.5 [29.4–44.9]** |
| Public + custom, MLP ×3 | 60.4 [52.0–68.3] | 50.8 [43.6–57.2] | 44.4 [38.6–48.9] | 34.6 [26.4–41.5] |

- **Custom training gives about +20 points** over the public model (CIs don't overlap).
- **Custom only vs public + custom: no clear difference** (CIs overlap). The rule is to prefer the simplest model within noise:

  | | Custom only (Ridge) | Public + custom (MLP ×3) |
  |---|---|---|
  | Parameters | 6,147 | 542,467 |
  | FP16 size | 12 KB | 1,060 KB |
  | Head latency (laptop CPU, not a phone) | 0.02 ms | 89 ms |

- **Chosen model:** custom data only, Ridge (alpha 1000, class-balanced), trained with 100 % augmentation, zero padding.
- **Augmentation:** adds about 2–5 points on noisy validation sets (CI above 0). Clean scores are unchanged.
- **As an alarm on clips:** with the threshold set on validation for 5 % false alarms, it catches **61.6 %** of Distress clips, with **2.9 %** of Normal test clips falsely alarmed and 86 % precision.
- **Weak spots:**
  - Aggression in hard noise: 29 % recall.
  - Normal is often called Aggression: 26 of 68 Normal clips.
  - RealWorld-Urdu has no Distress clips, so it can't measure distress detection.

### 4.1 YAMNet + Whisper features (2026-12-06, local run; details in `CHANGELOG.md`)

**What we did:**
- Whisper is a speech recogniser. Its encoder output for the same 3 s window (768 numbers) was joined to the YAMNet embedding (2,048 numbers).
- The same Ridge search as above was run on validation.
- The rule, fixed in advance: use the joined features only if the 95 % CI of the validation gain is above 0.
- Result: +36.7 [34.0–39.3] validation points, so the frozen test was scored once.

| Frozen test, Macro-F1 % | YAMNet only (section 4) | YAMNet + Whisper |
|---|---|---|
| Clean | 63.1 [55.9–69.8] | **97.2 [93.5–99.6]** |
| Moderate noise | 58.6 [50.8–65.5] | **92.5 [84.5–97.6]** |
| Hard noise | 50.2 [43.4–56.2] | **84.5 [78.3–89.1]** |
| RealWorld-Urdu | 37.5 [29.4–44.9] | 40.1 [32.2–47.5] (no clear difference) |

**As an alarm** (clean test, threshold from validation):

| | YAMNet only | YAMNet + Whisper |
|---|---|---|
| Distress clips caught | 61.6 % | **98.2 %** |
| Normal clips falsely alarmed | 2.9 % | **1.5 %** |

**How to read it:**
- **Part of the gain is sentence recognition.**
  - Every scripted sentence appears in every fold, including the test fold.
  - When each Aggression/Normal sentence is kept out of training (validation check), YAMNet + Whisper drops from 92.6 to 83.1, and YAMNet from 56.0 to 54.2.
  - The gain shrinks from +36.7 to +28.9 [26.6–31.3] but stays clear.
  - Distress phrases were not held out.
- **No clear gain on real internet clips.** Aggression there is still missed about 2 times in 3.
- **Cost:**
  - Whisper tiny takes 316 ms per window on the laptop CPU, against 20 ms for YAMNet.
  - Its encoder has 7.6 M parameters (15 MB at FP16).
  - Neither figure has been measured on a phone.
  - It fits as a second stage that checks only the windows the cheap model flags (experiment 3), not as an always-on model.
- **Not shipped.** Nothing in the app has changed.

### 4.2 Whisper keyword check: rejected (2026-12-06, validation only; details in `CHANGELOG.md`)

**Idea:** let Whisper write down what was said, and raise the alarm if the text contains "bachao", "madad", "help" or "chhodo" (in Latin, Urdu or Hindi script).

**How it was judged:**
- Dev folds 1–4 only, against the YAMNet + Whisper model of section 4.1.
- The adoption rule was fixed before the run.
- The frozen test was not used, because the idea failed on validation.

| Validation clips | Keyword check alone | YAMNet + Whisper model, same false alarms |
|---|---|---|
| Clean | 28 % of emergencies caught | **98 %** |
| Hard noise | 6 % | **52 %** |

- **Adding the keyword check to the model gains nothing.** At 5 % false alarms the change is −0.2 points [−0.7, 0.0] on clean and +0.2 [0.0, 0.7] on hard noise.
- **Why:** Whisper tiny rarely writes the Urdu alarm words correctly. "Bachao" was recognised only 4 % of the time, "madad karo" 28 %, "choro mujhe" 32 % and "help" 54 %.
- **Cost:** it is also slower, 0.7–0.8 s per window on the laptop.
- **Keep instead:** Whisper as a sound-feature extractor (sections 4.1 and 5.6).

---

## 5. Results on continuous audio (notebooks 03–05)

**Setup:**
- Simulated streams: our phrases at random times and volumes over real background noise. The noise comes from the validation or test noise files, never the training ones.
- Scoring matches the phone: a 3 s window every 0.5 s, the Tier 1 voice detector, an alert when k of the last n windows pass a threshold, then 10 s of silence.
- The threshold is fitted on **validation** streams and then applied to the test streams.
- Labelled **"SIMULATED, not a live-device test"** in every file.

### 5.1 Notebook 03: the chosen clip model fails in streams
- Distress event recall was **0 %**. The validation fit ended at a threshold of 0.998, meaning the model never fires, so the "0 false alarms per hour" values are **not** a success.
- **Cause:** windows containing **only background noise scored higher for Distress than real distress speech** (median 0.58 vs 0.50). The phone boosts every window to full volume, and the model had only ever seen speech. Window-level separation AUC was **0.36**, worse than chance.
- **Tier 2 on** (0.4–2.5 % of windows pass): at most 4.8 % recall, at 4–12 false alarms per hour. Tier 2 does not help.
- **Background class (4 labels):** validation recall 0. It does not help, and the label set was not changed.

### 5.2 Notebook 04: hard negatives (noise-only windows labelled Normal)

Validation:

| Noise windows added | 0 | 250 | 750 | 1500 | 3000 |
|---|---|---|---|---|---|
| AUC, Distress vs noise windows (0.5 = chance) | **0.37** | 0.73 | 0.80 | 0.83 | **0.85** |
| Clip Macro-F1, clean (validation) | 65.5 | 61.9 | 61.7 | 60.2 | 60.5 |
| Clip Macro-F1, hard noise (validation) | 51.5 | 43.7 | 40.7 | 39.6 | 35.3 |

Frozen test streams: 2.7 h, 72 Distress events. Each operating point is fitted on validation; all amounts are reported and none was picked from test.

| False alarms allowed per hour | 0 added | 250 added | 750 added |
|---|---|---|---|
| 1 | 0 % caught | 2.8 % | 0 % |
| 5 | 0 % | 6.9 % (5.3 FA/h) | 8.3 % (1.5 FA/h) |
| 10 | 0 % | 15.3 % (9.8 FA/h) | 15.3 % (3.0 FA/h) |
| 30 | 4.2 % (24 FA/h) | 38.9 % (25.9 FA/h) | 36.1 % (22.9 FA/h) |

- **Fixed:** the noise confusion (AUC 0.37 → 0.85).
- **Not fixed:** usable alarms. At most about 3 % of Distress is caught at ≤ 1 false alarm per hour, and about 15 % at 3–10 per hour.
- **Cost:** clip accuracy drops by 4–16 points, so **hard negatives were not adopted.** The pre-declared validation guard (clip F1 may drop at most 1.5 points) rejected every amount.

### 5.3 Why streaming is hard: offline analysis of the saved window scores
- After hard negatives, the remaining false alarms come mostly from **normal speech** (102 of the 200 most Distress-like windows), then noise (68) and aggression (30).
- Real distress phrases look weak inside a stream: only about 20 % of Distress events produce even one window in the top 1 % of non-distress windows.
- **It is not the voice detector:** Tier 1 passes 97–98 % of Distress windows.
- **It is not mainly the noise level:** with quiet background (−45 dBFS), the figure is still only 22.5 %.
- **The core limit:** one hour has about 7,200 windows. One false alarm per hour means the model may be wrong on only about **1 window in 10,000**. A 3-class clip classifier at about 63 % accuracy cannot do that, and no threshold or smoothing rule can get around it.

### 5.4 Notebook 05: stream-style training (the first real gain in streams)
We trained the Ridge head on windows cut from simulated **training** streams (folds 1–4 only), where phrases sit at random positions among talk and noise, instead of on neat centred clips. The candidate was chosen on validation streams. Test streams: 72 Distress events over 2.67 h.

| Test streams | Old clip model | Stream-trained model |
|---|---|---|
| Distress events caught at about 0–1 false alarms/h | 0 % | **7–10 %** (CI up to 19 %) |
| Distress events caught at about 16–24 false alarms/h | 4.2 % | **38.9 %** [27.6, 51.1] |
| Distress vs noise separation (AUC) | 0.33 | 0.79 |
| Clip Macro-F1 (clean test) | **63.1 %** | 33.4 % |

- **The good news:** the train/use mismatch was real. Fixing it multiplies stream recall several times over.
- **The catch:** the stream model loses the ability to tell Normal speech from Aggression; Normal recall falls to 3 %. It has turned into a "something vocal is happening" detector.
- **What follows:** use both models together. The stream model listens continuously as a cheap first stage, and the 63.1 % clip model decides whether it was really Distress. This is experiment 3 (section 7). Neither model is changed in the app yet.

### 5.9 Experiment 6: more varied practice audio, five networks voting (2026-12-10; details in `CHANGELOG.md`)

**What changed** (no new recordings):
- 8 h more simulated practice audio with wider changes on every class alike:
  - voices higher or lower and faster or slower;
  - phone-mic clipping, dropouts and echo;
  - louder backgrounds, and phrases closer together.
- Five small neural networks plus the Ridge model voting.
- Also tried: counting confusing windows extra. That was not chosen.

**How it was judged:** chosen on validation and scored once on the frozen test streams.
- Validation score: 73.6 against experiment 5's 71.47. The adoption bar was 73.47, so it passed narrowly.
- The experiment 5 reference was reproduced exactly inside the grid (68.9).

| Frozen test streams (2.67 h, 72 emergencies) | Experiment 5 | Experiment 6 |
|---|---|---|
| **Strict:** emergencies caught | **62.5 %** | 58.3 % [46.1–69.8] |
| Strict: false alarms / precision | **0 / 100 %** | 1 / 97.7 % |
| **Medium:** emergencies caught | **80.6 %** | 79.2 % [68.0–87.8] |
| Medium: false alarms / precision | **5 / 92.3 %** | 6 / 90.6 % |
| **Loose:** emergencies caught | 88.9 % | 88.9 % |
| Loose: false alarms / precision | **16 / 80.7 %** | 28 / 70.5 % |
| 3-second pieces correctly labelled (speech, 3 classes) | 83.6 % | **87.6 %** |

**Result:**
- **No gain in alarms.** The validation gain did not hold on the frozen test. The new model labels single 3-second pieces better, but it raises the same or slightly worse alarms, with more false alarms at the loose setting.
- **Experiment 5 stays the laptop demo's default.** It is equal or better on alarms, and it is 5× smaller: 1 network instead of 5.
- Experiment 6 is available with `--detector mix`.
- **Not shipped.**
- **What this shows:** changing the practice audio and the judges has reached its limit on these recordings. The next real gains need new information: a stronger Whisper model, or real shouted or screamed recordings (section 7).

### 5.8 Experiment 5: harder practice audio, two judges voting, smoothing (2026-12-07; details in `CHANGELOG.md`)

**What changed** (no new recordings):
- 8 h more simulated practice audio with louder backgrounds, and pitched-up, faster voices on half the clips of every class.
- A small neural network and the Ridge model voting together.
- The Distress % is averaged over the last 1.5 s.

**How it was judged:** chosen on validation (71.47 against 68.75), then scored once on the frozen test streams.

| Frozen test streams (2.67 h, 72 emergencies) | Experiment 4 | **Experiment 5** |
|---|---|---|
| **Strict:** emergencies caught | 50.0 % | **62.5 % [50.3–73.6]** |
| Strict: false alarms / precision | 1 / 97.3 % | **0 / 100 %** |
| **Medium:** emergencies caught | 75.0 % | **80.6 % [69.5–88.9]** |
| Medium: false alarms / precision | 2 / 96.5 % | 5 / 92.3 % |
| **Loose:** emergencies caught | 90.3 % | 88.9 % [79.3–95.1] |
| Loose: false alarms / precision | 10 / 86.8 % | 16 / 80.7 % |
| Strict, loud background | 32.4 % | **51.4 %** |

- **Better at the strict and medium settings.** It pays with a few more false alarms at medium.
- **The differences are within the uncertainty** of a 72-event test.
- **The laptop demo uses this model by default.**
- **Not shipped.**

### 5.7 Experiment 4: one YAMNet + Whisper model on every window, trained on continuous audio (2026-12-07; details in `CHANGELOG.md`)

**What changed from experiment 3:**
1. **Whisper runs on the 3 s window alone,** without 27 s of padding. That is 13× faster (about 30 ms instead of 330–390 ms per window on the laptop), with almost the same features (cosine similarity 0.97–0.98).
2. **So it can check every voice window.** Stage 1 no longer throws emergencies away.
3. **The YAMNet + Whisper model is trained on continuous-style audio.** Phrases sit at random moments among noise and other speech, as in notebook 05: 8 h of simulated audio from dev folds 1–4, plus 8 h more from new seeds. Before, it learned from neat, centred clips.

**How it was judged:**
- The adoption rule was declared before the run.
- Validation streams only; the local rebuild reproduced notebook 05's training windows exactly.
- The model scored **68.75** against **34.48** for experiment 3, so it was adopted.
- The frozen test streams were then scored once.

| Frozen test streams (2.67 h, 72 Distress events, new speakers) | Experiment 3 (two-stage) | **Experiment 4** |
|---|---|---|
| Strict setting (validation 1 false alarm/h) | 4.2 % [0.9–11.7], 0 false alarms | **50.0 % [38.0–62.0]**, 1 false alarm (0.4/h) |
| Validation 5/h setting | 26.4 % [16.7–38.1], 3 false alarms (1.1/h) | **62.5 % [50.3–73.6]**, 1 false alarm (0.4/h) |
| Validation 10/h setting | 37.5 % [26.4–49.7], 9 false alarms (3.4/h) | **75.0 % [63.4–84.5]**, 2 false alarms (0.75/h) |
| Validation 30/h setting | 68.1 % [56.0–78.6], 42 false alarms (15.8/h) | **90.3 % [81.0–96.0]**, 10 false alarms (3.75/h) |

**Limits:**
- **Background loudness matters.** At the strict setting it catches 69 % [51–83] over the quieter background (−45 dBFS) but 32 % [18–50] over the louder one (−30 dBFS).
- **The test produced fewer false alarms than validation** (for example 0.75/h against 10/h on validation at the 10/h setting). Real false-alarm rates are uncertain:
  - the Normal and Aggression sentences are the same scripted sentences in every fold;
  - the noise comes from a limited pool;
  - new words and new noises in real life will likely cause more false alarms than measured here.
- **The streams are simulated,** and the recordings are mostly calm, not screams (about 5 % of Distress clips reach scream-range pitch).
- **Cost:** YAMNet plus Whisper on every voice window, about 4,500 windows per hour of test audio at about 30 ms each on the laptop. That is less Whisper time than experiment 3 needed, but it has not been measured on a phone.
- **Not shipped.** The laptop demo (`demo/live_listen.py`) now uses this model by default.

### 5.6 Experiment 3: two-stage detector with the YAMNet + Whisper confirmer (2026-12-06; details in `CHANGELOG.md`)

**How it works:**
- The cheap stream-trained model (section 5.4) listens all the time.
- Only the windows it flags go to the YAMNet + Whisper clip model (section 4.1), which confirms Distress.
- Everything was chosen on validation streams, and the frozen test streams were scored once.
- Check first: the local streams reproduce notebook 05's validation numbers exactly.

| Test streams (2.67 h, 72 Distress events) | Stream model alone | **Two-stage with Whisper** |
|---|---|---|
| Caught at about 1 false alarm/h | 9.7 % [4.0–19.0] | **26.4 % [16.7–38.1]** |
| Caught at about 3 false alarms/h | — | **37.5 % [26.4–49.7]** |
| Caught at about 16 false alarms/h | 38.9 % [27.6–51.1] | **68.1 % [56.0–78.6]** |
| Caught at 0 false alarms in 2.67 h (strictest setting) | 0 % | 4.2 % [0.9–11.7] |

- **About 3× more emergencies caught at the same false-alarm level.** This is the first clear gain in continuous listening.
- **The YAMNet-only confirmer adds nothing.** The gain comes from Whisper.
- **Cost:** Whisper runs on about a quarter of the voice windows, about 1,170 per hour of audio and 0.39 s each on the laptop CPU. Not measured on a phone.
- **Limits:**
  - Very strict settings (≤ 1 false alarm per hour) still catch little.
  - The streams are simulated.
  - A live laptop demo (speaker to microphone, 8 Distress clips) caught 2 of 8 at the 10/h setting with no false alarms, and 4 of 8 at the 30/h setting with 4 false alarms.
  - Most misses happen in the first stage, which is now the bottleneck.

### 5.5 Review of 2026-12-06 (details in `CHANGELOG.md`)
- **The threshold search was too coarse for low false-alarm budgets.** It stopped at the 99.9th percentile of window scores.
  - Re-fitted on the saved notebook-04 **validation** scores, recall rises by up to 4.5 points (750 negatives: 3.2 → 4.5 % at 1 FA/h; 10.9 → 15.4 % at 10 FA/h).
  - Fixed for future runs. The published test numbers above were not re-scored.
  - The conclusion stands: continuous listening is not yet usable.
- **The simulated reverb is much harsher than a real room** (direct-to-reverberant ratio about −24 to −30 dB, against roughly +10 to −5 dB for a phone at 0.3–2.5 m). The moderate and hard noise scores in section 4 include it.

---

## 6. Decisions

**Taken:**

| Decision | Evidence |
|---|---|
| Use **custom-only Ridge** as the clip-model candidate | Best validation score; no clear difference from the MLP; 90× smaller |
| Per-window peak normalisation everywhere (the phone rule) | 99.4 % identical predictions |
| Zero padding | Chosen on validation |
| Do **not** use Tier 2 as a hard gate in front of the classifier | Passes 7.5 % of distress; no stream benefit |
| Do **not** add a 4th Background class | No validation benefit |
| Do **not** adopt hard negatives | Clip accuracy drops; still no usable stream recall |
| Do **not** use the stream-trained model alone | Big stream gain (38.9 % vs 4.2 %) but clip F1 33.4 %: candidate first stage only |

**Pending, need the team:**
1. **Ship custom-only Ridge to the app (Phase 6)?** This means a TFLite export with FP32/FP16 parity checks, a validation threshold, softmax temperature, and removing the old uncalibrated "Distress + Aggression ≥ 0.50" rule. It needs explicit approval.
2. **"Confirm before sending" in the app** (recommended): on an audio trigger the phone vibrates and asks "Are you safe?" with a 10–15 s countdown, and the SOS is sent only if not cancelled. A false alarm then costs one tap. This makes a few checks per hour acceptable, which is the range where recall becomes meaningful (about 15 %+).
3. **Remove or redesign Tier 2 in `AudioCascadeManager.kt`.**
4. **Whisper on the phone?** Only as a second-stage confirmer (section 4.1), and only after experiment 3 and a speed and size measurement on the phone.

---

## 7. Next steps (ranked)

1. **Re-recorded test.** Play 60 frozen test clips through a speaker and record them on the demo phone at 0.5 m and 2.5 m, quiet and noisy. The playlist generator and scorer are ready; see `SPEAKER_RERECORD_PROTOCOL.md`.
2. **Two-stage detector (experiment 3).** The stream-trained model raises a candidate and the clip model confirms Distress. Everything is chosen on validation streams. Notebook 05 showed that each stage fixes the other's weakness. **Done (section 5.6)** with the YAMNet + Whisper confirmer: about 3× the stream recall. **Superseded by experiment 4 (section 5.7):** the gate is removed, and one YAMNet + Whisper model trained on continuous audio checks every window (50 % at about 0.4 false alarms per hour on the test streams). **Next:** test on a phone, and real recordings with real background noise and shouting. Experiment 5 (section 5.8) is the best so far. Experiment 6 (section 5.9) showed that more simulated variety and more judges no longer help; the next gain needs a stronger Whisper (base) or real shouted recordings.
3. **Keyword spotting** for the actual alarm phrases. Detectors built for fixed phrases reach much lower false-alarm rates than general sound classifiers. This is an architecture change for after the 60 % demo, and it needs more phrase recordings (`docs/STAGE2_FIELD_COLLECTION_PROTOCOL.md`).
4. **Live-device recording** for the final submission (`RECORDING_PROTOCOL.md`): consented normal-life audio for false alarms per hour, plus phrases from speakers not in the dataset.
5. **Android:** compile the fixed Kotlin, run the TFLite model on the phone, and measure real latency and battery.

---

## 8. Rules we followed (please keep them)

- **Never tune on the frozen test fold 0.** Choose everything (model, threshold, temperature, amounts) on validation.
- **Score the test once per final candidate,** and report every scored candidate.
- **Report confidence intervals.** If they overlap, say "no clear difference", not "better".
- **Report accuracy, size, latency and false alarms per hour together.**
- **Prefer the simplest model** within noise.
- **Never modify the original audio,** `splits.csv`, `verified_splits.csv` or the official `center_3s` caches.
- **Superseded numbers must not be cited:** 75.97 %, 75.79 %, 87.52 %, 44.67 %, 8.46 MB, and the old E3/E5 results.

---

## 9. Where everything is

| What | Path |
|---|---|
| This report | `docs/CUSTOM_URDU_PROGRESS_REPORT.md` |
| Detailed change log, all numbers | `CHANGELOG.md` |
| Phase 0 findings and ranked improvements | `CUSTOM_PIPELINE_STATUS.md` |
| Audit, code review | `AUDIT_REPORT.md`, `CODE_REVIEW.md` |
| Custom pipeline code | `shealert_audio_pipeline/custom/` |
| Tests | `shealert_audio_pipeline/tests/test_custom_pipeline.py` (run `pytest` from the repo root) |
| Kaggle package builder, notebooks, how-to | `kaggle_custom/build_package.py`, `kaggle_custom/notebooks/`, `kaggle_custom/README.md` |
| Clip results (notebook 02) | `kaggle_custom/results_phase4/` (`test_results.json`, `selection.json`, `val_grid.csv`, `level_curve.png`) |
| Chosen model weights (Ridge folded into one dense layer) | `kaggle_custom/results_phase4/models/custom_only_ridge_dense.npz` |
| Stream results (notebook 03) | `kaggle_custom/results_phase5/` |
| Hard-negative results and window scores (notebook 04) | `kaggle_custom/results_hardneg_latest/` (first run: `results_hardneg/`) |
| YAMNet + Whisper code and tests | `custom/whisper_extract.py`, `custom/whisper_compare.py`, `tests/test_whisper_features.py` |
| Best continuous-listening detector (section 5.8), full statistics | `custom/stream_boost.py`, `custom/stream_stats.py`, `output/stream_boost/` (models not in git) |
| Experiment 6, varied audio + five networks (section 5.9, no alarm gain) | `custom/stream_mix.py`, `output/stream_mix/` (models not in git); statistics in `output/stream_boost/full_test_stats.json` |
| Continuous-listening model on every window (section 5.7) | `custom/stream_whisper.py`, `output/stream_whisper/` (head weights in `models/`, not in git) |
| Two-stage detector (section 5.6) and laptop live demo | `custom/two_stage.py`, `output/two_stage/`, `demo/live_listen.py` |
| Whisper keyword check (section 4.2, rejected) | `custom/whisper_keywords.py`, `output/whisper_keywords_tiny/keyword_results.json` |
| YAMNet + Whisper results (local run, section 4.1) | `shealert_audio_pipeline/output/whisper_compare_tiny/` (`val_summary.json`, `test_results.json`, `val_grid.csv`) |
| Re-recording and live-recording protocols | `SPEAKER_RERECORD_PROTOCOL.md`, `RECORDING_PROTOCOL.md` |
| Kotlin (fixed, not yet compiled) | `shealert_audio_pipeline/android_handover/kotlin/` |

**Not in git (too large or private):**
- the Kaggle package and zip, which contain copies of the voice recordings;
- MLP `.keras` files and the hard-negative feature file;
- the local feature caches (`output/cached_embeddings/`) and the YAMNet + Whisper head weights (`whisper_compare_tiny/models/*.npz`).

Rebuild the package with `py -3.12 kaggle_custom/build_package.py --with-yamnet`. Re-download the large files from the Kaggle notebook outputs.
