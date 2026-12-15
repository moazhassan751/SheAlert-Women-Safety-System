# SheAlert explained: what it is, what we built, what is true

**Status date:** 2026-12-09 (main at commit `574877c`, 189 tests passing).
**Purpose:** one place that explains the whole audio side of the project from zero, plus an honest audit. Every number comes from a saved result file; the file is named so you can open it.

---

## 1. The idea in one minute

SheAlert is an **Android safety app** (a working prototype). It listens in the background and senses phone movement, notices danger, asks "Are you safe?" for a few seconds, and if you don't answer with your PIN, sends an SOS with your location.

What exists today in this repository:

| Part | State |
|---|---|
| **Audio detector** (Python research + trained models + Kotlin code for Android) | Built and tested on a laptop. Not run on a phone. |
| **Motion detector** (`shealert_motion_pipeline/`, by teammates) | Data processing + models; motion_rf_v2 forest chosen for the app. With data augmentation (2026-12-15) the LSTM alone reaches 81.7 % of threats at about 5 everyday false alarms/h, but it still gives too many false SOS inside fusion, so the app keeps the forest (motion `findings.md` 24). Joined to audio in a simulated fusion study (`docs/FUSION_AND_PHONE_RESULTS.md`). |
| **Fusion, "Are you safe?" countdown, SOS** | Tiered fusion chosen on simulated streams; built into the app. |
| **Android app** (`shealert_android/`, native Kotlin) | **Built (2026-12-14)**: audio judge + motion forest on the phone, contacts, safe zones (GPS), SOS by SMS with a map link, statistics. Tested on the emulator only, **not yet on a real phone**. |
| **Backend, Firebase** | **Not built** (the app works offline and sends SMS directly). |

So the project's strongest, best-measured part is the **audio detector**. Most of what follows is about that; the app is in `shealert_android/README.md`.

---

## 2. Words you will see

| Word | Plain meaning |
|---|---|
| **YAMNet** | A Google model that turns 3 seconds of sound into a list of 2,048 numbers (an *embedding*) describing how it sounds (scream, speech, dog bark...). We never change YAMNet ("frozen"). |
| **Head / Ridge** | A tiny classifier that reads those 2,048 numbers and picks one of 3 classes: **Distress**, **Aggression**, **Normal**. Ridge is the simplest kind and the one we ship (6 MB on the phone). |
| **Whisper** | OpenAI's speech recogniser. It understands *words*. We use its "encoder" numbers (not the text) as extra features, and tried it as a keyword spotter. |
| **Macro-F1** | One score (0-100 %) for a 3-class classifier that treats all classes equally. Higher is better. |
| **CI (confidence interval)** | The range a number could honestly be, e.g. `63.1 [55.9, 69.8]`. A wide range means "not sure". |
| **Fold / speaker-disjoint** | We split people, not clips: nobody who is in training is ever in testing. Otherwise the model just recognises voices. |
| **Frozen test set (fold 0)** | 14 speakers, 255 clips we never train on or tune on. Scored once per final candidate. |
| **Validation** | The set used for *choosing* settings. Test is only for the final report. |
| **Stream / window** | Continuous listening: the phone cuts audio into 3-second windows every 0.5 s and checks each. |
| **False alarms per hour (FA/h)** | How often it wrongly fires. A phone that fires 10 times an hour gets uninstalled. |
| **Event recall** | Of the real emergencies, how many were caught. |
| **Simulated stream** | We build a long fake recording: our phrases placed at random times inside real background noise. It is **not** a real phone test. |
| **Tier 1 / 2 / 3** | The three cheap-to-expensive gates in the cascade (section 3). |
| **TFLite** | The format that lets a model run on Android. |
| **Kaggle notebook** | Free cloud computer. We use it for long jobs (a few hours). |

---

## 3. How the audio detector works

```
Microphone
  -> noise reduction                     (cascade/noise_reduction.py)
  -> Tier 1: is a voice present?         (cascade/tier1_vad.py, WebRTC voice detector)
  -> Tier 2: DSP rules on pitch/energy   (cascade/tier2_rules.py; we found it blocks most real distress, not used as a gate)
  -> Tier 3: YAMNet -> Ridge head        (models/yamnet_classifier.py)
  -> alarm rule: k of the last n windows above a threshold, then 10 s quiet
  -> "Are you safe?" countdown -> SOS    (Kotlin: EmergencyConfirmationManager, SosPayloadBuilder)
  -> late fusion with phone motion       (fusion/late_fusion.py; not tested with real motion data)
```

**The newer continuous-listening models** (experiments 3-5, by our teammate Mahad Jokhio) replace the Tier 3 step: a model trained on *continuous audio* (windows cut from long simulated streams, labelled by what they contain) using **YAMNet numbers + Whisper-tiny encoder numbers** together, judged by a Ridge and a small neural net voting, with 3-window smoothing. Lives in `custom/stream_whisper.py`, `custom/stream_boost.py`, `custom/two_stage.py`. A laptop microphone demo is `demo/live_listen.py`.

---

## 4. The data

| Data | What it is | Where |
|---|---|---|
| **Public** | About 22,000 clips from CREMA-D, RAVDESS, SEMOUR+, UrduSpeech, UrduSER, ESC-50, UrbanSound8K, AudioSet screams. 21,889 used for the benchmark; 340 ambiguous UrduSpeech clips are quarantined, not hidden. | `audio data set fyp/` (not in git); splits in `output/verified_splits.csv` |
| **Custom (ours)** | 1,238 clips from 72 speakers saying "bachao", "madad karo", "choro mujhe", shouting, normal talk. Fold 0 = the frozen test set. All test clips were recorded in a quiet room. | `audio data set fyp/custom dataset/` (not in git: voices) |
| **RealWorld-Urdu** | 76 internet clips with no Distress; a "does it work on strangers" check. | `audio data set fyp/RealWorld-Urdu/` |
| **Noise pool** | ESC-50/UrbanSound8K noise, split by file into train/val/test so test noise is never seen in training. | `kaggle_custom/package/noise_pool/` |

---

## 5. Folder map

| Folder / file | What it does |
|---|---|
| `CLAUDE.md` | Short project rules + current best models. Read first. |
| `docs/CUSTOM_URDU_PROGRESS_REPORT.md` | **The main report** of everything since the first model. |
| `CHANGELOG.md` | Every change with before/after numbers and evidence. |
| `docs/CURRENT_MODEL_STATUS.md` | Official numbers for the public-data model (Stage 1). |
| `docs/WORK_LOG.md`, `FYP_60_PERCENT_IMPLEMENTATION_PLAN.md` | History and the FYP scope plan. |
| `AUDIT_REPORT.md`, `CODE_REVIEW.md` | The review that found the bugs we fixed. |
| `RECORDING_PROTOCOL.md`, `SPEAKER_RERECORD_PROTOCOL.md` | How to record more data / re-record the test through a phone. |
| `shealert_audio_pipeline/cascade/` | Tier 1, Tier 2, noise reduction, mic monitor, cascade engine. |
| `shealert_audio_pipeline/models/` | YAMNet + head definition. |
| `shealert_audio_pipeline/fusion/` | Late fusion of audio, motion and context. |
| `shealert_audio_pipeline/custom/` | **All experiments on our own data** (extraction, heads, augmentation, streams, Whisper). |
| `shealert_audio_pipeline/head_experiments.py` | The public-data head benchmark (Ridge 73.30 %, ensemble E2 75.05 %). |
| `shealert_audio_pipeline/experiment_protocol.py`, `provenance.py` | The one shared threshold/calibration code; the recorder of split hashes and versions. |
| `shealert_audio_pipeline/analysis/` | Verification and side studies (Kotlin parity, alert rules, TFLite checks). |
| `shealert_audio_pipeline/android_handover/` | Kotlin classes and the integration guide for the Android developer. |
| `shealert_audio_pipeline/output/` | Results, split files, trained TFLite models (git-ignored: `cached_embeddings/`). |
| `shealert_audio_pipeline/tests/` | The 189 automated tests. |
| `kaggle_custom/` | Package builder, notebooks 01-05, and downloaded Kaggle results. |
| `shealert_motion_pipeline/` | Motion data (phyphox recordings), windowing, models, TFLite LSTM. |
| `shealert_android/` | **The Android app** (Kotlin): build, emulator and use in its `README.md`. |
| `docs/FUSION_AND_PHONE_RESULTS.md` | Fusion study, phone audio design, app status. |
| `result_kaggle/`, `kaggle_step1b_retry/` | The rejected YAMNet fine-tuning run. History only. |

---

## 6. What we did, in order (with the numbers)

1. **Stage 1 (before this work):** public data only. Frozen YAMNet + Ridge = **73.30 %** Macro-F1 (public benchmark). Best ensemble E2 = 75.05 %. YAMNet fine-tuning was tried and rejected.
2. **Audit and code review.** Found: the Android classifier would **crash** on the first inference (wrong output shape); Android Tier 2 did not match Python; duplicated threshold code; two old experiments (E3, E5) had bugs and are invalid. All fixed and tested. `AUDIT_REPORT.md`
3. **Reproducibility.** Every result now records its split hash, cache hash, seeds and library versions; the code refuses a cache whose hash doesn't match.
4. **Does the public model work on our Urdu clips? No.** 41-43 % Macro-F1 on our frozen test, Aggression almost never recognised.
5. **Custom pipeline + Kaggle notebooks 01-02.** Training on our own recordings (custom-only Ridge): **63.1 %** [55.9, 69.8] on the clean test, 58.6 % moderate noise, 50.2 % hard noise.
6. **Notebooks 03-05: continuous listening.** The clip model catches almost nothing in a stream (it fired on background noise). We tried and *rejected*: Tier 2 gate, a 4th "Background" class, hard negatives, smarter alarm rules. **Stream-style training** (notebook 05) was the first real gain: 38.9 % at about 16 FA/h.
7. **Whisper (Mahad Jokhio's branch, now merged).**
   - Whisper features joined to YAMNet: clean test **97.2 %** [93.5, 99.6]; hard noise 84.5 %.
   - Whisper as a keyword spotter: **rejected** on validation.
   - Experiment 3 (two-stage), 4 (one model on every window), 5 (harder practice audio + two judges + smoothing).
8. **Motion pipeline (Hunain Ahmed's merge).** Data processing and models: weak (section 8).
9. **Fusion study and Android app (2026-12-12 to 12-14).** Tiered fusion (strong scream, or sound and struggle together → SOS; one sign alone → "Are you safe?") gives 0.04 false SOS per hour against 1.50 for audio alone on simulated streams. The app runs the experiment-5 judge (one 22.6 MB FP16 TFLite, 100 % class agreement with Python) and the motion forest on the phone; built and tested on the emulator. `docs/FUSION_AND_PHONE_RESULTS.md`

---

## 7. Results at a glance

**Single clips, frozen custom test (Macro-F1 %, 95 % CI):**

| Model | Clean | Moderate noise | Hard noise | RealWorld-Urdu |
|---|---|---|---|---|
| Public only (old) | 43.4 [39.8, 47.3] | 36.0 | 33.4 | 25.6 |
| Custom only, Ridge | 63.1 [55.9, 69.8] | 58.6 | 50.2 | 37.5 |
| YAMNet + Whisper | **97.2 [93.5, 99.6]** | 92.5 | 84.5 | 40.1 (no clear gain) |

**Continuous listening, simulated test streams (2.67 h, 72 emergencies):**

| Detector | Emergencies caught | False alarms |
|---|---|---|
| Notebook 03 clip model | 0-3 % | at most about 1/h |
| Notebook 05 stream-trained | 9.7 % / 38.9 % | about 1/h / 16/h |
| Experiment 3 two-stage + Whisper | 26.4 % / 68.1 % | about 1/h / 16/h |
| Experiment 4 (YAMNet + Whisper, every window) | 50 % / 75 % | 0.38/h / 0.75/h |
| **Experiment 5 (best)** | **62.5 %** [50.3, 73.6] / **80.6 %** [69.5, 88.9] | **0 in 2.67 h** / 1.88/h (5 alarms) |

Files: `kaggle_custom/results_phase4/`, `shealert_audio_pipeline/output/whisper_compare_tiny/`, `output/stream_boost/`, `output/stream_whisper/`, `output/two_stage/`.

---

## 8. Audit: what to trust and what to be careful about

**Verified in this audit**
- All **189 tests pass** on merged `main`.
- The headline numbers were re-read from the saved result files and match the reports (experiment 5: 45 of 72 events at 0 false alarms; clean 97.24 %; hard noise 84.47 %).
- The frozen test fold is protected by code and tests (hash check, speaker-leak guards). No audio or recording is tracked in git.

**Things that weaken the strongest claims (say these before anyone asks)**
1. **The 97.2 % is partly the model recognising our scripted sentences.** Every sentence appears in training and test (new speakers, same words). The authors' own check lowers the gain from +36.7 to +28.9 points. On the only truly unscripted data (RealWorld-Urdu, 76 clips) there is **no clear gain** (40.1 vs 37.5). Real-world accuracy is unknown.
2. **The same simulated test streams were used for notebooks 03-05 and experiments 3-5.** Each candidate is chosen on validation, but later experiments were designed after seeing earlier test results. The final numbers are therefore a little optimistic. A fresh test (re-recorded through a phone, or new live recordings) is needed to confirm them.
3. **The test is small:** 72 emergencies, 2.67 hours. "0 false alarms" only proves the rate is below about 1.4 per hour (upper bound of the CI). 62.5 % really means somewhere between 50 % and 74 %.
4. **Simulated, not live.** Real phones have different microphones, handling noise, phone-in-pocket muffling and hours of ordinary life. Nothing has been measured on a phone.
5. **Whisper's cost on a phone is unmeasured.** On the laptop CPU Whisper-tiny was 316 ms per 3 s window against 20 ms for YAMNet (about 15x slower); its encoder is 15 MB at FP16. The app now runs it (YAMNet + Whisper-tiny encoder + judge as one 22.6 MB FP16 TFLite, 60-100 ms per window on the laptop CPU), but its time and battery cost on a real phone are still unmeasured.
6. **The app has run only on an emulator.** It compiles, its 15 Kotlin unit tests pass and every screen was checked on an Android 15 emulator, but the emulator has no real microphone or movement. The old `android_handover/` Kotlin files are superseded by `shealert_android/`.
7. **Motion is weak:** random forest 3-class Macro-F1 about 0.59, Normal-vs-threat about 0.71, threat recall 0.79-0.85 but Normal recall only 0.64-0.69; one person's folds (S05) have threat recall 0.20. CNN/LSTM were not better than the forest. It has not been fused with audio.

**Housekeeping problems found (documents fixed on 2026-12-09 unless noted)**
- Stale test counts (110 in `README.md` and the progress report, 82 in `SHEALERT_PROJECT_QUICK_OVERVIEW.md`): corrected to 189. The quick overview's two "not present" items (motion LSTM, false alarms per hour) were corrected too.
- `docs/CURRENT_MODEL_STATUS.md` had no mention of Whisper: section 12 added. `CLAUDE.md` priorities updated.
- Still open: seven overlapping overview files sit in the repo root (`SHEALERT_*.md`, `FINAL_REPORT.md`, `CUSTOM_PIPELINE_STATUS.md`). Only the quick overview was checked; trust `CLAUDE.md` and `docs/CUSTOM_URDU_PROGRESS_REPORT.md`.
- Explained, not an error: the old public-model number appears as 41.3 % (Phase 0, the shipped head, whole-clip normalising) and 43.4 % (notebook 02, retrained public Ridge, phone-style windows). They are two different public-only models.
- Still open: 16 earlier commits carry a `Co-Authored-By: Claude` line (12 mine, 4 from the Whisper branch). `.git` is 308 MB because model binaries (`.tflite`, `.keras`, `.h5`) are tracked.

---

## 9. What is NOT built or NOT decided

- Backend and Firebase delivery (the app sends SMS directly).
- A release: the prototype app runs the experiment-5 judge, but **releasing it needs explicit team approval.**
- A real-phone test of any kind (latency, battery, microphone, real SMS, false alarms in daily life).
- Joining motion and audio with real, synchronised recordings (the fusion study pairs them in simulation).
- The "confirm before sending" countdown as a product decision (recommended: it makes a few false alarms per hour acceptable).

---

## 10. How to run things (from the repo root)

| Goal | Command |
|---|---|
| Run all tests | `py -3.12 -m pytest -q` |
| Public benchmark | `py -3.12 shealert_audio_pipeline/head_experiments.py` |
| Laptop live demo | `py -3.12 shealert_audio_pipeline/demo/live_listen.py --help` |
| Check a fresh setup | `py -3.12 _handoff/setup_check.py` (needs the handoff zip) |
| Long experiments | Kaggle: follow `kaggle_custom/README.md` |
| Android app (build, emulator, install) | `shealert_android/README.md` |

---

## 11. What you can honestly say at the evaluation

- "We built a three-tier audio cascade with a frozen YAMNet and a 6 MB Ridge head; public benchmark **73.30 %** Macro-F1."
- "On our own Urdu recordings, training on them lifted accuracy from about 43 % to **63 %**; adding Whisper features reached **97 %** on new speakers, with the scripted-sentence caveat."
- "In simulated continuous listening, the best detector caught **62.5 %** of emergencies with no false alarm in 2.7 hours and **80.6 %** at about 2 false alarms per hour. This is a simulation chosen on validation data, not yet a phone test."
- "The Android app runs the audio and motion models offline with a tiered alarm: a strong scream, or sound and struggle together, sends an SOS; one sign alone asks 'Are you safe?' first. It is tested on an emulator; real-phone measurements are next."
- Do **not** say: "works on a phone" (until it has been tested on one), "97 % in the real world", "no false alarms", or cite 75.97 %, 75.79 %, 87.52 %, 44.67 % or 8.46 MB.

---

## 12. Next steps (ranked)

1. Re-record the frozen test through a phone (`SPEAKER_RERECORD_PROTOCOL.md`) to get an honest non-simulated number.
2. Collect new live recordings: consented normal-life audio for false alarms per hour, and unscripted emergency phrases from unseen speakers.
3. Install the app on a real phone; measure the judge time per check, battery per hour and real false alarms per hour (the app shows them in Activity).
4. Decide, as a team, whether to release the experiment-5 app (export, parity check and integration are done).
5. Fix the stale documents (section 8) and decide what to do about the Claude co-author lines.
