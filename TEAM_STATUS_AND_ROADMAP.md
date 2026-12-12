# SheAlert: team status and roadmap

**Date:** 2026-12-11  **Branch:** `audio/whisper-two-stage` (GitHub)  **Audience:** the whole team (audio, motion, Android)
**Purpose:** one place that says what is done, how well it works, what failed, and what to do next, in priority order.
**Rule for every number here:** it comes from a saved result file in the repository (paths in section 9). Weak results are reported as weak.

---

## 1. The project in one paragraph

SheAlert listens to the phone's microphone (and, later, its motion sensors) and raises an emergency alert when it hears distress.
The audio side is a **cascade**: a cheap voice check, then YAMNet (a frozen sound model) and Whisper-tiny (a speech model) turn every
3-second window into numbers, and a small **judge** (Ridge + a few small neural networks) says Distress, Aggression or Normal.
An alarm needs several windows in a row to agree, so one noisy second cannot trigger it. A PIN countdown then lets the user cancel before the SOS is sent.

## 2. Status at a glance

| Part | State | Evidence level |
|---|---|---|
| Public-data audio model (Ridge on YAMNet) | **Done, validated** | Cross-validation on public clips, 73.30 % macro-F1 |
| Custom Urdu audio data and pipeline | **Done** | Speaker-disjoint, frozen test fold |
| Continuous listening (alarms on a live stream) | **Works in simulation; best model chosen** | Simulated streams only, **not phone-tested** |
| Laptop live demo (microphone) | **Done, runs on a second laptop with the zips** | Demo, not a measurement |
| Motion (struggle, forced movement, fall) | **Data + final LSTM (TFLite) done; accuracy moderate** | Leave-one-subject-out: Normal-vs-threat 0.81, 4-class 0.69 macro-F1 |
| Late fusion (audio + motion) | Code exists; **not trained or tested on real paired data** | None |
| PIN countdown + SOS payload | Kotlin classes exist; **never compiled or run on a phone** | None |
| Android app, background service, SMS / Firebase | **Not done** (not in this repository) | None |
| Physical phone benchmarks (speed, battery) | **Not done** | None |

The honest summary: **the audio model is far better than at the start, but everything so far is laptop and simulation.** The biggest
open risk is that nothing has been measured on a real phone in real surroundings.

## 3. What has been done

### 3.1 Audio, in order

1. **Stage 1, public data.** Frozen YAMNet, 2048 numbers per window (mean + max), StandardScaler, Ridge. Three classes.
   **73.30 %** macro-F1, 6.18 MB (FP16), 13.7 ms per window on a laptop CPU, 100 % FP32/FP16 agreement on 100 real clips.
   Public data were de-duplicated and checked for speaker leakage; 340 ambiguous clips were quarantined, not relabelled.
2. **Audit and code review (Dec 5).** Bugs fixed in the Kotlin handover (wrong output buffer, Tier 2 not matching Python), one shared
   threshold/temperature code path, run provenance recorded.
3. **Custom Urdu pipeline.** Our own recordings, **speaker-disjoint folds**; fold 0 is frozen as the test set and never tuned on.
4. **Clip tests.** The public model scores only **43.4 %** on our recordings. Training on ours: **63.1 %** [55.9, 69.8].
   Adding Whisper features: **97.2 %** [93.5, 99.6] on the clean test, 84.5 % in hard noise. This is partly the model learning our
   scripted sentences; on 76 internet clips Whisper gave no clear gain.
5. **Streams (the real use case).** A clip model fails when it listens continuously (about **4 %** of emergencies caught).
   Training on stream-style audio and adding Whisper fixed most of that. Results on the frozen simulated test streams
   (2.67 h, 72 emergencies; recall with 95 % interval, false alarms, and how often an alarm is real):

| Experiment | Strict setting | Medium setting | Loose setting |
|---|---|---|---|
| 4: stream-trained YAMNet + Whisper | 50.0 % [38.0, 62.0], 1 false alarm | 75.0 % [63.4, 84.5], 2 | 90.3 %, 10 |
| **5: harder audio + Ridge/MLP vote + smoothing (default in the demo)** | **62.5 % [50.3, 73.6], 0 false alarms, 100 % real** | **80.6 % [69.5, 88.9], 5 (1.88 per hour), 92.3 % real** | **88.9 % [79.3, 95.1], 16 (6 per hour), 80.7 % real** |
| 6: varied audio + 5-network vote | 58.3 % [46.1, 69.8], 1 | 79.2 % [68.0, 87.8], 6 | 88.9 %, 28 (70.5 % real) |

   Experiment 5 is the best detector. Experiment 6 raised the validation score (71.5 to 73.6) but **not** the test result, so it was not adopted.
6. **Live laptop demo** (`demo/live_listen.py`): microphone or recording, medium setting by default.
7. **Hand-off tooling:** `shealert-live-demo.zip` (models), `shealert-experiment-caches.zip` (optional), `check_live_demo.py`, `docs/LIVE_DEMO_SETUP.md`.

### 3.2 Motion (Modules 1-2, data side)

- 226 phyphox recordings put on a common 50 Hz grid, with QC, windowing, leave-one-subject-out folds and augmentation (`shealert_motion_pipeline/`).
- First baselines (3 classes, raw features): Normal-vs-threat macro-F1 RF about 0.71, LSTM 0.69 to 0.70, CNN 0.64 to 0.65.
- Final setup D (4 classes incl. MobiAct Fall, rotation-invariant input, balanced class weights, findings.md sections 14-16):
  Normal-vs-threat macro-F1 **LSTM 0.808**, CNN 0.812, RF 0.792; 4-class 0.687 / 0.695 / 0.678; Fall recall LSTM about 0.90.
  About 23 % of MobiAct everyday walking windows are flagged as a threat by the LSTM, so motion never alerts alone.
  Per person it is uneven: threat recall about 1.0 for four subjects but 0.20 and 0.46 for two.
- Tested and found **not useful**: augmentation (same score), using the calm start of struggle recordings as "Normal", adding UCI HAR as extra Normal data.
- Saved models: `models/motion_lstm_v1` (deployment, 323 kB `.tflite`, matches Python on 800 windows) and `models/motion_rf_v1` (backup). See `outputs/findings.md`.
- Smoothing over 3 windows (teammate's run, `findings.md` 19-21): LSTM 4-class F1 0.687 -> 0.707, Fall recall 0.90 -> 0.95. Everyday motion still gives
  about 24 false threat alerts per hour at 81 % detection, or about 7 per hour at 62 %: **motion alone has no good alarm setting**, so it is a signal
  for audio + motion fusion, not an alarm. How the app feeds the model: `shealert_motion_pipeline/docs/app_integration.md`.
- Alarm rules and model averages on full streams (`findings.md` 22, nested selection): a seed-averaged RF that alerts at p(not Normal) >= 0.9 catches
  69 % of threat recordings and 96 % of falls at 4.6 false alarms per hour of MobiAct everyday motion (today's every-window rule: about 150/h).
  Own kameez-pocket Normal still gives 24-98 false alarms/h, so motion stays a fusion signal.

### 3.3 Android handover

Five Kotlin classes in `shealert_audio_pipeline/android_handover/kotlin/` (cascade, classifier, fusion, confirmation/PIN, SOS payload).
The app itself is not in this repository.

## 4. What did not work (please do not repeat)

| Tried | Result |
|---|---|
| YAMNet fine-tuning (layers 13/14) | 66.96 %, worse than Ridge; rejected |
| Whisper keyword spotting for "bachao", "madad karo", "choro mujhe", "help" | Whisper-tiny writes them correctly only 4 %, 28 %, 32 % and 54 % of the time; rejected |
| More simulated variety and five-network voting (experiment 6) | No gain on the frozen test |
| Counting "confusing" windows extra (hard-example weights) | Lower validation score (70.8 against 72.3) |
| Raising the pitch of Distress clips only | Teaches "high voice = danger"; more false alarms |
| Motion augmentation, UCI HAR extra data, calm-segment Normal | No gain (motion `findings.md`) |

**Why audio accuracy has stopped rising:** the Distress recordings are **calm voices, not screams** (checked). Distress and normal talk sound alike, so no
training trick can fully separate them. More simulated variety has hit that ceiling; the next gain needs **new information** (section 5, items 3 and 4).

## 5. What to do next (priority order)

| # | Task | Why | Effort | Done when |
|---|---|---|---|---|
| 1 | **"Confirm before sending" alert design.** Use the loose setting (about 89 % of emergencies) with a 10-second "Are you safe? Tap to cancel" countdown before the SOS is sent. | A false alarm then costs one tap, not a wrong SOS. Gets high recall without new data. | Low (design + app) | Countdown works; cancel stops the SOS; documented |
| 2 | **Real-world test.** Play 60 frozen test clips through a speaker and record on the demo phone at 0.5 m and 2.5 m, quiet and noisy (`SPEAKER_RERECORD_PROTOCOL.md`); log real false alarms per hour from consented everyday audio. | All numbers so far are simulated; this replaces them with evidence. | Medium | Recall and false alarms per hour measured on the phone |
| 3 | **Record real distress.** Real shouted and screamed "bachao", "madad karo", "choro mujhe" from new speakers, with consent (`docs/STAGE2_FIELD_COLLECTION_PROTOCOL.md`). Keep new speakers out of training; add them to the held-out set. | The only fix that makes the model itself better at telling distress from normal talk. | Medium (people's time) | At least 100 to 200 new clips; retrain; score on held-out speakers |
| 4 | **Whisper base** (bigger speech model). Needs a fresh 140 MB download (the local copy is corrupt). | Whisper gave the biggest jump before; may add a few points. | Low to medium (about 3 h compute) | Beats experiment 5 on validation by more than 2 points, then scored once on the test |
| 5 | **Android integration** of the approved Ridge model plus the PIN/SOS flow; measure speed and battery on at least one phone. Whisper on the phone only as a second check, and only after it is measured. | Nothing has run on a phone yet. Shipping needs explicit team approval. | High | Foreground service runs; latency and battery measured |
| 6 | **Motion + late fusion.** More Normal subjects on the same phone placement, subject-disjoint evaluation, then a simple rule: alert only when audio and motion agree. | Two independent checks agreeing is much rarer by accident than one; the weak motion result needs better data first. | High | Subject-disjoint score reported honestly; fusion tested on paired recordings |
| 7 | **Keyword spotting** for the real alarm phrases (after the presentation). | Fixed-phrase detectors reach much lower false-alarm rates. | High | Needs phrase recordings from item 3 |

**Before the 14 December presentation (the plan's date), in this order:** items 1 (design and mock-up), the demo script and screenshots, and a rehearsal of the
laptop demo on the medium setting. Items 2, 3 and 5 are the "next phase" and should be presented as planned, not as done.

## 6. What we can and cannot claim

**Can say:** a working audio detector with documented numbers; a +20 point gain on our own Urdu data over the public model; continuous listening
in simulation catches 62.5 % of emergencies with no false alarm (strict) and 80.6 % at medium, from new speakers; every choice was made on validation and the test was scored once.

**Must not say:** that it works on a phone, that it has a false-alarm rate per hour in real life, that it detects screams, or any of the superseded
numbers 75.97 %, 75.79 %, 87.52 %, 44.67 % and 8.46 MB. The test has only **72 emergencies**, so every recall has a wide interval (about plus or minus 10 points).

## 7. Working rules (please keep them)

- Frozen test fold 0: never tune on it; score it once per final candidate.
- Never modify, rename, re-encode or delete audio; never edit `splits.csv`, `verified_splits.csv` or `dataset_splits.csv`.
- Never commit audio, caches, cached training windows, zips, `_handoff/` or any file over about 10 MB. Small trained models (`*_dense.npz`, `*_scaler.npz`, `.keras`, `.tflite`) and their settings JSON ARE committed (see `CLAUDE.md`, "What to commit").
- Phase 6 (shipping a model to the app) needs explicit team approval.
- Ask before installing, deleting, committing or pushing. Report bad numbers; do not hide them.

## 8. How to run it

```
git pull origin audio/whisper-two-stage
pip install -r shealert_audio_pipeline/requirements.txt          # now includes openai-whisper and torch
# extract shealert-live-demo.zip at the repository root, then:
python shealert_audio_pipeline/demo/check_live_demo.py           # must print READY
python shealert_audio_pipeline/demo/live_listen.py --mic         # medium setting (Windows)
# Keras note: the .keras network files were saved with Keras >= 3.16. If loading fails with
# "quantization_config", run: pip install "keras>=3.16" (a venv is safest).
python shealert_audio_pipeline/demo/live_listen.py --wav file.wav
pytest                                                           # 10 tests need the public datasets
```
Details: `docs/LIVE_DEMO_SETUP.md`.

## 9. Where things are

| What | Where |
|---|---|
| Full audio report (all results, decisions) | `docs/CUSTOM_URDU_PROGRESS_REPORT.md` |
| Chronological change log | `CHANGELOG.md` |
| Validated public model status | `docs/CURRENT_MODEL_STATUS.md` |
| Remaining scope and honest-claim rules | `FYP_60_PERCENT_IMPLEMENTATION_PLAN.md` |
| Best detector (experiment 5) and its full statistics | `shealert_audio_pipeline/custom/stream_boost.py`, `output/stream_boost/` |
| Experiments 4 and 6 | `custom/stream_whisper.py`, `custom/stream_mix.py` |
| Motion findings | `shealert_motion_pipeline/outputs/findings.md` |
| Android handover | `docs/ANDROID_INTEGRATION_GUIDE.md`, `shealert_audio_pipeline/android_handover/` |

## 10. Decisions the team still has to make

1. **Alert policy:** which setting to ship (strict = fewer false alarms, medium = balance, loose = most emergencies) together with the confirm-and-cancel countdown.
2. **Recording effort:** who records the real shouted phrases, and when. This decides how much better the audio can still get.
3. **Whisper on the phone:** allowed only as a second check, or not at all, once speed and battery are measured.
4. **Merge** the branch into `main` (main already holds experiment 5; this branch adds experiment 6, the setup fixes and these documents).
