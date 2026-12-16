# SheAlert: team status and roadmap

**Date:** 2026-12-16  **Branch:** `main` on GitHub (commit `1e682d5`)  **Audience:** the whole team (audio, motion, Android)
**Purpose:** one place that says what is done, how well it works, what failed, and what to do next, in priority order.
**Rule for every number here:** it comes from a saved result file in the repository (paths in section 9). Weak results are reported as weak.

---

## 1. The project in one paragraph

SheAlert listens to the phone's microphone and feels its motion sensors, and raises an emergency alert when it detects distress.
The audio side is a **cascade**: a cheap voice check, then YAMNet (a frozen sound model) and Whisper-tiny (a speech model) turn every
3-second window into numbers, and a small **judge** (Ridge + a small neural network) says Distress, Aggression or Normal. The motion side
is a random forest (`motion_rf_v2`) that spots struggles and falls. A **tiered fusion** rule decides: a strong audio alarm, or audio and
motion agreeing, sends the SOS at once; a single weaker signal only asks "Are you safe?" with a PIN countdown.

## 2. Status at a glance

| Part | State | Evidence level |
|---|---|---|
| Public-data audio model (Ridge on YAMNet) | **Done, validated** | Cross-validation on public clips, 73.30 % macro-F1 |
| Custom Urdu audio data and pipeline | **Done** | Speaker-disjoint, frozen test fold |
| Continuous listening (alarms on a live stream) | **Done in simulation; experiment 5 chosen** | Simulated streams only, **not phone-tested** |
| Laptop live demo (microphone) | **Done; runs on both laptops** | Demo, not a measurement |
| Motion (struggle, forced movement, fall) | **Done: motion_rf_v2 in the app; augmented LSTM tested** | Held-out people; 69.4 % threats, 96.1 % falls at 7.6 everyday false alarms/h |
| Fusion (audio + motion) | **Done in simulation: tiered rule chosen** | Simulated pairing; false SOS 1.50/h (audio alone) to **0.04/h** (tiered) |
| Audio model for the phone (TFLite) | **Done** | 22.6 MB FP16, 100 % class agreement with Python |
| Android app (`shealert_android/`) | **Built and tested on the emulator** | 15 Kotlin tests; every screen checked on the emulator; **no real phone yet** |
| Real-phone measurements (speed, battery, real false alarms) | **Not done** | None |

The honest summary: **every part now exists and works end to end, but only on a laptop, in simulation and on an emulator.**
The biggest open risk is still that nothing has been measured on a real phone in real surroundings.

## 3. What has been done

### 3.1 Audio, in order

1. **Stage 1, public data.** Frozen YAMNet, 2048 numbers per window (mean + max), StandardScaler, Ridge. Three classes.
   **73.30 %** macro-F1, 6.18 MB (FP16), 13.7 ms per window on a laptop CPU, 100 % FP32/FP16 agreement on 100 real clips.
2. **Audit and code review (Dec 5).** Kotlin handover bugs fixed, one shared threshold code path, run provenance recorded.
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
| **5: harder audio + Ridge/MLP vote + smoothing (default, in the app)** | **62.5 % [50.3, 73.6], 0 false alarms, 100 % real** | **80.6 % [69.5, 88.9], 5 (1.88 per hour), 92.3 % real** | **88.9 % [79.3, 95.1], 16 (6 per hour), 80.7 % real** |
| 6: varied audio + 5-network vote | 58.3 % [46.1, 69.8], 1 | 79.2 % [68.0, 87.8], 6 | 88.9 %, 28 (70.5 % real) |

   Experiment 5 is the best detector. Experiment 6 raised the validation score (71.5 to 73.6) but **not** the test result, so it was not adopted
   (still available in the laptop demo with `--detector mix`).
6. **Battery check: "doorman" rejected** (`custom/gated_cascade.py`). Running Whisper on only some voice windows lost too much
   (50 % of windows: 65.2 against 67.2 on validation), so the phone runs experiment 5 on every voice window. Battery is saved by the
   voice check, the short 3 s Whisper window and a 10 s pause after each alarm.
7. **Live laptop demo** (`demo/live_listen.py`): microphone or recording, medium setting by default, four detectors to compare.
   `demo/check_live_demo.py` prints READY when a laptop is set up. Setup: `docs/LIVE_DEMO_SETUP.md`.

### 3.2 Motion

- 226 phyphox recordings on a common 50 Hz grid, with QC, windowing and leave-one-subject-out folds (`shealert_motion_pipeline/`).
- Four classes (Normal, struggle, forced movement, MobiAct fall), rotation-invariant input.
- **Results for people the model never saw** (`outputs/findings.md` 22-24; the alarm setting was chosen on the other people):

| Motion model (alone) | Threats caught | Falls caught | Everyday false alarms/h |
|---|---|---|---|
| **Forest (`motion_rf_v2`, in the app)** | 69.4 % | 96.1 % | 7.6 |
| LSTM | 71.7 % | 57.8 % | 5.1 |
| LSTM + data augmentation | **81.7 %** | 94.5 % | 5.2 |

- The augmented LSTM is the best motion model alone, but **inside fusion it gives 1.69 false SOS per hour against 0.04 with the forest**,
  because it reacts to everyday movement in a kameez. So the app keeps the forest.
- **Motion must never send an SOS alone**: our own kameez-pocket everyday recordings give tens of false alarms per hour.

### 3.3 Fusion (`docs/FUSION_AND_PHONE_RESULTS.md`, section 2)

Simulated: audio streams and held-out motion recordings paired at random. Test results at a 5 false-alarms-per-hour budget:

| System | Scream + struggle | Scream only | Silent struggle | Fall | False SOS per hour |
|---|---|---|---|---|---|
| Audio alone | 78.8 % | 76.4 % | 0.6 % | 0.5 % | 1.50 |
| Motion alone | 49.4 % | 1.7 % | 42.7 % | 98.1 % | 5.34 |
| **Tiered (in the app)** | **76.0 %** | 64.2 % | 25.2 % | 94.2 % | **0.04** |

What this means: fusion does not catch more screams than audio alone. It **cuts false SOS from 1.5 to 0.04 per hour** and adds what audio
cannot hear: **falls (94 %) and silent struggles (25 %)**. The tiered rule asks "Are you safe?" about 0.77 times per hour.

### 3.4 Android app (`shealert_android/`, built 2026-12-14)

Native Kotlin. Details: `shealert_android/README.md` and `docs/FUSION_AND_PHONE_RESULTS.md` sections 3-4.

- **Audio judge on the phone:** YAMNet + Whisper-tiny encoder + Ridge/MLP in one 22.6 MB FP16 TFLite file; 100 % class agreement with Python.
- **Motion forest:** `motion_rf_v2` exported to a 12 MB file read by Kotlin; matches scikit-learn to within 4e-9.
- **Features:** background protection service; Smart (tiered) / Sound / Motion modes; Standard or High sensitivity; "Are you safe?" countdown
  (10/20/30 s) with PIN; SOS by SMS with a map link, location updates, siren, call police; hold-to-SOS button; contacts; safe zones;
  activity log; a Demo card that pushes made-up scores through the real rules. **Test mode is on by default** (SOS shown, not sent).
- **Checked on the emulator:** all of the above, and 15 Kotlin unit tests. The emulator has no real microphone or motion, so its numbers are not results.
- **Installable file:** `SheAlert-app.apk` (shared outside git).

## 4. What did not work (please do not repeat)

| Tried | Result |
|---|---|
| YAMNet fine-tuning (layers 13/14) | 66.96 %, worse than Ridge; rejected |
| Whisper keyword spotting for "bachao", "madad karo", "choro mujhe", "help" | Whisper-tiny writes them correctly only 4 %, 28 %, 32 % and 54 % of the time; rejected |
| More simulated variety and five-network voting (experiment 6) | No gain on the frozen test |
| Counting "confusing" windows extra (hard-example weights) | Lower validation score (70.8 against 72.3) |
| Raising the pitch of Distress clips only | Teaches "high voice = danger"; more false alarms |
| Whisper on only some windows ("doorman") | Loses recall; rejected |
| Motion alone sending an SOS; the old weighted-sum fusion (`LateFusionEngine.kt`) | Too many false SOS; replaced by the tiered rule |
| Augmented LSTM in fusion | 1.69 false SOS/h against 0.04 for the forest; app keeps the forest |

**Why audio accuracy has stopped rising:** the Distress recordings are **calm voices, not screams** (checked). Distress and normal talk sound alike,
so no training trick can fully separate them. The next gain needs **new information**: real shouted recordings, or a bigger speech model.

## 5. What to do next (priority order)

| # | Task | Why | Effort | Done when |
|---|---|---|---|---|
| 1 | **Real-phone test of the app.** Install the APK on at least one phone; measure judge time per check, battery per hour, and real false alarms per hour during a normal day (test mode on). | The app exists but every number so far is laptop, simulation or emulator. | Medium | Time, battery and false alarms per hour measured on a phone |
| 2 | **Real audio through the phone.** Play 60 frozen test clips through a speaker, record on the phone at 0.5 m and 2.5 m, quiet and noisy (`SPEAKER_RERECORD_PROTOCOL.md`). | The same simulated test streams were reused across experiments 3-5. | Medium | Recall measured on phone recordings |
| 3 | **Record real distress.** Shouted and screamed "bachao", "madad karo", "choro mujhe" from new speakers, with consent (`STAGE2_FIELD_COLLECTION_PROTOCOL.md`). Keep new speakers out of training. | The only fix that makes the audio judge itself better. | Medium (people's time) | 100-200 new clips; retrain; score on held-out speakers |
| 4 | **More everyday motion in kameez** (own phone placement), then re-test the augmented LSTM in fusion. | It is the best motion model alone; everyday kameez motion is what blocks it. | Medium | Fusion false SOS within budget; then switch |
| 5 | **Real synchronised audio + motion recordings.** | The fusion study assumes audio and motion are independent; real life may not be. | Medium to high | Fusion scored on real paired recordings |
| 6 | **Whisper base** (bigger speech model). Needs a fresh 140 MB download (local copy corrupt). | Whisper gave the biggest jump before. Must also fit on the phone. | Low to medium | Beats experiment 5 on validation by more than 2 points, then test once |
| 7 | **Keyword spotting** for the real alarm phrases. | Fixed-phrase detectors reach much lower false-alarm rates. | High | Needs phrase recordings from item 3 |

Releasing the app to real users (SMS actually sent, test mode off) needs explicit team approval.

## 6. What we can and cannot claim

**Can say:** a complete working prototype (audio + motion + tiered fusion + Android app) with documented numbers; a +20 point gain on our own Urdu data
over the public model; continuous listening in simulation catches 62.5 % of emergencies with no false alarm (strict) and 80.6 % at medium, from new speakers;
tiered fusion cuts false SOS from 1.5 to 0.04 per hour in simulation and adds fall detection; every choice was made on validation and the test was scored once.

**Must not say:** that it works on a real phone, that it has a real-life false-alarm rate per hour, that it detects screams, emulator timings as results,
or any of the superseded numbers 75.97 %, 75.79 %, 87.52 %, 44.67 % and 8.46 MB. The audio test has only **72 emergencies** and the motion test
**6 people**, so every number has a wide interval.

## 7. Working rules (please keep them)

- Frozen test fold 0: never tune on it; score it once per final candidate.
- Never modify, rename, re-encode or delete audio; never edit `splits.csv`, `verified_splits.csv` or `dataset_splits.csv`.
- **What goes in git** (`CLAUDE.md`): commit the small trained models the code loads (`*_dense.npz`, `*_scaler.npz`, `*.keras`, `*.tflite`) with
  their settings JSON. **Never** commit audio, zips, `_handoff/`, feature caches, motion `data/`, or any file over about 10 MB
  (the app's two model files and `tiny.pt` travel by zip).
- `git pull` before starting; run the changed script and `git status` before pushing.
- Ask before installing, deleting, committing or pushing. Report bad numbers; do not hide them.

## 8. How to run it

```
git pull origin main
pip install -r shealert_audio_pipeline/requirements.txt
pip install -r shealert_motion_pipeline/requirements.txt
# Windows: if webrtcvad fails to build, install webrtcvad-wheels instead
# extract 2_BUILD_android-models.zip and 3_LAPTOP-DEMO_shealert-live-demo.zip at the repository root
python _live_demo/install_whisper_tiny.py                         # offline Whisper tiny
python shealert_audio_pipeline/demo/check_live_demo.py            # must print READY
python shealert_audio_pipeline/demo/live_listen.py --mic          # medium setting (Windows)
pytest                                                            # 206 tests
cd shealert_motion_pipeline && python -m pytest -q tests          # needs the motion data/ folder
cd shealert_android && gradlew testDebugUnitTest                  # needs Android Studio
```
Phone: install `1_PHONE_SheAlert-app.apk` directly; no laptop setup needed.

## 9. Where things are

| What | Where |
|---|---|
| Plain-language overview and audit | `docs/PROJECT_EXPLAINED.md` |
| Presentation numbers | `docs/PANEL_PRESENTATION_CHEATSHEET.md` |
| Fusion study, phone audio design, app status | `docs/FUSION_AND_PHONE_RESULTS.md` |
| Full audio report | `docs/CUSTOM_URDU_PROGRESS_REPORT.md` |
| Chronological change log | `CHANGELOG.md` |
| Best audio detector (experiment 5) | `shealert_audio_pipeline/custom/stream_boost.py`, `output/stream_boost/` |
| Fusion code and results | `shealert_audio_pipeline/fusion/fusion_study.py`, `output/fusion_study*/` |
| Motion findings | `shealert_motion_pipeline/outputs/findings.md` |
| Android app | `shealert_android/` (`README.md`) |

## 10. Decisions the team still has to make

1. **Which phone(s)** to test on first, and who carries it for the everyday false-alarm day.
2. **Recording effort:** who records the real shouted phrases and the extra kameez everyday motion, and when.
3. **App release:** when test mode may be turned off (real SMS), after the phone test.
4. **Whisper base:** worth trying only if it still fits the phone's time and battery budget.
