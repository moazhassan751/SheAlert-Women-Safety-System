# CHANGELOG

Every change lists why (evidence) and its before/after numbers. Reported public CV numbers
(73.30 % Ridge, 75.05 % E2, 42.87 % recall at 5 % FAR) are unchanged by everything below.

## 2026-12-27: scream check, record only (v5)

- **Why**: the experiment-5 judge learned Distress from spoken phrases, so it caught **0 %** of unseen screams offline (and 1 of 3 screams in the 26 Dec phone shout test).
- **Offline check** (`shealert_audio_pipeline/analysis/scream_check.py`, results in `output/scream_check/results.json`): YAMNet's own AudioSet "Screaming" score, exported as a 3 s TFLite (`android_export/export_phone_scream.py`; FP32 passes parity, FP16 fails on 1 of 122 windows, so FP32 is used). Rule declared beforehand, chosen on one half (by recording), judged once on the other half:
  - Chosen: **0.45 in 2 of 4 windows**, then 30 s quiet.
  - Unseen Nonspeech7k screams: **62.4 % [52.8, 71.8]** (judge: 0 %). Pocket-like muffled: 5.7 %. Cheap-mic band-pass: 42.0 %.
  - Own Urdu talk, own angry shouting, other Urdu speech, acted English anger/fear: **0 %**. Laughter 1.1 %, children playing 1.1 %, body sounds 0.9 %, everyday sounds 0.3 %, **crying 8.6 %**.
  - Clean recordings fed straight into the model, not through a phone microphone.
- **App (commit ae5631e)**: the scream model scores the same voice windows as the judge. **By default it only records**: Activity shows "Scream heard (record only, no alarm)" and the score diary gets `p_scream` and `scream` columns. Settings → "Scream check rings (test)" turns it into a normal 30 s "Are you safe?" check. The judge, its lines and the Standard settings are unchanged. If the scream model cannot load, the app runs as v4.
- `analysis/scream_diary.py` replays the rule on phone diaries and lists every time it fired.
- **Checked**: 99 Kotlin tests (93 before), `pytest` 222 passed. **Not yet on the phone**: speed, battery, and how often it fires in everyday life. APK 113 MB (v4: 98 MB).

## 2026-12-26 to 12-27: sound lines set on the real phone (v3, v4) and offline checks

- **Why**: everyday use of the 22 Dec app on the Infinix X6878 still gave "Are you safe?" checks on ordinary talk, loud name-calling and laughter.
- **v3 (commit 8568470, 26 Dec)**: the sound lines were re-set from the phone's own score diary (simulated points before: strict 0.8377 in 1 of 4, medium 0.7351 in 3 of 4).
  - New lines: strict 0.88 in 1 of 4, medium 0.82 in 4 of 4.
  - 21-23 Dec diary (7.98 h of normal life): 1.88 checks/h before, 0.25/h after.
  - 26 Dec shout test: still all 9 shouted words and 1 of 3 screams.
  - The demo buttons take their scores from the config, so "Shout" still rings.
- **v4 (commit ef57f52, 27 Dec 00:16)**: strict line 0.88 → **0.92**.
  - 26-27 Dec evening diary (5.37 h, not used for the 0.88 choice): 0.88 rang 5 times (0.93/h), each a single burst of loud voice (name-calling, a laugh with talk, an unknown 2 s sound). 0.92 gives 2 checks (0.37/h), both ordinary 30 s checks. The 22 Dec app would have rung 21 times.
  - Shout test unchanged: 9/9 shouted words, 1/3 screams.
  - 0.92 was chosen after seeing that diary, so later days are its clean test.
- **Offline checks (no app change)**:
  - Laughter (`analysis/laughter_check.py`): 0 of 440 unseen laughs (ESC-50 and VocalSound, female and male) ring with the v3/v4 lines. Control: own Urdu Distress clips ring 28-35 % in the same set-up.
  - Bigger Whisper or a word hint (`custom/whisper_keyword_sizes.py`, dev folds only): no setting passed the rule declared beforehand (≥ 70 % of Urdu alarm words found with ≤ 2 % false). A hint makes Whisper find the words, but it also writes them when nobody said them (7.5-17 % false).
  - `analysis/verify_app_versions.py` replays every app version on every phone diary and on the shout test.
- **Checked**: 93 Kotlin tests. Phone diaries are one person on one phone, too few hours for a false-alarm rate.

## 2026-12-22: final app for the 28 Dec presentation (Standard default, ringing check, "I'm safe" SMS)

- **Why**: real-phone use (Infinix X6878). 18-21 Dec, 6.26 h: 9 automatic SOS on ordinary talk and 1 while a friend handled the phone (fixed on 21 Dec by confirm-first and the pocket-only motion gate, commit a29eef5). On 22 Dec, with the 21 Dec default **High**, a phone in a pocket on stairs started a motion-only check. The check was one 1.5 s buzz with no sound, it was missed, and the SOS was sent. Stairs are the motion forest's known weak spot.
- **What changed** (plan: `docs/superpowers/plans/2026-12-22-final-app-alarms.md`):
  - **Standard is the default again.** It uses a new settings key, so a phone that had High from the 21 Dec build starts on Standard. In Standard, movement alone (walking, stairs) never starts a check. High can still be chosen.
  - **The "Are you safe?" check rings and vibrates from the first second** until the PIN, the SOS or Stop (`CheckAlarm.kt`). It plays the phone's alarm sound on the alarm channel, louder over 3 s, with the alarm volume at maximum and put back afterwards, and an alarm-type vibration. Before: one short buzz.
  - **Countdown 30 s by default** (choices 15 / 30 / 60 s; before 20 s, 10 / 20 / 30). A strong sign gives at most **15 s** (before 10 s).
  - **Sound is not acted on while a check or SOS rings, and for 7 s after**, because the microphone hears the alarm itself. The detectors and the score diary keep running.
  - **"I'm safe" SMS**: stopping an SOS with the PIN texts every contact that the user is safe (test mode: written to the timeline only).
  - **Each alert is a new notification, removed when the alarm is over.** Found on the emulator: the old alert stayed in the tray, so the next alarm on a locked phone was only an update. Android opens the full-screen PIN screen only for a new notification, so that alarm rang but did not show the screen.
  - Demo: **"Shout in 10 s (lock the phone)"**, to show the alarm on a locked phone or one in a pocket.
- **Unchanged**: the models (experiment-5 judge, motion_rf_v2), thresholds and tiered rules. The simulated results stay as they were: Standard 68.1 % of scream + struggle events at 0.04 false SOS/h; High 76.0 % (`docs/FUSION_AND_PHONE_RESULTS.md` section 2).
- **Checked**: 91 Kotlin tests pass (84 before); `pytest` 217 passed. Emulator (Android 15):
  - Install over the old app: Settings shows Standard and 30 s.
  - *Shout*: 30 s check with an alarm-type sound player, alarm vibration and alarm volume 7/7. The PIN stops all three and the volume goes back.
  - *Strong scream*: 15 s check; no answer sends the SOS; the PIN stops it and logs the "I'm safe" text.
  - Screen off (no lock), and also with a lock-screen PIN and SheAlert in the background: the phone wakes and shows the check over the lock screen, ringing and vibrating, two alarms in a row.
  - **Not yet on a real phone.**

## 2026-12-18: logo replaced with the approved design

- **Why**: the first hand-drawn logo did not look like the approved design. The approved picture (`shealert_android/docs/brand/shealert_logo_reference.png`, 216 × 202 px) is too small and blurry to use directly.
- **What**: `docs/brand/trace_logo.py` rebuilds it as vectors: the shield is exact symmetric geometry fitted to the picture's edges (error under 2 px at 4× size), the woman's profile and the white curve are traced from the picture and smoothed, and the gradient colours are fitted to the picture (average error 6.9 of 255). `make_icons.py` now reads that master logo to make the in-app logo, launcher icon, themed icon and notification icon.
- **Checked**: the redrawn logo covers 95 % of the same area as the picture (the rest is the picture's blurred edges); 75 app tests pass, app builds; on the emulator the new logo shows on the splash, home header, protection button, Settings → About and the home-screen icon.

## 2026-12-18: app brand redesign (logo, icon, splash, wordmark, colours, font)

- **What**: the user's SheAlert logo redrawn as vectors (shield, profile, swoosh), used as the in-app logo, adaptive launcher icon (with a themed version), notification icon and launch splash. Wordmark SHEΛLERT and the tagline "Because every woman deserves to feel safe." on the welcome page, home header and Settings → About. Colours taken from the logo, Plus Jakarta Sans font, brand-gradient protection card and buttons, animated logo on the welcome page. Alert and SOS screens stay red/green on purpose.
- **Checked**: 75 app tests pass, app builds; emulator screenshots of splash, welcome, home (off/on), every tab, About, incoming alert and "safe now", in light and dark mode. Detection, alarm, SMS and app-alert logic unchanged. Design: `docs/superpowers/specs/2026-12-18-app-redesign-design.md`.

## 2026-12-18: SOS also reaches contacts' SheAlert apps (alongside the SMS)

- **Why**: an SMS is easy to miss; a contact who also has SheAlert now gets a full-screen alarm with the live location. The SMS is unchanged and still goes to everyone (it works without internet).
- **How**: free Cloudflare Worker (`shealert_android/server/`, no card) + Firebase on the free Spark plan (anonymous sign-in, Firestore for links, Cloud Messaging). Linking by a one-time 6-character code (15 min). Design: `docs/superpowers/specs/2026-12-18-app-to-app-sos-design.md`.
- **Checked**: server 55 tests + live smoke test against the real project; app 39 Kotlin tests (15 before); emulator: alarm woke the phone with the app closed and the screen off, location update and "safe now" arrived, SMS logged first with no internet and the app alert retried after 30 s, wrong code refused. Not yet on two real phones.
- **Review fixes (same day)**: an independent review found that a new SOS could arrive silently after *Stop sound*, and that a late or retried SOS message after "safe now" could ring again with no end. Now every SOS carries an id and send time and the contact's phone drops late, repeated and out-of-order messages; one alarm per person; "safe now" retries up to 10 times; START/update retries stop once the SOS is stopped; offline unlinks are sent later; a quiet notification leads back to the alert after *Stop sound*; server limits on link/code/register (codes could be guessed). Checked: server 60 tests + live smoke test; app 66 Kotlin tests (putting the old rules back makes 4 fail); emulator with the live server: new SOS after *Stop sound* rang, late start and update after "safe now" were ignored.
- **Smaller fixes (same day)**: offline sign-in reads "no internet"; a Google key outage answers 503, not "sign in again"; the rate limit counts in one server step (15 simultaneous alerts → exactly 10 pass) and old counters are cleaned; one failing receiver no longer stops the others; new `/v1/links` keeps "App linked" badges and the senders list in step with the server; linking confirms the name the other app is registered under, and one app cannot sit on two contacts; *Stop alerts* works offline; a red Home banner while someone's SOS is active; a warning when notifications are off. Checked: server 66 tests + live smoke test; app 75 Kotlin tests; emulator with the live server: the banner appeared for an active SOS and went away on "safe now".

## 2026-12-15: motion data augmentation (forest and LSTM); app unchanged

- **Experiment** (`shealert_motion_pipeline/src/motion_aug_experiment.py`, 8 tests): 2 augmented copies per training window (jitter, scaling, magnitude/time warp, time shift from the window's own recording, window slice), training side only; same folds, streams, alarm rules and nested selection as motion `findings.md` 22. Check: the plain forest retrained here matches section 22 (max difference 0.00024).
- **Motion alone, nested held-out, 6 everyday FA/h budget**: augmented LSTM 81.7 % of threats, 94.5 % of falls, 5.2 FA/h (before: LSTM 71.7 % / 57.8 % / 5.1, forest 69.4 % / 96.1 % / 7.6). Paired: +10.0 points [+4.4, +15.6] for the LSTM, 5 of 6 people better. At 20/h: 90.0 % / 99.1 % / 16.2. Augmented forest: worse at 6/h (62.8 %), better at 20/h (81.3 %).
- **In fusion** (`fusion_study.py --motion-model lstm_aug|rf_aug`): augmented LSTM tiered 1.69 false SOS/h, misses its validation budgets (forest 0.04/h); augmented forest 76.7 % scream+struggle (was 76.0), falls 96.2 % (94.2), false SOS 0.04/h, checks 1.26/h (0.77). Not a clear win, so the app keeps motion_rf_v2. Next lever: more own everyday recordings in kameez (the LSTM fires about 34/h on them).

## 2026-12-13 to 2026-12-14: Android app completed, redesigned and tested on the emulator (not yet on a phone)

- **Features** (`shealert_android/`, commit c407783): emergency contacts (from the phone book or typed, call, remove), safe zones (motion-only checks skipped inside; a new or removed zone applies at once), SOS mode (siren on the alarm channel, location-update SMS every 2 or 5 minutes, stopped only by the PIN, "Call police (15)"), Activity statistics measured on the phone (time protected, checks, false alarms = checks answered with the PIN, false alarms per hour, automatic and button SOS, judge time per check), demo card that sends made-up scores through the real alarm rules.
- **Redesign** (commit b2bba71): light and dark theme, five tabs (Home, Contacts, Places, Activity, Settings) with animations, four-page first-run setup, full-screen "Are you safe?" countdown and SOS screens with a PIN pad, press-and-hold SOS button. Alert screens and SMS give the reason in plain words; the raw detector reason stays in the timeline.
- **Bugs found on the emulator and fixed:** a tap on the hold-to-SOS button sent an SOS when system animations are off (now timed on the real clock: tap and 0.6 s press do nothing, 2.5 s hold sends); the SOS keypad's 0 key sat under the gesture bar; the service's notification covered the in-app PIN pad; the permission list did not refresh; a changed safe zone waited up to a minute for the next location fix.
- **Checked on the emulator** (Pixel 6 image, Android 15): setup, contacts, safe zones, every demo path (strong scream → SOS; shout + struggle → SOS; struggle inside a safe zone at High sensitivity → skipped; same after removing the zone → "Are you safe?"), PIN answers a check (counted as a false alarm), no answer → automatic SOS, PIN stops the SOS and the siren, dark mode. 15 Kotlin unit tests pass (`RulesTest` 9, `StoreTest` 3, `MotionForestTest` 2, `ReasonTest` 1).
- **Not measured:** anything on a real phone (judge time, battery, real sound and movement, real SMS delivery). The emulator has no real microphone or motion, so its "sound checks" are 0.

## 2026-12-12: fusion study, phone audio design, Android prototype (all simulated; details `docs/FUSION_AND_PHONE_RESULTS.md`)

- **Phone audio** (`custom/gated_cascade.py`): a YAMNet-only doorman in front of the experiment-5 judge is rejected (Whisper on 50 % of voice windows already loses 2 points; pre-declared rule picks 100 %). The phone runs experiment 5 on every voice window. Checks: Ridge candidates reproduce experiment 5 exactly; the retrained MLP scores 67.15 vs 71.47 (MLP training noise); the saved experiment-5 judge reproduces the published test numbers exactly.
- **Fusion** (`fusion/fusion_study.py`, 10 tests): audio alone / motion alone / OR / AND / weighted / tiered, chosen on validation, test once, 20 pairings, independence assumed. Tiered at the 5/h budget: scream+struggle 76.0 % (audio alone 78.8 %), false SOS 0.04/h (audio alone 1.50/h) plus 0.77 checks/h, falls 94.2 %, silent struggle 25.2 %. Motion alone: 5.34 false SOS/h. The forest beats the LSTM for fusion (LSTM tiered misses its budgets).
- **Fixed before reporting:** everyday motion was drawn in proportion to recording length (time weighted by length squared), hiding own-Normal false alarms (motion-alone FA 0.5/h → 5.3/h after the fix); own-Normal recordings replayed in several folds were merged.
- **Android prototype** (`shealert_android/`): Kotlin/Compose app with a foreground service, Tier-1 WebRTC VAD, the experiment-5 judge as one FP16 TFLite (`android_export/export_phone_judge.py`, 100 % class agreement FP32 and FP16 vs Python), the motion_rf_v2 forest ported to Kotlin (`shealert_motion_pipeline/src/export_rf_android.py`, ≤ 4e-9 vs scikit-learn), tiered policy, PIN countdown, SMS (test mode by default). Not yet run on a phone (emulator testing: see the 2026-12-13 to 12-14 entry above).

## 2026-12-12: LSTM autoencoder vs multi-class LSTM (the panel's false-alarm concern, measured)

- Added an LSTM autoencoder (trained on Normal only, anomaly score from reconstruction error) to `src/motion_stream_experiment.py` (`--models ae --add-to-oof`) and ran it with 3 seeds on the same folds, streams and nested selection.
- Result (motion `findings.md` 23): at 6 false alarms/h the autoencoder catches 1.7 % of threats and 0 % of falls; the LSTM classifier 71.7 % and 57.8 %. At 60/h: 30 % / 6.5 % against 89 % / 98 %. Its "unusual" score is no higher for struggles than for everyday motion, because our Normal data includes running and stairs. The panel's concern is confirmed; the autoencoder is rejected.
- Correction to section 22: the CNN/LSTM-family and LSTM-alone rows had double-weighted seed averages (a second weighting in my comparison script). Correct LSTM alone at 6/h: 71.7 % threats, 57.8 % falls, 3.8 false alarms/h on MobiAct. The "any model" rows and motion_rf_v2 are unchanged.

## 2026-12-12: motion_rf_v2, the seed-averaged forest with the chosen alarm rule

- `shealert_motion_pipeline/src/train_final_v2.py` trains 3 forests (seeds 0-2, setup D, all data) and saves them as three files of about 5.2 MB (`models/motion_rf_v2/forest_seed*.joblib`) so none breaks the 10 MB rule. `src/motion_ensemble.py` averages them (`load_v2`) and holds the alarm rule `motion_alert` (motion votes threat when p(not Normal) >= 0.9). The model card carries the nested held-out numbers (69.4 % of threats, 96.1 % of falls, 4.6 false alarms/h of MobiAct everyday motion; about 65/h on own kameez Normal), so nobody quotes the training score.
- 21 motion tests pass (3 new: alarm rule, seed average, saved-model load plus "a still phone never votes threat").

## 2026-12-12: motion stream experiment run on the real data (teammate's motion data merged)

- **Merged** the teammate's motion zip: processed data (git-ignored), `smoothing_experiment.py`, `continuous_check.py`, `operating_point.py`, their results and `docs/app_integration.md`; `findings.md` 19-21 are theirs. All 18 motion tests pass with the data.
- **Ran** `src/motion_stream_experiment.py` (3 seeds, about 1.5 h). Nested held-out result: RF averaged over 3 seeds, alert at p(not Normal) >= 0.9: 69.4 % of threat recordings, 96.1 % of falls, 4.6 false alarms/h of MobiAct everyday motion (today's rule: about 150/h); own kameez Normal 65.5/h. Android-able CNN/LSTM settings lose most falls at that budget. Details and caveats: motion `findings.md` 22.
- **Fixed** a selection bug found while reading the results (fallback picked the noisiest setting when no setting met the budget) and a pooling weight for seed averages; test added. Sanity: LSTM reproduces setup D exactly, RF about 0.01 lower than before (not explained).

## 2026-12-12: motion stream-level alerting experiment (written and tested on synthetic data; NOT run on the real data yet)

- **Why:** the motion model is scored per window (LSTM Normal-vs-threat 0.808), but the app sees one window per second and raises alarms. Smoothing, k-of-m alarm rules and averaging the existing RF/CNN/LSTM were never measured, and none of them needs new recordings.
- **What:** `shealert_motion_pipeline/src/motion_stream_experiment.py`. Training is identical to setup D. Every held-out recording is replayed as a stream, including full MobiAct everyday recordings, and the script reports threat and fall recall per recording and everyday false alarms per hour. Settings are chosen with nested selection over the 6 folds under false-alarm budgets of 60, 20 and 6 per hour. It saves the held-out per-window predictions so the analysis can be redone without the data (`--from-oof`).
- **Tests:** `tests/test_motion_stream.py`, 8 tests on synthetic recordings (alarm logic, nested selection never uses the held-out fold, budget, an end-to-end RF/CNN/LSTM run): 8 passed. Existing motion tests still need the data.
- **To run** (on a laptop with `shealert_motion_pipeline/data/` and the MobiAct CSVs): `cd shealert_motion_pipeline && python -m src.motion_stream_experiment`. Then commit the `outputs/motion_stream_*` files (the `.npz` only if under 10 MB).
- **Docs:** motion `findings.md` section 19; `TEAM_STATUS_AND_ROADMAP.md` motion numbers updated to the final setup D (they quoted the first 3-class baselines).

## 2026-12-12: informal live-microphone test of the default detector (experiment 5) on one laptop (not a measurement)

- **Setup:** the default and `mix` detectors failed to load `boost_mlp*.keras` (saved with Keras 3.16.0, laptop had 3.11.3). Fixed with a local `.venv` (`--system-site-packages`, `keras>=3.16` only). `.venv` is git-ignored. Both detectors then ran on a 24.5 s test file.
- **Test:** `live_listen.py --mic --no-sound`, one speaker (the audio lead, not blind to the clips), about 12.5 min, laptop microphone, own voice.
- **Phase 1 (quiet, close, 5 phrases):** 2 alarms (40 %). **Phase 2 (quiet, far, 5 phrases):** up to 3 alarms (60 %; two alarms were 10 s apart, so possibly one repeat). Later noise/distance phases: 4 more alarms, no phase markers, so not scored.
- **Reported by the tester (not logged per phrase):** few false alarms, recall acceptable; with loud phone noise the voice had to be raised before it triggered; the tester shouted less than a real emergency would, because they were at home.
- **What this does NOT show:** a false-alarm rate per hour, recall in noise, or any result with a phone microphone or other speakers. The simulated test-stream numbers (experiment 5: 62.5 % strict, 80.6 % medium) remain the only measured ones. Nothing here changes a claim.

## 2026-12-11: teammate could not run live_listen.py: setup fixes and a live-demo zip

**Why (found by cloning the pushed branch into an empty folder):**
- `requirements.txt` lacked `openai-whisper` and `torch`, which `live_listen.py` and the Whisper features import.
- Git does not hold the saved judge files (`.npz`, `.keras`) or the YAMNet SavedModel, so a fresh clone had 4 missing files; YAMNet would have been downloaded from the internet.

**Changed:**
- `shealert_audio_pipeline/requirements.txt`: + `openai-whisper`, `torch`.
- `demo/live_listen.py`: uses `kaggle_custom/package/yamnet_savedmodel` by default when it exists.
- New `demo/check_live_demo.py`: lists missing packages, files, ffmpeg and the Whisper cache; installs nothing.
- New `kaggle_custom/make_live_demo_zip.py` and `docs/LIVE_DEMO_SETUP.md`.
- `shealert-live-demo.zip` (134 MB, git-ignored, no audio): the saved judge files of all four detectors, the YAMNet SavedModel and the checksum-verified Whisper tiny weights.

**Verified:** a clean clone of the branch + the zip, nothing else: `check_live_demo.py` ready; default (experiment 5) 1 alarm at 7.5 s, `--detector mix` 1 at 8.0 s, `--detector stream` 1 at 7.0 s, `--detector two_stage` 0 on the 25 s check file.
`--mic` needs Windows (ffmpeg DirectShow); use `--wav` elsewhere.

## 2026-12-10: experiment 6, varied training audio + hard-example weights + 5-network MLP vote (adopted on validation; no alarm gain on the frozen test; experiment 5 stays the demo default)

**New files:**
- `custom/stream_mix.py` and `tests/test_stream_mix.py` (+6 tests):
  - `lean_ridge`: FastRidgePath computed in chunks, equal to it to 1e-8; needed for the 60k × 2816 windows on a 16 GB laptop.
  - hard-example weights, the mix augmentation and stream, the selection rule and the candidate keys.

**Changed:**
- `demo/live_listen.py`:
  - new `--detector mix`;
  - `BoostJudge` averages every `boost_mlp*.keras` in the folder (experiment 5's single file still works);
  - +1 test.
- `custom/stream_stats.py`: adds experiment 6 when its results exist.
- `build_package.py`.

**Design** (declared in the module docstring before any result):
- Data: experiment 5's `nb05+extra+hard` (= `base`), or plus `mix` (120 min per dev fold, seed key `mix|fold{f}`). `mix` is applied to every class alike:
  - bed −40 to −22 dBFS; gaps 2–9 s; speech peak −6 to −30 dBFS;
  - p 0.6: pitch −2 to +4 semitones, speed 0.88–1.18×;
  - p 0.25: hard clip, drive 1.5–4;
  - p 0.2: dropouts; p 0.4: reverb.
- Weights: class-balanced (`plain`), or `hnm`. In `hnm`, a leave-one-fold-out Ridge scores every window: the top 10 % of non-Distress windows by p(Distress) count ×3, and the bottom 10 % of Distress windows count ×2.
- Judges:
  - Ridge, alpha {300, 1000};
  - `bag` = mean of 5 M0 MLPs (seeds 0–4) at epochs {10, 20, 30};
  - `ens` = mean of Ridge and bag.
- Smoothing m ∈ {1, 2, 3}.
- 132 candidates.
- Adopt only if more than 2 points above experiment 5's 71.47.
- Check: experiment 5 reproduced inside the grid (68.9 = 68.9).

**Training:**
- `mix` windows per fold: 3,850 / 4,061 / 4,114 / 4,317. That's about 1,000 Distress windows per fold, against about 700 in each earlier set.
- Final heads: 59,894 windows (folds 1–4); 5 MLPs × 30 epochs; training loss 0.44, training accuracy 0.87.

**Validation** (best score per setting):

| Setting | Best score |
|---|---|
| base, plain | 72.28 |
| base, hnm | 70.83 (hard-example weights hurt here) |
| base+mix, plain | 73.60 |
| base+mix, hnm | 74.00 |

- Within 1 point of the best, the simpler `base+mix | plain | ens | a300 | e30 | m1` (**73.6**) was chosen.
- Adopted: 73.6 > 73.47.

**Frozen test streams** (2.67 h, 72 Distress events; scored once). The saved model files reproduce the run's counts exactly.

| Budget (FA/h) | Exp. 5 recall | Exp. 5 FA | Exp. 5 precision | Exp. 6 recall | Exp. 6 FA | Exp. 6 precision |
|---|---|---|---|---|---|---|
| 0.5 | 48.6 % | 0 | 100 % | 51.4 % | 1 | 97.4 % |
| 1 (strict) | **62.5 %** | **0** | 100 % | 58.3 % [46.1, 69.8] | 1 | 97.7 % |
| 2 | **62.5 %** | **0** | 100 % | 59.7 % | 1 | 97.8 % |
| 5 | 76.4 % | **4** | 93.3 % | 77.8 % | 6 | 90.5 % |
| 10 (medium) | **80.6 %** | **5** | 92.3 % | 79.2 % [68.0, 87.8] | 6 | 90.6 % |
| 30 (loose) | 88.9 % | **16** | 80.7 % | 88.9 % | 28 | 70.5 % |

- Window level, 3-class on speech windows: 83.6 → **87.6 %** accuracy, macro-F1 74.0 → **77.6 %**.
- Distress-window recall at the medium threshold: 46.9 → 69.4 %.

**Conclusion:**
- The validation gain (+2.1) did not carry over to alarms on the frozen test. Recall is equal or slightly lower, false alarms are equal or higher, and all the differences are within the CIs.
- **Experiment 5 stays the demo default.** It is equal or better on alarms with 1 network instead of 5 (9 MB vs 45 MB of MLP files).
- Experiment 6 is kept as `--detector mix`.
- More simulated variety and more judges have stopped helping on these recordings. The next lever is new information: Whisper base (the local `base.pt` fails its checksum, so it needs a re-download) or real shouted recordings.
- Laptop functional check: `--detector mix` gives 1 alarm at 8.0 s on the 25 s check file.
- Tests: **196 passed**.

## 2026-12-09: audit and documentation corrections (no code or result changed)

- New `docs/PROJECT_EXPLAINED.md`: plain-language guide to the project, folder map, results and audit.
- Test count corrected to 189 in `README.md`, the progress report and the quick overview (it said 110 and 82).
- `docs/CURRENT_MODEL_STATUS.md`: section 12 added (Whisper and stream-trained detectors, with caveats); section 11's "not usable" line now says it applies to the clip Ridge alone.
- `CLAUDE.md`: priorities updated (stream-style training and the Whisper keyword check are done).
- `SHEALERT_PROJECT_QUICK_OVERVIEW.md`: banner and two "not present" items corrected.
- Audit findings: headline numbers re-read from the saved files and confirmed; open caveats are listed in `docs/PROJECT_EXPLAINED.md` section 8.

## 2026-12-07: experiment 5, harder training audio + Ridge/MLP ensemble + smoothing (adopted; frozen test streams scored once)

**New files:**
- `custom/stream_boost.py` and `tests/test_stream_boost.py` (+3 tests).
- `custom/stream_stats.py` and `tests/test_stream_stats.py` (+2 tests): full alarm-level and window-level statistics, reporting only.

**Changed:**
- `custom/stream_whisper.py`: optional `builder` / `bed_range` / progress log (defaults unchanged).
- `demo/live_listen.py`: `--detector boost` is the default (+1 test: live smoothing equals the offline smoothing).
- `build_package.py`.

**Design** (declared in the module docstring before any result):
- Data: experiment 4's data, or plus `hard` (120 min per dev fold):
  - louder background, −36 to −24 dBFS;
  - voice augmentation on half the clips of every class alike: pitch +0.5 to +3 semitones, speed 1.00–1.15×.
- Judges:
  - Ridge, alpha {300, 1000, 3000};
  - M0 MLP (2816 → 256 → 64 → 3, batch 64), read at epochs {5, 10, 20, 30};
  - ensemble = mean of the Ridge (alpha 1000) and MLP probabilities.
- Smoothing: mean p(Distress) over the last m ∈ {1, 2, 3} windows.
- 66 candidates, chosen on validation; adopt only if more than 2 points above experiment 4.
- Check: experiment 4 reproduced inside the grid (68.75 = 68.75).

**Training:**
- MLP, nb05+extra, folds 1–3: 19,665 windows; training loss 0.62 → 0.25 over 30 epochs.
- With `hard`: 32,473 windows; loss reached 0.32.

**Validation:**
- Best 72.42 (`nb05+extra+hard | ens | e30 | m3`). Within 1 point, the simpler `… | e10 | m3` (**71.47**) was chosen.
- Adopted: 71.47 > 68.75 + 2.
- Best without the hard data: 71.30.

**Frozen test streams** (2.67 h, 72 Distress events; operating point = validation choice; scored once).
Precision = true alarms / all alarms. Both models' event counts reproduce their saved runs exactly.

| Validation point | Experiment 4: recall, alarms (false), precision, F1 | **Experiment 5: recall [CI], alarms (false), precision, F1** |
|---|---|---|
| 1 FA/h (strict) | 50.0 %, 37 (1), 97.3 %, 66.1 % | **62.5 % [50.3, 73.6], 46 (0), 100 %, 76.9 %** |
| 5 FA/h | 62.5 %, 47 (1), 97.9 %, 76.3 % | **76.4 % [64.9, 85.6], 60 (4), 93.3 %, 84.0 %** |
| 10 FA/h (medium) | 75.0 %, 57 (2), 96.5 %, 84.4 % | **80.6 % [69.5, 88.9], 65 (5), 92.3 %, 86.0 %** |
| 30 FA/h (loose) | 90.3 %, 76 (10), 86.8 %, 88.5 % | 88.9 % [79.3, 95.1], 83 (16), 80.7 %, 84.6 % |

**Loud background (−30 dBFS), strict point:** 51.4 % [34.4, 68.1] against 32.4 % for experiment 4.

**Where the false alarms happened** (experiment 5, 10/h point): 2 during Normal speech, 3 on background only, none during Aggression.

**Window level** (every 3 s window, 10/h point):
- Accuracy 98.4 % (mostly background windows).
- Distress precision 70.0 %, recall 46.9 % (experiment 4: 68.2 / 55.9). Alarms need only one confident window out of 4, so window recall is lower than event recall.
- 3-class on speech windows (n = 6,110): accuracy 83.6 %, macro-F1 74.0 % (experiment 4: 82.8 / 72.9).

**Reading:**
- Better recall at the strict, 5/h and medium points: +12.5, +13.9 and +5.6 points.
- It pays with a few more false alarms at 5/h and above.
- Slightly worse at the loose point.
- The differences are within the CIs; 72 events is a small test.

**Demo:** functional check, 1 alarm at the right moment.

**Not changed:** the app and the shipped model.

## 2026-12-07: experiment 4, one stream-trained YAMNet + Whisper model on every Tier-1 window (adopted; frozen test streams scored once)

**New files:** `custom/stream_whisper.py` and `tests/test_stream_whisper.py` (+6 tests).
**Changed:**
- `demo/live_listen.py`: new `--detector stream` (default); `--detector two_stage` keeps experiment 3. +1 test.
- `kaggle_custom/build_package.py`: lists the new module.

**Short-window Whisper** (`encoder_forward`, `encode_short`):
- The tiny encoder runs on the 3 s window alone (300 mel frames, positional embeddings 0–149), not on 30 s of zero padding.
- A unit test checks it equals Whisper's own encoder on a full 30 s input.
- Scratch benchmark, 32 dataset clips, laptop CPU:
  - 330 ms → 25 ms per window (batch 16); 31 ms one at a time;
  - cosine similarity to the padded task 2a features 0.969–0.982.
- In the runs: about 29–31 ms per window.

**Design** (declared in the module docstring before any result):
- Features: YAMNet 2048-d + short-window Whisper 768-d, on every Tier-1 window (no gate).
- Training windows: notebook 05's training streams rebuilt locally (dev folds 1–4, 120 min per fold, train noise, hop 1 s, notebook 05 labels). Plus `extra`: 120 more minutes per fold from new seeds.
- Candidates: data {nb05, nb05+extra} × Ridge alpha {100, 1000, 10000}, class-balanced weights.
- Selection: validation streams of experiment 3 (fold 4, 4.0 h, 18,569 Tier-1 windows); score = mean val recall at 1/2/5/10 FA/h; within 1 point, less data, then larger alpha.
- Adopt if more than 1 point above experiment 3's chosen detector (34.48).

**Reproduction check:**
- The rebuilt notebook 05 training windows equal the saved ones on all 4 folds: same windows and labels.
- YAMNet features differ by at most 0.002 (Kaggle against local TensorFlow).

**Validation** (recall % at 0.5 / 1 / 2 / 5 / 10 / 30 FA/h; score; Distress-vs-noise window AUC):

| Candidate | Recall | Score | AUC |
|---|---|---|---|
| nb05, alpha 100 | 51.9 / 51.9 / 58.3 / 69.3 / 74.3 / 85.9 | 63.45 | 0.950 |
| nb05, alpha 1000 | 50.7 / 59.0 / 64.8 / 70.5 / 73.1 / 85.3 | 66.85 | 0.953 |
| nb05, alpha 10000 | 52.5 / 55.1 / 59.0 / 67.3 / 71.7 / 81.4 | 63.27 | 0.953 |
| nb05+extra, alpha 100 | 56.4 / 57.7 / 64.1 / 71.2 / 76.3 / 84.7 | 67.33 | 0.953 |
| **nb05+extra, alpha 1000 (chosen)** | **59.6 / 59.6 / 63.5 / 73.7 / 78.2 / 87.2** | **68.75** | 0.958 |
| nb05+extra, alpha 10000 | 58.3 / 59.6 / 59.6 / 67.9 / 76.3 / 85.3 | 65.85 | 0.958 |
| Experiment 3, chosen (reference) | 16.0 / 18.6 / 29.5 / 39.1 / 50.7 / 73.1 | 34.48 | — |

**Adopted** (68.75 > 34.48 + 1).

**Frozen test streams** (2.67 h, 72 Distress events, 11,923 Tier-1 windows; head trained on folds 1–4; operating points from validation; scored once):

| Validation operating point (k/n) | Validation FA/h | Test recall [CI] | Test false alarms (FA/h [CI]) | Experiment 3 at the same point |
|---|---|---|---|---|
| 0.5 or 1 FA/h (3/4) | 0.5 | **50.0 % [38.0, 62.0]** | 1 (0.38 [0.01, 2.09]) | 4.2 %, 0 FA/h |
| 2 FA/h (4/4) | 1.5 | 50.0 % [38.0, 62.0] | 0 (0 [0, 1.38]) | 11.1 %, 0 FA/h |
| 5 FA/h (3/4) | 4.5 | **62.5 % [50.3, 73.6]** | 1 (0.38 [0.01, 2.09]) | 26.4 %, 1.12 FA/h |
| 10 FA/h (2/3) | 10.0 | **75.0 % [63.4, 84.5]** | 2 (0.75 [0.09, 2.71]) | 37.5 %, 3.38 FA/h |
| 30 FA/h (2/4) | 23.25 | **90.3 % [81.0, 96.0]** | 10 (3.75 [1.8, 6.9]) | 68.1 %, 15.75 FA/h |

- Window AUC on test: 0.927 (Distress vs noise-only windows).
- Recall by background level (test, Clopper-Pearson CI):

| Validation operating point | Background −45 dBFS (quieter) | Background −30 dBFS (louder) |
|---|---|---|
| 1 FA/h | 68.6 % [50.7, 83.1] | 32.4 % [18.0, 49.8] |
| 10 FA/h | 88.6 % [73.3, 96.8] | 62.2 % [44.8, 77.5] |
| 30 FA/h | 94.3 % [80.8, 99.3] | 86.5 % [71.2, 95.5] |

**Caveats:**
- Test false alarms came out far below validation's (for example 0.75 against 10.0 FA/h at the 10/h point), so the false-alarm rate is uncertain:
  - the same scripted Normal and Aggression sentences recur in every fold;
  - the noise pool is limited;
  - real conversations with new words will likely trigger more false alarms.
- Simulated streams.
- Distress recordings are mostly calm (an acoustic check found about 5 % of Distress clips at scream-range pitch).
- Not measured on a phone.
- Cost: about 4,470 Whisper windows per hour of test audio at about 30 ms each, against 1,168 at 393 ms in experiment 3.

**Demo:** functional check only. A file with one distress phrase gave 1 alarm, at the right moment, with the new detector.

**Not changed:** the app and the shipped model.

## 2026-12-06: task 2b, Whisper keyword check (rejected on validation; frozen test not used)

**New files:** `custom/whisper_keywords.py` and `tests/test_whisper_keywords.py` (+44 tests).

**Method:**
- Whisper tiny decodes each 3 s window (greedy, 32 tokens).
- A regex looks for the alarm words in Latin, Urdu and Devanagari script ("bachao", "madad", "help", "chhodo/choro"). It was checked against all 18 scripted Normal and Aggression sentences, and against "bachcha".
- Data: dev folds 1–4 only, 983 windows, clean and hard noise.
- Comparator: the out-of-fold YAMNet + Whisper Ridge from task 2a.

**Rule** (declared before the run):
- Adopt if:
  - (A) the keyword check is not clearly worse than the model at the keyword's own false-positive rate, on clean and on hard noise; or
  - (B) keyword OR model is clearly better than the model alone at 5 % false positives, on clean or on hard noise.
- CIs come from a paired bootstrap over speakers.
- The decoding language is chosen on clean data by recall minus false-positive rate.

**Language** (clean): `ur` 20.8 % recall at 0.18 % false positives; `hi` 28.3 % at 0.55 %. Chose `hi`.

**Results:**

| Validation | Keyword recall / FP | Model at the same FP | (A) keyword − model | (B) OR − model at 5 % FP |
|---|---|---|---|---|
| Clean | 28.3 % / 0.55 % | 98.0 % | −69.6 [−74.8, −64.6] | −0.2 [−0.7, 0.0] |
| Hard | 6.2 % / 0.18 % | 51.6 % | −45.4 [−51.8, −39.1] | +0.2 [0.0, 0.7] |

**Decision: rejected.** Neither (A) nor (B) holds.

Keyword hit rate per Distress phrase (clean):

| Phrase | Hit rate |
|---|---|
| Bachao | 4 % |
| Madad karo | 28 % |
| Choro mujhe | 32 % |
| Help | 54 % |

- The keyword check also fires on 0–2.7 % of the other sentences.
- Decoding cost on the laptop CPU: 496 ms per window (`ur`), 686 ms (`hi`, clean), 803 ms (`hi`, hard).
- The frozen test fold was not scored, because nothing was adopted.
- Whisper stays as a feature extractor (task 2a, experiment 3).
- Transcripts are cached locally (`output/whisper_keywords_tiny/transcripts.csv`); they are not in git.

**Tests:** +44. Full suite: 176 passed.

## 2026-12-06: experiment 3, two-stage detector with the YAMNet + Whisper confirmer (frozen test streams scored once)

**New files:**
- `custom/two_stage.py` and `tests/test_two_stage.py` (+6 tests).
- `demo/live_listen.py` and `tests/test_live_listen.py` (+3 tests).

**Design** (declared in the module docstring before any result):
- Streams: the notebook 04/05 builder, seeds and lengths. Validation: fold 4, 4.0 h. Test: fold 0, 2.67 h, 72 Distress events.
- Stage 1: notebook 05's stream-trained head (`stream|a1000`), refitted from the saved training windows. It runs on every Tier-1 window.
- Stage 2 confirms only the windows whose stage-1 score lets through a declared share of validation windows (2 / 5 / 10 / 20 / 30 %). Confirmers:
  - the 63.1 % YAMNet clip Ridge;
  - the task 2a YAMNet + Whisper Ridge.
- Threshold and k-of-n per budget are fitted on validation streams (dense grid).
- Selection: notebook 05's score, the mean validation recall at 1/2/5/10 FA/h; within 1 point, the cheaper candidate wins.

**Reproduction check:** stage 1 alone on the locally rebuilt validation streams, with the old grid, gives notebook 05's saved recalls exactly:
- 2.6 / 2.6 / 5.7 / 9.0 / 14.7 / 36.5 %;
- AUC 0.867 against 0.868;
- 828 Distress windows (identical);
- 8,957 noise windows against 8,924 (Tier 1 lets through 33 more, probably a webrtcvad build difference).

Refitted heads match the saved weights: maximum absolute difference ≤ 4.4e-7.

**Validation** (Distress event recall % at 0.5 / 1 / 2 / 5 / 10 / 30 FA/h; score):

| Candidate | Recall | Score |
|---|---|---|
| Stage 1 alone (notebook 05) | 3.2 / 5.1 / 7.7 / 9.0 / 14.7 / 36.5 | 9.12 |
| YAMNet clip model alone (no gate) | 1.2 / 1.2 / 1.2 / 1.2 / 3.2 / 8.4 | 1.70 |
| + YAMNet confirmer, best (5 %) | 5.1 / 5.1 / 6.4 / 9.0 / 14.1 / 32.1 | 8.65 |
| + YAMNet + Whisper, 2 % | 8.3 / 10.3 / 11.5 / 17.3 / 23.1 / 24.3 | 15.55 |
| + YAMNet + Whisper, 5 % | 9.0 / 11.5 / 12.2 / 21.8 / 33.3 / 48.7 | 19.70 |
| + YAMNet + Whisper, 10 % | 13.5 / 17.3 / 18.6 / 30.8 / 45.5 / 55.8 | 28.05 |
| + YAMNet + Whisper, 20 % | 15.4 / 18.6 / 24.4 / 34.6 / 47.4 / 64.1 | 31.25 |
| **+ YAMNet + Whisper, 30 % (chosen)** | **16.0 / 18.6 / 29.5 / 39.1 / 50.7 / 73.1** | **34.48** |

- The YAMNet confirmer adds nothing over stage 1 alone. The Whisper confirmer adds a lot.
- The chosen share is the largest one declared, and the score was still rising. Larger shares were not tried: they cost more Whisper time, and the grid was declared in advance.

**Frozen test streams** (2.67 h, 72 Distress events; scored once for the chosen candidate and two references):

| Validation operating point | Stage 1 alone | + YAMNet confirmer (5 %) | **+ YAMNet + Whisper (30 %)** |
|---|---|---|---|
| 1 FA/h | 0.0 % [0.0, 5.0], 0 FA/h | 1.4 % [0.0, 7.5], 1.9 FA/h | 4.2 % [0.9, 11.7], 0 FA/h |
| 2 FA/h | 2.8 % [0.3, 9.7], 0 FA/h | 2.8 % [0.3, 9.7], 3.0 FA/h | 11.1 % [4.9, 20.7], 0 FA/h |
| 5 FA/h | 6.9 % [2.3, 15.5], 0 FA/h | 9.7 % [4.0, 19.0], 1.5 FA/h | **26.4 % [16.7, 38.1], 1.1 FA/h [0.2, 3.3]** |
| 10 FA/h | 9.7 % [4.0, 19.0], 1.1 FA/h | 12.5 % [5.9, 22.4], 3.8 FA/h | **37.5 % [26.4, 49.7], 3.4 FA/h [1.5, 6.4]** |
| 30 FA/h | 38.9 % [27.6, 51.1], 16.1 FA/h | 37.5 % [26.4, 49.7], 22.5 FA/h | **68.1 % [56.0, 78.6], 15.8 FA/h [11.4, 21.3]** |

Recall CIs are Clopper-Pearson; FA/h CIs are Poisson.

- At about the same false alarms per hour, the Whisper confirmer catches about 3× more Distress events:
  - 26.4 % against 9.7 % at about 1.1 FA/h;
  - 68.1 % against 38.9 % at about 16 FA/h, with non-overlapping CIs.
- At ≤ 1 FA/h it is still weak (4.2 %).
- Stage-2 load on test:
  - 26.1 % of Tier-1 windows, 1,168 windows per hour;
  - Whisper took 393 ms per window on the laptop CPU, about 13 % of one hour of audio.
  - Not measured on a phone.

**Live laptop demo** (`demo/live_listen.py`; laptop speaker to laptop microphone, one room; 18 clips from 18 test speakers played once at peak −3 dBFS; nothing tuned on it):

| Validation operating point | Distress clips caught | False alarms |
|---|---|---|
| 1 or 5 FA/h | 0 / 8 | 0 |
| 10 FA/h | 2 / 8 | 0 |
| 30 FA/h | 4 / 8 | 4 (1 Aggression, 1 Normal, 2 between clips) |

What the demo showed:
- **Most misses are stage-1 misses.** The stage-1 score stayed below the gate, or Whisper scored too low.
- **Tier 1 never closes on this microphone.** All 589 windows passed it, including room noise between clips.
- **The raw dataset files peak at about −29 dBFS.** Played without level scaling they are too quiet for Tier 1. The simulator always rescales them.

This is a demo, not a measurement, but it agrees with the simulation: stage 1 is now the bottleneck.

**Not changed:** the app and the shipped model. **Tests:** +9 (132 passed before task 2b).

## 2026-12-06: task 2a, YAMNet + Whisper features (chosen on validation, frozen test scored once)

**New files only** (the one existing file touched is the package list):
- `custom/whisper_extract.py`: Whisper encoder features for the same rendered windows as the YAMNet cache (`extract.build_items` / `extract.render`), with resume and its own `cache_config_hash`.
  - The 3 s window is zero-padded to Whisper's fixed 30 s input. Only the first 150 encoder frames (the 3 s) are pooled, as mean + max.
- `custom/whisper_compare.py`: joins the two caches by `item_id` (refuses any mismatch), runs the Phase 4 validation grid per feature set and applies the decision rule. It scores the frozen test only with `--score-test`, and only for an adopted candidate.
- `tests/test_whisper_features.py`: 6 tests.
- `kaggle_custom/build_package.py`: lists the two new modules (the package test requires every imported module).

**Setup:**
- `.venv` gained torch 2.15.0+cpu and openai-whisper 20250625.
- Whisper **tiny** was used. The base model download stalled at 81.5 MB and was not retried.
- Features: YAMNet 2,048-d + Whisper tiny 768-d = 2,816-d ("concat"). Whisper alone is never a candidate (task rule); it is reported as a diagnostic only.
- Caches (git-ignored): `custom_local_v1` (YAMNet, hash d4145cb56003) and `custom_local_v1_whisper_tiny` (hash 149f79876c6f), 4,773 items each, 0 skipped.
- Cost on the laptop CPU, not a phone:
  - Whisper tiny: **316 ms** median per 3 s window (`whisper_timing.json`), against 20 ms for YAMNet, about 15×.
  - Whisper tiny encoder: 7,632,384 parameters (15.3 MB at FP16).
  - Ridge head on concat: 8,451 parameters.

**Reproduction check:** the local YAMNet cache reproduces both published references to the decimal:
- the Phase 4 validation reference: 55.97 / 62.08 / 51.93 / 47.78;
- the published frozen-test row (`docs/CUSTOM_URDU_PROGRESS_REPORT.md` §4): 63.1 [55.9, 69.8], 58.6, 50.2 and 37.5, with 61.6 % alarm recall at 2.9 % Normal FAR.

**Validation** (folds 1–4, 4 speaker rotations; score = 0.5 clean + 0.25 moderate + 0.25 hard Macro-F1). The grid is the same as Phase 4: augmentation level 0 / 0.5 / 1.0 × class weight none / balanced × alpha 10 to 100,000.

| Features | Best config | Val score | Clean | Moderate | Hard |
|---|---|---|---|---|---|
| YAMNet | level 1.0, balanced, alpha 1,000 | 55.97 | 62.08 | 51.93 | 47.78 |
| Whisper only (diagnostic) | level 1.0, none, alpha 1,000 | 93.63 | 97.65 | 94.10 | 85.09 |
| **Concat** | level 1.0, none, alpha 1,000 | **92.64** | 97.19 | 93.32 | 82.85 |

- Pre-declared rule: adopt concat only if the paired speaker-bootstrap 95 % CI of (concat − YAMNet) lies above 0.
- Result: **+36.67 [34.02, 39.32], so concat was adopted.**
- **Sentence-held-out check:**
  - Why: every scripted sentence occurs in every fold, including the test fold, and Whisper is a speech recogniser.
  - Method: each Aggression/Normal sentence was scored by a model that never saw it (odd/even sentence halves). The 4 Distress phrases were kept.
  - Holding out sentences also halves the Aggression/Normal training data, so each drop below is an upper bound on the sentence effect.

  | | YAMNet | Whisper only | Concat |
  |---|---|---|---|
  | Val score, sentence unseen | 54.17 | 84.64 | 83.10 |
  | Change from normal validation | −1.80 | −8.99 | −9.54 |

  Concat − YAMNet with unseen sentences: +28.93 [26.63, 31.25]. Part of the gain is sentence recognition, and a clear gain remains.

**Frozen test fold 0** (14 speakers, 255 clips). Scored once, for the adopted concat and the YAMNet reference. Macro-F1 % [95 % speaker-bootstrap CI]:

| Set | YAMNet (= published) | Concat | Concat − YAMNet (paired) |
|---|---|---|---|
| Clean | 63.1 [55.9, 69.8] | **97.2 [93.5, 99.6]** | +34.1 [28.1, 41.1] |
| Moderate noise | 58.6 [50.8, 65.5] | **92.5 [84.5, 97.6]** | +33.9 [26.0, 41.5] |
| Hard noise | 50.2 [43.4, 56.2] | **84.5 [78.3, 89.1]** | +34.2 [28.1, 40.3] |
| RealWorld-Urdu (76 internet clips, no Distress) | 37.5 [29.4, 44.9] | 40.1 [32.2, 47.5] | +2.6 [−5.5, 10.5], no clear difference |

- **As an alarm** (threshold set on validation for 5 % Normal false alarms; temperature 0.212):

  | Set | Model | Distress caught | Normal falsely alarmed | Precision |
  |---|---|---|---|---|
  | Clean test | YAMNet | 61.6 % | 2.9 % | 86.2 % |
  | Clean test | Concat | 98.2 % | 1.5 % | 97.3 % |
  | Hard noise | YAMNet | 61.6 % | 11.8 % | 74.2 % |
  | Hard noise | Concat | 92.0 % | 7.4 % | 82.4 % |

- **Clean-test confusion for concat** (rows are true D, A, N): [[109, 1, 2], [2, 72, 1], [1, 0, 67]].
- **RealWorld-Urdu:**
  - Aggression recall: 32 % for concat, 38 % for YAMNet.
  - Normal recall: 95 % for concat, 77 % for YAMNet.
  - Concat calls none of these clips Distress; YAMNet calls one.

**What this does and does not show:**
- It shows a large, clear gain on our own recordings from speakers never trained on, in clean and noisy conditions.
- Part of that gain is recognising our scripted sentences:
  - With Aggression/Normal sentences held out, the gain shrinks from +36.7 to +28.9 validation points.
  - Distress phrases were not held out, so the Distress gain is partly phrase recognition. That helps for "bachao" or "madad karo" but says nothing about other words.
- On real internet Urdu clips there is no clear gain, and Aggression is still missed about 2 times in 3.
- These are clip results only. Streams and the phone were not tested.
- Whisper costs about 15× YAMNet per window, so on a phone it fits only as a second-stage confirmer (experiment 3).
- Nothing was shipped and the app is unchanged.

**Outputs:** `shealert_audio_pipeline/output/whisper_compare_tiny/`:
- `val_grid.csv`, `val_summary.json`, `test_results.json`;
- `models/{yamnet,concat}_ridge_dense.npz` (not for git).

The comparison took 254 s once the caches existed.

**Tests:** +6. **123 passed.**

## 2026-12-06: independent review of the custom pipeline (no published test number changes)

**Environment (new laptop):**
- i5-1135G7, 16 GB RAM, no CUDA GPU.
- `.venv` with Python 3.12.9, TensorFlow 2.20.0, numpy 2.2.6, scikit-learn 1.7.1 and pandas 2.3.3.
- pandas 3.x fails `test_offline_alert_rules_are_causal_and_mask_tier1`: under copy-on-write, `to_numpy()` returns a read-only array.
- YAMNet: 19.9 ms median per 3 s window (host CPU, 100 runs).

**Reviewed line by line:**
- `custom/`: all 13 modules;
- `provenance.py`, `experiment_protocol.py`;
- `cascade/tier1_vad.py`, `cascade/tier2_rules.py`.

### Fixed

| # | Change | Why (evidence) | Before → after |
|---|---|---|---|
| 1 | `stream_sim.fit_operating_point`: adds 120 log-spaced threshold quantiles (0.99–0.99999) by default. `dense_top=False` keeps the old grid. | The old grid stopped at the 99.9th percentile of window scores, but ≤ 1 false alarm per hour needs about 1 false window in 10,000. Re-fitted on the saved notebook-04 v2 **validation** window scores only. | Validation Distress event recall:<br>• 750 negatives: 3.2 → 4.5 at 1 FA/h; 6.4 → 10.3 at 5 FA/h; 10.9 → 15.4 at 10 FA/h.<br>• 0 negatives: 0.0 → 1.2 at 0.5 FA/h; 1.2 → 3.2 at 10 FA/h.<br>With `dense_top=False` all 12 saved values are reproduced exactly. Published **test** stream numbers were not re-scored and stay as published (old grid). The conclusion is unchanged: ≤ about 5 % validation recall at ≤ 1 FA/h. |
| 2 | `stream_sim.evaluate_alerts` vectorised (searchsorted). | Keeps the 3× larger threshold search fast. | Identical results: a new test compares it with the original loops on 300 random cases. |
| 3 | `rerecord_score`: the clip class is now the argmax of the mean probabilities over gated windows. The alert still uses the highest p(Distress) of any window. | The class used to come from the most Distress-like window, which pushes Normal and Aggression clips towards Distress. | No re-recorded result existed, so nothing is re-reported. |

### Found, not changed (decisions needed)

- **The synthetic reverb is far wetter than a real room.**
  - `augment_v2.reverb` gives a direct-to-reverberant ratio of −23.5 dB (RT60 0.2 s) to −29.6 dB (RT60 0.8 s), measured over 20 draws. A phone at 0.3–2.5 m sees roughly +10 to −5 dB.
  - It is applied to 40 % of augmented training copies, 30 % / 60 % of the moderate / hard noisy sets, and 30 % of stream events. The published noisy scores (58.6 / 50.2) were measured under it.
  - Not changed in place: the cache_config hash records the recipe probabilities but not the reverb code, so an in-place change would silently alter what an existing hash means. Proposal: a new recipe with a realistic ratio, chosen on validation with matching noisy validation sets.
- **`augment_v2.augment` band-limits the speech before adding noise**, so the noise stays full-band. The stream builder band-limits after mixing, which is correct. Realism only.
- **`background_class.py` scores its streams without the Tier 1 gate**, unlike `stream_sim` and `hard_negatives`. Its FA/h is not comparable with theirs; the experiment was rejected anyway.
- **`evaluate_alerts` is slightly lenient:** an alert up to 4.5 s after a Distress event ends counts as a hit (k-of-n lag tolerance), even if the alerting window no longer contains the phrase.
- **Doc-only mismatch in `tier2_rules.py`:** the docstrings say RMS > 8,000 and a 640-sample pitch frame; the code uses 1,500 and 1,024.

**Checked and correct:**
- noise-pool separation: 0 of the 188 val/test noise files appear in the public splits, and the path formats match;
- the frozen-test guards;
- the `FastRidgePath` maths;
- `threshold_at_far`, temperature scaling and the provenance checks.

**Tests:** +3, covering:
- the vectorised `evaluate_alerts` against the original loops;
- the dense grid reaching 1 FA/h where the old grid cannot;
- the re-record clip decision.

**117 passed.**

## 2026-12-05: Phases 0–3 and code for 4–5 (custom Urdu data, review fixes)

### Fixes that change no reported number

| # | Change | Why (evidence) | Before → after |
|---|---|---|---|
| 1 | `experiment_protocol.py` now holds the only `softmax`, `fit_temperature`, `apply_temperature`, `threshold_at_far`, `alert_metrics_at_threshold`. `head_experiments.py` and `evaluate_ridge_operating_points.py` import them. `calibration_and_smoothing.fit_temperature` delegates to them. | CODE_REVIEW issue 7: three copies existed. The sort-based copy could exceed the FAR target when scores tie. The shared one evaluates the real `>=` rule at every candidate, vectorised. | Re-reported from the saved calibrated probabilities with ONE code path (`analysis/rereport_matched_far.py`). At 5 % FAR: **R0 43.54 %, E2 48.16 %, E2 − R0 = +4.62 points**, positive in 5/5 folds (+2.28 to +6.46). Identical to the published table, so the old sort-based function gave no different result on these continuous scores. **Correction to CODE_REVIEW issue 7:** the 42.87 vs 43.54 gap comes from two different Ridge models (alpha fixed at 1.0 vs alpha chosen from a grid), not from the threshold code. |
| 2 | `provenance.py` (new). Every new result file gets `run_identity`: split SHA, audit SHA, cache dir, cache_config hash, seeds, versions. `load_cached_npz` refuses an `.npz` whose embedded hash differs, or whose SHA-256 differs from `output/cache_registry.json` (the official `center_3s` caches are pinned, not modified). Wired into `head_experiments`, `evaluate_ridge_operating_points`, `train_stage1.load_fold_data` and `evaluate_ood`. | CODE_REVIEW issues 6 and 14. | Official caches verified against the pinned SHA-256 at every load. |
| 3 | `evaluate_ood.py` defaults now point to the shipped Ridge head and the `center_3s` OOD cache. It writes `ood_evaluation.json` with all arguments, the model and data SHA-256, and the confusion matrix. | CODE_REVIEW issue 13: the defaults pointed at the legacy model. | **43.42 %** reproduced exactly (`output/phase0_ood_rescore/`). New detail: 15 of 76 OOD clips (none of them Distress) are predicted Distress, including 9 of 39 Normal clips. |
| 4 | Android `SheAlertAudioClassifier.kt`: the output is read through a flat buffer sized from `getOutputTensor(0)`. | CODE_REVIEW issue 1, confirmed on the real file: `shealert_verified_ridge_fp16.tflite` has input `[48000]` and output `[3]`. The old `Array(1){FloatArray(3)}` ([1,3]) would throw. | Untested on a phone (no device or JVM here). |
| 5 | Android `AudioCascadeManager.kt`: Tier 2 is a line-for-line port of `cascade/tier2_rules.py`:<br>• 80–1200 Hz;<br>• highest-energy 1024-sample frame with Hann window and normalised autocorrelation;<br>• voicing peak above 0.30;<br>• ZCR / (2(N−1));<br>• strict `>`. | CODE_REVIEW issue 2. | Parity on 360 real windows (`analysis/tier2_kotlin_parity.py`): **new Kotlin 100 % decision agreement, 0.0 feature difference**; old Kotlin 92.78 %. Old Kotlin passed 18.3 % of noise windows vs 10.0 % in Python. The transcription is checked; the compiled app is not. |
| 6 | `run_stage1_experiments_e2e5.py`: `source_balanced_weights` rescales to mean 1. | CODE_REVIEW issue 3: the old mean weight was 0.006. | Old E5 (46.2 %) stays **invalid**; not rerun. |
| 7 | `cache_augmented_embeddings.py`: noise is loaded at 16 kHz through the shared loader. Failures are logged to `<fold>_noise_failures.txt` instead of `except: pass`. | CODE_REVIEW issue 4. | Old E3 (48.46 %) stays **invalid**; not rerun. Augmentation v2 replaces it. |
| 8 | `export_verified_ridge_head.py`: folding factored into `fold_scaler_ridge()`. | Needed for the folding test; behaviour unchanged. | The test shows folded logits equal `decision_function` (< 1e-3 in float32). |

### New: custom-data pipeline (`shealert_audio_pipeline/custom/`)

- **`custom_data.py`.** Loader with speaker groups. The frozen test fold 0 is pinned by:
  - `dataset_splits.csv` SHA `cd7d12c8…`;
  - manifest SHA `42a34864…`;
  - an audio-set digest `e617808e…`;
  - the 14 test speakers.

  It has 4 speaker-disjoint rotations over folds 1–4 and `assert_no_test_leak`.
- **`preprocessing.py`.** The ONE shared contract: centre 3 s, a pad policy, then per-window peak normalisation (the phone rule).
  - Phase 0, measured on folds 1–4: per-window vs whole-clip normalisation changes 0.6 % of predictions (mean cosine 0.998). The phone rule therefore costs nothing.
  - Padding changes embeddings a lot (cosine 0.74–0.76), so the pad policy is chosen on validation.
- **`noise_pool.py`.** ESC-50 and UrbanSound8K noise, resampled to 16 kHz and split by file into train 470, val 94 and test 94 files across 47 categories, with 0 load failures.
  - Vocal and threat sounds are excluded.
  - Val and test noise never appears in public training data.
- **`augment_v2.py`.** Real noise at 0–20 dB SNR against active speech, reverb, 300–3400 Hz band-limit, clipping and dropped segments. Pitch and stretch are optional.
  - Gain is excluded because it is a no-op under per-window normalisation.
  - Levels 0/20/30/50/100 % are nested, with one copy per dev clip.
  - Noisy moderate and hard sets are built for validation (val noise) and test (test noise).
- **`extract.py`.** Resumable chunked YAMNet extraction into a NEW folder. Every file has an embedded cache_config hash, and skipped items are logged. Local timing: 20.8 ms median per 3 s window (host CPU, not phone).
- **`heads.py`.**
  - `FastRidgePath`: equals sklearn `RidgeClassifier` to 1e-15. It reproduces public R0 at **73.31 %** vs the official 73.30 %, and is **7.4× faster** than sklearn per rotation (4.5 s vs 33.3 s for 3 alphas).
  - Logistic regression.
  - The M0 MLP recipe.
- **`experiments.py`.** The Phase 4 grid, selected on validation only.
  - The selection score is declared up front, with a simplicity rule (speaker-bootstrap CI).
  - The frozen test is scored once per final candidate: clean, noisy moderate, noisy hard, and RealWorld-Urdu.
  - Results come with speaker-bootstrap CIs and paired differences against the public-only model.
- **`stream_sim.py`.** Phase 5.1 simulated streams.
  - Same Tier 1/2 logic as the phone, with k-of-n smoothing.
  - The operating point is fitted on validation streams with a model that never saw those speakers, against a budget of at most 1 FA per hour.
  - Results report FA/hour with a Poisson CI. YAMNet runs once per window (gates and hops are derived by masking).
- **`rerecord_score.py`.** Phase 5.2 playlist plus scoring of the "re-recorded test". **`background_class.py`**: the Phase 5.4 4-class experiment.
- **`verify_augmentation_v2.py`.** Checks speaker leakage, per-level counts, class balance, noise separation and the absence of test speakers. The original `verify_augmentation.py` sits inside `audio data set fyp/`, which CLAUDE.md forbids altering, so it is left untouched.

### Tests

`tests/test_custom_pipeline.py` adds 28 tests:
- frozen-test identity and leak guards;
- nested levels;
- noise resampled to 16 kHz (new and legacy E3 loader);
- noise-pool separation;
- E5 weights at mean 1;
- fast Ridge equal to sklearn;
- Ridge-to-Dense folding;
- exactness of `threshold_at_far` under ties;
- the preprocessing contract and Kotlin-rule parity;
- real TFLite asset I/O shapes;
- Kotlin flat output buffer;
- Kotlin Tier 2 parity;
- the cache hash refusal and the pinned registry;
- stream k-of-n alerting, refractory, event scoring and the Poisson CI;
- the Kaggle package lists every module of the `cascade`, `custom` and `models` folders;
- hard negatives: window level and determinism, Normal label with real-sample weights unchanged, window content labelling.

No existing test was weakened or deleted.

### Local dry-run fixes (2 dry-run speakers per fold; no reported number)

End-to-end CPU dry runs of `experiments.py --quick`, `stream_sim.py`, `background_class.py` and `rerecord_score.py --make-playlist` found and fixed:

- `final_test` now keeps only fold 0 from the clean bank. Before, the leak guard (correctly) stopped the run, because the clean bank holds every fold.
- Best-config selection reads `grid["head"]` (the column), not `grid.head` (the pandas method). Selection uses only the rows of the chosen pad.
- RealWorld-Urdu bootstrap CIs cluster on filename (that set has no speaker ids).
- Logistic regression: one warm-started fit per rotation along the C grid, about 1.9× faster.
- The public+custom MLP runs only at level 0 and at the best Ridge level; the custom-only MLP runs at every level. This keeps notebook 02 inside a Kaggle session.
- Saved MLP and logistic-regression heads now include their scaler, so the re-record scorer can load any head type.
- New `--heads` option for quick checks (default: all three heads).
- The stream simulator runs YAMNet once per window; hop and Tier 2 variants are derived by masking.

Dry-run numbers come from a 2-speaker-per-fold subset and 1–2 minute streams. They only prove the code runs; they are **not results**.

### Kaggle notebook 03 failed on first run: missing package files (fixed)

- Notebook 03 stopped with `No module named 'cascade.noise_reduction'`. `cascade/__init__.py` imports five modules, but `build_package.py` shipped only two. The local dry run passed because the full repo was on the path.
- Fix: `noise_reduction.py`, `mic_monitor.py` and `cascade_engine.py` were added to the package; all 23 package modules now import from the package alone, and `stream_sim.py` runs from the package copy. A test now fails if any module in `cascade/`, `custom/` or `models/` is not shipped.
- Notebooks 01 and 02 ran on the earlier package. They do not import the added files, and their code is unchanged, so their results stand.

## 2026-12-05: Kaggle results (notebooks 01-03) and the hard-negative experiment

Environment: Kaggle, Python 3.13.16, TensorFlow 2.21.0, numpy 2.1.3, scikit-learn 1.6.1. Splits SHA `cd7d12c8…`, cache hash `fd02244f15ca`. Reference: public Ridge R0 = **73.31 %** (official 73.30).

### Phase 4 (notebook 02): frozen custom test, scored once; Macro-F1 with 95 % speaker-bootstrap CI

| Model | Clean | Noisy moderate | Noisy hard | RealWorld-Urdu |
|---|---|---|---|---|
| Public only (Ridge) | 43.4 [39.8, 47.3] | 36.0 [28.6, 43.0] | 33.4 [27.9, 37.5] | 25.6 [19.2, 32.6] |
| Custom only (Ridge, alpha 1000, balanced, 100 % aug) | 63.1 [55.9, 69.8] | 58.6 [50.8, 65.5] | 50.2 [43.4, 56.2] | 37.5 [29.4, 44.9] |
| Public + custom (3-seed MLP, 50 % aug, weight 20) | 60.4 [52.0, 68.3] | 50.8 [43.6, 57.2] | 44.4 [38.6, 48.9] | 34.6 [26.4, 41.5] |

- Custom only vs public + custom: **no clear difference** (CIs overlap). Custom only is chosen by the simplicity rule: 6,147 parameters and 12 KB FP16, vs 542,467 and 1,060 KB.
- Augmentation v2 raises validation noisy-set scores by about 2-5 points (CI above 0 from 20 % up). Clean validation is unchanged.
- Pad selection on validation: zero 52.4, native 51.7, noise 49.3. The zero-vs-native gap is within noise.

### Phase 5 (notebook 03): simulated streams, a failure

- Distress event recall was **0 %** in every Tier-2-off setting. The fitted validation threshold was about 0.998 with 0 % validation recall, so the "0 false alarms per hour" values are a model that never fires. They are **not** a false-alarm result.
- Cause, diagnosed locally on validation-style streams: noise-only windows get a **higher** p(Distress) than real Distress windows (median about 0.75 vs 0.6). A stream window is peak-normalised, and the head never saw a noise-only window in training.
- Tier 2 passes 0.4-2.5 % of windows and does not fix it: at best 4.8 % recall, with 4-12 FA/h.
- The 4th Background class did not fix it either (validation recall 0). The shipped label set is unchanged.
- Gap fixed: `stream_results.json` now carries an identity block (it had none in the notebook 03 run).

### New: `custom/hard_negatives.py` (notebook 04)

- Noise-only windows from the **train** noise pool are labelled Normal (the 3-class set is unchanged) and added at amounts 0/250/750/1500/3000.
- The amount is chosen on validation streams, with a clip-F1 guard. The frozen test streams are identical to notebook 03's, and are scored once for amount 0 and for the chosen amount.
- Reports the window-level separation AUC between Distress and noise-only windows.
- Local dry run (2 speakers, 40 negatives, a plumbing check, **not a result**): AUC 0.21 -> 0.74.

### Notebook 04, first run: hard negatives fix the noise confusion but not stream recall

Kaggle run: splits SHA `cd7d12c8…`, cache `fd02244f15ca`, webrtcvad Tier 1, Tier 2 off, temperature 1.0. Validation streams: 2 h. Test streams: identical to notebook 03.

| Noise-only windows added (label Normal) | 0 | 250 | 750 | 1500 | 3000 |
|---|---|---|---|---|---|
| Val clip macro-F1, clean | 65.5 | 61.9 | 61.7 | 60.2 | 60.5 |
| Val clip macro-F1, hard noise | 51.5 | 43.7 | 40.7 | 39.6 | 35.3 |
| Median p(Distress): noise-only windows | 0.58 | 0.18 | 0.14 | 0.13 | 0.12 |
| Median p(Distress): real Distress windows | 0.46 | 0.29 | 0.26 | 0.25 | 0.23 |
| AUC, Distress vs noise windows (0.5 = chance) | **0.36** | 0.70 | 0.76 | 0.79 | **0.81** |
| Val Distress event recall at <= 1 FA/h (hop 0.5) | 0.0 | 2.4 | 3.5 | 3.5 | 2.4 |

- The noise confusion is fixed: AUC 0.36 -> 0.81.
- Clip accuracy drops (clean -3.6 to -5.3 points; hard noise -8 to -16). Stream recall at <= 1 FA/h stays at about 3 %.
- The clip-F1 guard (max drop 1.5) left only amount 0 eligible, so the test streams were scored for amount 0 only: 0 % recall, as in notebook 03.
- Conclusion: hard negatives are **not** shipped.

### Notebook 04 v2: instrumented rerun

- Per-window probabilities and window content are saved for every amount (`window_scores_{val,test}_n*.csv.gz`) together with the stream events, so any alert rule can be re-scored offline without Kaggle.
- The full recall-vs-false-alarm curve is reported at budgets 0.5 / 1 / 2 / 5 / 10 / 30 FA per hour (declared in advance; all reported).
- Every amount is scored on test and all are reported; nothing is picked from test.
- Streams are longer for tighter CIs: validation 4 h, test 2.7 h. Amount 0 is re-scored in the same run as the paired reference.

### Notebook 04 v2 results (`kaggle_custom/results_hardneg_latest`)

Same identity as above. Validation streams: 4 h. Test streams: 2.7 h, 72 Distress events. The test was scored for every amount and all are reported; nothing was chosen from test. Chosen on validation: 0 negatives (the clip-F1 guard).

Test, Distress event recall at the validation-fitted operating point (test FA/hour with 95 % CI):

| Budget (FA/h) | 0 negatives | 250 | 750 | 1500 | 3000 |
|---|---|---|---|---|---|
| 1 | 0.0 % (0.0) | 2.8 % (1.1) | 0.0 % (0.0) | 1.4 % (0.4) | 1.4 % (0.4) |
| 5 | 0.0 % (0.0) | 6.9 % (5.3) | 8.3 % (1.5 [0.4, 3.8]) | 2.8 % (0.8) | 1.4 % (0.4) |
| 10 | 0.0 % (0.0) | 15.3 % (9.8) | 15.3 % (3.0 [1.3, 5.9]) | 11.1 % (4.1) | 11.1 % (3.4) |
| 30 | 4.2 % (24.0) | 38.9 % (25.9) | 36.1 % (22.9) | 37.5 % (18.4) | 31.9 % (28.1) |

Offline diagnosis from the saved window scores (validation, Tier-1 windows):

- Without negatives, 194 of the 200 highest-scoring non-Distress windows are noise-only. With 750 negatives they are mostly Normal speech (102) and noise (68), plus Aggression (30). The noise confusion is fixed; speech-vs-speech confusion remains.
- Distress windows in streams score low (median p(D) 0.27 with 750 negatives). Only 20.5 % of Distress events have a window above the 99th percentile of non-Distress windows. Tier 1 is not the cause: it passes 97-98 % of Distress windows and blocks 1 of 156 events entirely.
- This is not mainly a low-SNR effect: at the quiet -45 dBFS bed, events beating that percentile reach 22.5 %, against 13.2 % at -30 dBFS.
- Conclusion: a 3 s centred-clip classifier at about 63 % clip macro-F1 cannot reach the per-window false-positive rate (about 1 in 10,000 windows) that <= 1 FA/h requires. Nothing is shipped from this experiment.

### New: experiment 2, stream-style training (`custom/stream_training.py`, notebook 05)

- **Training data:** 3 s windows (hop 1 s) cut from simulated TRAINING streams. Built per dev fold (1-4) with the same builder as the evaluation streams, using TRAIN noise only and a random bed of -50 to -25 dBFS, 120 min per fold.
- **Labels:**
  - Only Tier-1-passing windows are used.
  - Event class if the window covers >= 1.5 s or >= 80 % of the phrase.
  - Background only -> Normal.
  - Partial overlap -> dropped, so a Distress phrase is never taught as Normal.
  - A guard refuses test-fold clips.
- **Candidates:** `clips` (the reference = notebook 02's model), `stream` and `clips+stream`, with Ridge alpha 100 / 1000 / 10000.
- **Selection** on validation streams, declared in advance: mean Distress event recall at 1/2/5/10 FA/h. Within 1 point, the simpler candidate wins.
- **Test:** every candidate's test streams are reported. The frozen test clips are scored only for the chosen model and the reference.
- Same evaluation streams as notebook 04 v2. Tests: +3 (window labelling, selection tie rule, test-fold refusal).
- Local dry run (2 speakers per fold, 2-minute streams): a plumbing check only, **not a result**.

### Offline alert-rule study (`analysis/alert_rules_offline.py`, output `output/alert_rules_offline/`): no clear gain

The study re-scores the saved notebook-04 v2 window scores; no YAMNet and no Kaggle are needed. Rules (all causal; only past windows are used):

- raw p;
- mean of 3 windows;
- **contrast**: p minus the median of the previous 20 s;
- contrast of the 3-window mean.

They were combined with all 5 hard-negative amounts. Selection score: mean validation recall at 1/2/5/10 FA/h.

- **Chosen on validation:** 250 negatives + contrast, score 6.4. The best raw rule (750 negatives) scored 6.1, which is within noise.
- **Test (chosen):** 1.4 % recall at 1.5 FA/h and 11.1 % at 10.5 FA/h. The raw rule with 250 negatives gave 15.3 % at 9.8 FA/h.
- **Conclusion:** no clear difference. **The alert rule is not the bottleneck**; the window classifier is. Nothing changes in the app.
- Test added for causality and Tier-1 masking. The suite has 114 passing tests.

### Notebook 05 results: stream-style training (`kaggle_custom/results_stream_training`)

Identity check: splits `cd7d12c8…` and cache `fd02244f15ca`, both matching. Tier 1 was webrtcvad. Every training stream came from folds 1–4 (120 min per fold), giving 630–735 Distress training windows per fold.

- **Chosen on validation:** `stream|a1000` (score 8.0). The top score was clips+stream α100 at 9.0, and the declared simplicity rule picked the simpler candidate within 1 point. The reference `clips|a1000` scored 1.2.
- **Window separation on test** (AUC, Distress vs noise-only windows): 0.33 for the reference, against 0.79 for the chosen model.
- **Test streams** (72 Distress events, 2.67 h; 95 % CIs are Clopper-Pearson):

| Budget (FA/h) | Reference: recall at FA/h | Chosen: recall at FA/h |
|---|---|---|
| 5 | 0.0 % [0, 5.0] at 0.0 | **6.9 %** [2.3, 15.5] at 0.0 |
| 10 | 0.0 % at 0.0 | **9.7 %** [4.0, 19.0] at 1.1 |
| 30 | 4.2 % [0.9, 11.7] at 24.0 | **38.9 %** [27.6, 51.1] at 16.1 |

  For comparison, the best earlier model (notebook 04 v2) reached 15.3 % at 9.8 FA/h.
- **Cost on clips:** the chosen model is unusable as a clip classifier.
  - Clean test Macro-F1 was 33.4 % [28.6, 37.9], against 63.1 % for the reference.
  - Normal recall was 2.9 %: it labels almost every voice "Aggression". In effect it has become a **"voice event vs background" detector**.
- **Decision:** not adopted on its own. This is the first change that clearly improves stream recall at low false-alarm rates; the CIs at the 30 FA/h budget do not overlap. It is a candidate **first stage** in front of the 63.1 % clip classifier, which is the proposed experiment 3. It is not shipped, and the label set is unchanged.
- Housekeeping: `train_stream_windows_fold*.npz` (about 100 MB) is now git-ignored.
