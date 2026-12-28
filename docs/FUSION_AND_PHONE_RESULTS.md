# Fusion study, phone audio design and Android prototype (2026-12-12; app status updated 2026-12-14)

Everything here is **simulated**: audio = experiment-5 streams (custom Urdu clips mixed into noise), motion = held-out
recordings replayed as streams, and the two are **paired at random, assuming they are independent in everyday life**.
No number below is a phone measurement.

## 1. Audio on the phone: run experiment 5 on every voice window

Question: can a cheap YAMNet-only "doorman" decide when to run the expensive Whisper part, saving battery?
Script `shealert_audio_pipeline/custom/gated_cascade.py`; results `output/gated_cascade/`.

| Whisper runs on (share of voice windows) | 5 % | 10 % | 20 % | 30 % | 50 % | 100 % |
|---|---|---|---|---|---|---|
| validation score (mean recall at 1/2/5/10 FA/h) | 23.2 | 33.2 | 46.6 | 56.4 | 65.2 | 67.2 |

Pre-declared rule: the smallest share within 1 point of 100 % → **100 %: the doorman is rejected.** The phone runs
experiment 5 as validated. Battery is saved by: the voice check (no network on silence or noise), Whisper on the 3 s
window only (about 10x less work than its standard 30 s input), the 10 s refractory.

Checks: the deterministic Ridge candidates reproduce experiment 5 exactly (68.90 / 71.31 vs 68.90 / 71.30); the MLP
retrained on this laptop scores 67.15 instead of 71.47 (training noise of the MLP, so the curve above uses the
retrained judge throughout). The test streams are scored with experiment 5's **saved** judge and reproduce the
published test numbers exactly (hits 35/45/45/55/58/64, false alarms 0/0/0/4/5/16).

## 2. Fusion: audio alone vs motion alone vs fused

Script `shealert_audio_pipeline/fusion/fusion_study.py`; results `output/fusion_study/` (motion = forest x3 seeds)
and `output/fusion_study_lstm/` (motion = LSTM x3 seeds). Settings chosen on validation (audio fold-4 streams +
motion subjects S01-S03), scored once on test (audio fold-0 streams + S04-S06), 20 random pairings.

Scenarios: **both** = scream + struggle within 3 s; **scream only** = phone hears but does not feel (bag);
**silent struggle** = motion only; **fall** = motion only. False SOS/h counted on the everyday timeline.

Test, budget 5 false alarms per hour on validation (forest motion model):

| System | scream + struggle | scream only | silent struggle | fall | false SOS per hour | "Are you safe?" checks per hour |
|---|---|---|---|---|---|---|
| Audio alone | 78.8 % | 76.4 % | 0.6 % | 0.5 % | 1.50 | – |
| Motion alone | 49.4 % | 1.7 % | 42.7 % | 98.1 % | **5.34** | – |
| OR (either sends SOS) | 74.9 % | 49.2 % | 42.7 % | 98.1 % | 5.31 | – |
| AND within 20 s | 62.6 % | 2.7 % | 2.9 % | 8.2 % | 0.88 | – |
| Weighted score (0.85 audio) | 78.8 % | 64.0 % | 0.8 % | 0.7 % | 0.75 | – |
| **Tiered (proposed)** | **76.0 %** | 64.2 % | 25.2 % | 94.2 % | **0.04** | 0.77 |

Tiered = SOS at once when the strict audio point fires or audio and motion agree within 10 s; a single channel only
starts an "Are you safe?" PIN countdown (unanswered → SOS). At the 1-2/h budgets it is 68.1 % / 63.9 % with 0.04
false SOS/h. CIs are in `fusion_test_results.csv` (e.g. tiered "both" 76.0 % [64.9, 85.6]).

What this shows, honestly:
- Fusion does **not** catch more screams than audio alone; its gains are **false SOS 1.5 → 0.04 per hour** at the
  same budget, and **coverage audio cannot have**: falls 94 %, silent struggles 25 %.
- **Motion must never send an SOS by itself** (5.3 false SOS/h; our own kameez-pocket Normal data alone gives
  about 50/h). The old `android_handover/kotlin/LateFusionEngine.kt` (weighted sum, motion-only fallback) is superseded.
- **LSTM vs forest**: with the LSTM the fused systems miss their budgets (false SOS 3.9/h for tiered); the forest is
  used on the phone (ported to Kotlin, see 3).
- **Augmented motion models (2026-12-15, motion `findings.md` 24)**: training with augmented copies makes the LSTM the best
  motion model on its own (81.7 % of threats, 94.5 % of falls at about 5 everyday false alarms/h, held-out people), but in
  fusion it still misses its budgets (tiered: 1.69 false SOS/h on test, `output/fusion_study_lstm_aug/`). The augmented
  forest (`output/fusion_study_rf_aug/`) gives 76.7 % / falls 96.2 % / 0.04 false SOS/h but 1.26 checks/h instead of 0.77.
  Neither is a clear win for the app, so the phone keeps motion_rf_v2.
- Limits: independence assumption (real life may correlate shouting with movement → more AND alarms); simulated
  streams; motion threats from 6 people in trousers.

Two bugs found and fixed before these numbers: everyday motion was drawn in proportion to recording length (weighting
time by length squared, hiding the own-Normal false alarms; now each recording keeps its true share of time, unit
test added), and own-Normal recordings replayed in several folds were merged (now one stream per fold).

## 3. Android prototype (`shealert_android/`)

Native Kotlin + Compose. Pipeline, build and use: `shealert_android/README.md`.
- **Audio judge TFLite** (`android_export/export_phone_judge.py`): YAMNet + Whisper-tiny encoder rebuilt in
  TensorFlow (STFT as matrix products) + Ridge/MLP, one 22.6 MB FP16 file. Parity vs the Python pipeline on fold-2
  clips + silence + hiss: FP32 and FP16 100 % class agreement, FP16 p(Distress) within 0.0015. 1.65 G MACs per
  window; host CPU 60-100 ms (not a phone figure).
- **Motion forest** (`shealert_motion_pipeline/src/export_rf_android.py`): motion_rf_v2 exported to a 12 MB binary,
  read in Kotlin with the 68 invariant features ported; reader vs scikit-learn ≤ 4e-9 on real windows.
- **Policies**: Fused (tiered) / Audio only / Motion only, switchable for the live comparison; PIN countdown;
  SMS + map link; test mode on by default.
- To measure on the phone: judge ms per check (shown on screen), battery per hour, real false alarms per hour.

## 4. App completed and tested on the emulator (2026-12-14)

The prototype is now a complete app (details and screens: `shealert_android/README.md`; changes: `CHANGELOG.md`).

| Area | What it does | Checked on the emulator |
|---|---|---|
| Protection | foreground service: voice check → audio judge, motion forest, Smart (tiered) / Sound / Motion mode, Standard or High sensitivity | starts, stops, shows live levels; models load |
| "Are you safe?" | countdown with PIN pad (since 2026-12-22: rings and vibrates, 30 s, strong sign 15 s, see section 5); PIN = false alarm, no answer or "I need help" = SOS | yes, both outcomes |
| SOS | SMS + map link to every contact, location update every 2 or 5 min, siren on the alarm channel, call police, only the PIN stops it | yes, in test mode (SMS written to the timeline); siren stops with the PIN |
| Hold-to-SOS button | 1.5 s hold on the real clock | tap and 0.6 s press do nothing; 2.5 s hold sends |
| Contacts | from the phone book or typed; call; remove | yes |
| Safe zones | motion-only checks skipped inside; changes apply at once | yes (High sensitivity, struggle demo, before and after removing the zone) |
| Activity | time protected, checks, false alarms and per hour, automatic/button SOS, judge time per check, timeline | yes |
| Demo | made-up scores through the real rules: strong scream, shout, struggle, shout + struggle | all four |
| App alerts (2026-12-18) | the SOS also rings as a full-screen alarm in the SheAlert app of linked contacts (code linking, live location, "safe now"); SMS unchanged | yes: woke the screen with the app closed, update and safe arrived, no-internet retry; not yet phone-to-phone |

Still unmeasured: judge time and battery on a real phone, real microphone and movement, real SMS delivery, false
alarms per hour in daily life. The emulator has no real sound or motion, so its numbers are not results.

## 5. First real-phone use and the final app (2026-12-18 to 2026-12-22)

These are what happened during everyday use on one phone (Infinix X6878), not a planned study. Hours and events are
too few for a false-alarm rate.

| When | What happened | Change |
|---|---|---|
| 18-21 Dec, 6.26 h | 9 automatic SOS on ordinary talk, 1 while a friend handled the phone | 21 Dec (commit a29eef5): no automatic SOS without asking first ("confirm-first"); motion counts only when the phone is put away (screen off and proximity covered) |
| 21 Dec walk test | phone in the hand ignored, pocket and bag used, 0 alarms in 6 min | - |
| 22 Dec, High sensitivity | phone in a pocket on stairs started a motion-only check; one silent 1.5 s buzz was missed and the SOS was sent | 22 Dec (final app): Standard default, the check rings and vibrates, 30 s countdown |

**Final app (2026-12-22)** (`CHANGELOG.md`; plan `docs/superpowers/plans/2026-12-22-final-app-alarms.md`):

| | Standard (default) | High |
|---|---|---|
| Strict shout, or shout + struggle | "Are you safe?" 15 s, ringing | same |
| Medium shout alone | "Are you safe?" 30 s, ringing | same |
| Struggle or fall alone (phone put away) | nothing | "Are you safe?" 30 s, ringing |
| Simulated result (section 2) | 68.1 % scream + struggle, 0.04 false SOS/h | 76.0 %, silent struggle 25.2 %, falls 94.2 %, 0.04 false SOS/h + 0.77 checks/h |

- An unanswered check sends the SOS; the PIN stops the check or the SOS (stopping an SOS texts "I'm safe").
- While a check or SOS rings, and for 7 s after, the app does not act on sound (the microphone hears the alarm).
- The 15/30 s countdowns and the ringing were chosen from how phone safety features ask first (fall and crash
  detection sound an alarm and count down before calling), not measured on SheAlert users.
- Emulator: the check rings, vibrates and opens over a locked screen (with a PIN, app in the background), two alarms
  in a row. **Still to do on the real phone**: the same lock-screen test, and a day of use with the score diary to
  count checks per hour (`shealert_audio_pipeline/analysis/replay_score_diary.py`).

## 6. Sound lines set on the phone and the scream check (2026-12-26 to 2026-12-27)

One phone (Infinix X6878), one person, everyday use with the score diary on. Too few hours for a false-alarm rate;
each line below was checked on a diary it was not chosen on, except where said.

| Version | Sound change | Everyday checks per hour (diary) | 26 Dec shout test |
|---|---|---|---|
| 22 Dec | simulated lines (0.8377 in 1 of 4, 0.7351 in 3 of 4) | 1.88/h (21-23 Dec, 7.98 h) | 9/9 words, 1/3 screams |
| v3, 26 Dec | strict 0.88 in 1 of 4, medium 0.82 in 4 of 4 | 0.25/h (same diary, used for choosing) | 9/9 words, 1/3 screams |
| v4, 27 Dec | strict 0.92 | 0.93/h → 0.37/h (26-27 Dec evening, 5.37 h; chosen after seeing it) | 9/9 words, 1/3 screams |
| v5, 27 Dec | + scream check, record only by default | **0 checks in 14.2 h** (28 Dec, section 7) | 5/5 shouts, 0/1 scream (scream check heard it) |

**Scream check (v5)**: YAMNet's own "Screaming" score, 0.45 in 2 of 4 windows (`analysis/scream_check.py`).
Offline on unseen recordings: screams 62.4 % [52.8, 71.8] (judge 0 %), muffled 5.7 %, Urdu talk and angry shouting
0 %, laughter 1.1 %, crying 8.6 %. By default it only writes "Scream heard" to Activity and the diary; a Settings switch
makes it ring a 30 s check. **Still to do on the phone**: its speed ("Scream check speed" in Activity), battery, and
how often it fires in a day (`analysis/scream_diary.py <diary>`).

## 7. Real-phone test of the final app, v5 (2026-12-27 to 2026-12-28)

The final app (v5) on the phone (Infinix X6878, Android 16): Smart mode, Standard sensitivity, test mode on. A laptop
script led the tester through the acts and wrote their times in the phone's clock (`analysis/phone_full_test.py`);
`analysis/phone_full_results.py` read the phone's score diary against them; `analysis/phone_resources.py` sampled CPU,
memory and battery. Report and inputs: `shealert_audio_pipeline/output/phone_tests_2026-12-27/` (the raw diary is not
committed). One tester (male voice), so every number here is small.

| What | Result |
|---|---|
| Replay of the app's rules vs the phone | 0 of 125,031 rows differ (staged acts and the night/day); 1 of 162,923 with the Motion-only test, which the replay does not model |
| Tester's answers vs the phone's log | 20 of 20 acts agree |
| Staged danger acts | **5 of 8** rang: bachao, madad karo, choro mujhe (table), shout + struggle and shout standing still (locked, in a pocket); missed: angry shout, scream, silent struggle |
| Must-not-ring acts | **0 of 12** rang (talk, laugh, walking, sitting down hard, stairs, calling a name, clapping, loud phone call, singing, cough, door knock, children) |
| Same acts, sound and motion recorded together (replay) | Smart 4/6 shouts, 0/12 false; sound only 4/6, 0/12; motion only 0/6 shouts, 1/12 false, caught the silent struggle |
| Time from the start of the shout to the ring | median **4.9 s** (5 acts, fastest 4.5 s) |
| Everyday life (tests not counted) | **0 checks in 14.2 protected hours** (night, home, busy road traffic, a loud salon); 0 scream-check fires; of 101,367 sound windows 29 % voiced, 0.03 % reached 0.82, none reached 0.92 |
| Scream check | heard the one staged scream (the judge did not); 26–32 ms per window |
| Judge time | 184 ms per 3 s window (36,416 calls) |
| CPU (share of one core, mean) / memory | quiet 16 %, talking 41 %, screen locked 26 % / 215–231 MB |
| Battery | SheAlert about **0.53 % per hour** (Android's batterystats estimate: 428 mAh in 12 h 20 min of protection, 6,500 mAh battery; 4.8 % of all the phone's use). Whole phone 66 % → 13 % in 11 h of normal use; a second, unused phone with protection on 74 % → 50 % in 11 h (reported by the tester) |
| Checklist (`checklist.csv`) | pass: locked screen, wrong PIN refused, no answer → SOS, airplane mode, SOS hold button, siren stopped only by the PIN, location updates, GPS off, app swiped away, battery saver, headphones, microphone blocked in Motion-only mode (rang on hard, long movement). After a restart protection is off (no start at boot) |

Limits: one tester and one phone model; zero false alarms in 14.2 h only bounds the rate below about 0.2 per hour;
motion alone needs strong, long movement (6 training people, mostly men in trousers), so more motion data from women,
in kameez pockets and bags, is the next lever.

