# Final app version (28 Dec presentation): alarms that cannot be missed, fewer false alarms

Date: 2026-12-22. Owner: Moaz. Status: done (2026-12-22), see Results at the end.

## Evidence that drives the decisions

- Real phone, 22 Dec: Sensitivity High (the 21 Dec default), phone in a pocket on stairs, no sound. The app started an
  "Are you safe?" check (motion-only check, allowed only at High), vibrated once for about 1.5 s with no sound, and sent
  the SOS when nobody answered. The user experienced it as a direct SOS.
- The motion model's known weak spot is stairs and walking (motion `findings.md` sections 2, 13: stairs windows flagged
  as threat up to 97 % for one person). Pocket-gating (21 Dec) cannot help: the phone was in the pocket.
- Fusion study (`docs/FUSION_AND_PHONE_RESULTS.md`): at the strict budgets (1-2/h) the tiered system chose NO
  motion-only check (= Standard); the motion-only check (= High) appears only at the 5/h budget. Real-phone false-alarm
  rates are higher than simulated ones (Infinix, 18-21 Dec: 8 strict-audio alarms on ordinary talk in 6.26 h), so the
  strict-budget choice is the right default.
- The user's preference: the earlier behaviour (Standard default) gave far fewer unnecessary alarms.
- How Apple and Google handle automatic emergency detection: Apple Watch fall detection vibrates, sounds an alarm,
  then counts down (about 30 s) before calling; Pixel Car Crash Detection vibrates, sounds an alarm and asks aloud,
  with a 60 s timer. Manual SOS buttons stay silent with a short cancel window.

## Decisions

1. **Standard is the default** (motion alone never starts a check; a shout, or a shout plus struggle, does).
   High stays available in Settings. Stored under a new key (`sensitivity_v2`), so every install, including upgrades
   from the 21 Dec version that defaulted to High, starts on Standard.
2. **Every automatic "Are you safe?" check rings like an alarm from the first second**: alarm sound on the alarm
   stream (plays when the phone is on silent), volume raised to the maximum for the check and restored afterwards,
   repeating vibration for the whole countdown. Started and stopped by the service from the live state, so every way
   a check ends (PIN, SOS, protection stopped) silences it. The screen part already shows over the lock screen
   (MainActivity showWhenLocked/turnScreenOn + full-screen notification).
3. **Sound is not acted on while a check or SOS is ringing, and for 7 s after** (the alarm itself would reach the
   microphone and could raise a false "strong sign"; the 3 s windows, smoothing and 4-window rules keep hearing it for
   about 6 s). The detectors and the score diary keep running. Motion keeps working. The SOS still goes when the
   countdown ends.
4. **Countdown**: one sign alone = the user's countdown, default **30 s** (choices 15/30/60, new key
   `countdown_s_v2`); a strong sign = at most **15 s** (was 10 s). Apple uses about 30 s, Google 60 s.
5. **"I'm safe" SMS**: when the user stops an SOS with her PIN, every contact gets an SMS that she is safe and the
   SOS was stopped (today only linked apps are told). Test mode: logged, not sent.
6. Not changed: audio and motion models and operating points (no new evidence to change them; the score diary +
   `analysis/replay_score_diary.py` is the way to re-tune with real phone data), the SOS button (immediate), the
   motion pocket gate, app-to-app alerts.

Rejected for this version (risk of new bugs before the presentation): duress PIN, ignoring sound while the phone
plays media, a stricter motion-only rule without real data.

## Tests

- Kotlin unit tests: countdowns (15 s strong, 30 s default, never longer than the setting), the "I'm safe" SMS text,
  all existing tests.
- Emulator (Android 15 image): fresh install shows Standard and 30 s; demo "Shout" -> check rings (alarm player
  active in `dumpsys audio`, vibration active) -> PIN stops both; demo "Strong scream" -> 15 s -> SOS (test mode) ->
  PIN -> "I'm safe" logged; check started with the screen locked shows over the lock screen and rings.
- Python suite (`pytest`) unchanged and passing.

## Deliverables

New APK (Downloads + team folder), docs (CHANGELOG, WORK_LOG, app README, FUSION_AND_PHONE_RESULTS section 4,
panel cheat sheet demo section, team READ_ME_FIRST), commits under Moaz's name only, pushed.

## Results (2026-12-22)

- Kotlin: 91 tests pass (84 before). `pytest`: 217 passed (one run had a one-off failure in
  `test_yamnet.py::test_end_to_end_yamnet_inference`; it passed alone and in a full re-run; no Python was changed).
- Emulator: all checks above passed. The locked-phone test found a bug: the old alert notification stayed in the tray,
  so the next alarm was only an update, and Android opens the full-screen screen only for a new notification (it
  rang but showed no PIN screen). Fixed: every alert is a new notification and is removed when the check or SOS ends
  (`CheckAlarmPlan.clearAlert`, 1 test). After the fix, two alarms in a row on a phone locked with a PIN, with the app
  in the background, each woke the phone and showed the check over the lock screen, ringing and vibrating.
- Added: demo button "Shout in 10 s (lock the phone)" (needed for the locked-phone test and the presentation).
- Not yet done: the same tests on the real phone.
