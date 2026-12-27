# SheAlert Android prototype

A native Kotlin app (Jetpack Compose) that runs the whole SheAlert pipeline on the phone, offline:

```
microphone 16 kHz ─► 3 s windows every 0.5 s ─► Tier-1 voice check (WebRTC VAD) ─► audio judge (TFLite)
                                                   no voice: nothing else runs      YAMNet + short-window Whisper-tiny
                                                                                    + Ridge/MLP (experiment 5), smoothing m=3
accelerometer + gyroscope ─► 50 Hz grid ─► 2 s windows every 1 s ─► motion forest (motion_rf_v2, 68 invariant features)
                                   │
                                   ▼
              policy: Fused (tiered) ★ | Audio only | Motion only        (switchable, for the live comparison)
                                   │
     strong sign: 15 s  ◄──────────┴──────────►  one sign: 30 s       "Are you safe?" check, ringing + vibrating
                                   │                                    (PIN = safe; unanswered → SOS)
          SMS + map link to the emergency contacts (TEST MODE by default: shown, not sent)
```

## Where the numbers come from

| Piece | Source | Check |
|---|---|---|
| Audio judge | `shealert_audio_pipeline/output/stream_boost/models` (experiment 5) → `android_export/export_phone_judge.py` | FP32 and FP16 TFLite vs the Python pipeline on fold-2 clips: 100 % class agreement, p(Distress) within 0.0015 (FP16). `output/phone_models/phone_judge_parity.json` |
| Motion forest | `shealert_motion_pipeline/models/motion_rf_v2` → `src/export_rf_android.py` | binary reader vs scikit-learn ≤ 4e-9 on real windows; Kotlin features + forest vs Python on a synthetic fixture (`MotionForestTest`) |
| Alarm rules | `Rules.kt` = `stream_sim.alerts_from`, `stream_boost.smooth`, `fusion_study.py` | `RulesTest` reproduces the Python unit cases |
| Operating points | `Config.kt` ← `stream_boost_validation.json` (audio) and `output/fusion_study/fusion_val_choices.csv` (fusion) | chosen on validation only |

All accuracy figures are from **simulated** streams and a **simulated pairing** of audio with motion (independence
assumed). Phone latency, battery and real false-alarm rates have to be measured on the phone.

## Build and install

Tools (installed on the audio laptop under `F:\android-tools`): JDK 17, Android SDK (platform 35, build-tools 35),
Gradle 8.9 via the wrapper.

1. Make the three large model files (not in git, over 10 MB):
   ```
   cd shealert_audio_pipeline && python android_export/export_phone_judge.py     # ~3 min, writes output/phone_models
   python android_export/export_phone_scream.py                                  # ~1 min, scream check (v5), FP32
   cd ../shealert_motion_pipeline && python -m src.export_rf_android             # writes the app asset directly
   copy ..\shealert_audio_pipeline\output\phone_models\shealert_judge_fp16.tflite ..\shealert_android\app\src\main\assets\
   copy ..\shealert_audio_pipeline\output\phone_models\shealert_scream_fp32.tflite ..\shealert_android\app\src\main\assets\
   ```
   The scream model is optional: without it the app runs as before (v4) and Activity shows "Scream check not loaded".
   Its FP16 copy failed the parity check (`output/phone_models/phone_scream_parity.json`), so the app uses FP32.
2. Build and test: `set JAVA_HOME=F:\android-tools\jdk-17.0.21.1+2` then `gradlew testDebugUnitTest assembleDebug`
   (`local.properties` points to the SDK: `sdk.dir=F\:\\android-tools\\sdk`).
3. Phone: Settings → About phone → tap *Build number* 7 times → Developer options → *USB debugging* on.
   Connect by USB, accept the prompt, then `adb install -r app\build\outputs\apk\debug\app-debug.apk`.

## Emulator (no phone needed)

The AVD `shealert` (Pixel 6, Android 15, x86_64) is under `F:\android-tools\avd`. Windows reserves TCP ports
5041–5840 on this laptop, so start it on port 5860 and connect adb to 5861:
```
set ANDROID_SDK_ROOT=F:\android-tools\sdk
set ANDROID_AVD_HOME=F:\android-tools\avd
F:\android-tools\sdk\emulator\emulator.exe -avd shealert -port 5860 -gpu swiftshader_indirect -memory 4096
adb connect localhost:5861
```
The laptop has 4 CPU cores, so the emulator is slow: "System UI isn't responding" during boot is the emulator, not
the app (tap *Wait*). The emulator has no real sound or movement: use the **Demo** card on the Home tab.

## Using it

The first start walks through four pages: what SheAlert does, how it decides, the permissions (microphone,
location, SMS, notifications, run in background), then your name, a 4–6 digit PIN and at least one contact.

| Tab | What it does |
|---|---|
| **Home** | Tap the shield to start or stop protection. **Hold for SOS** (1.5 s) sends an SOS by hand. *Detection mode*: **Smart ★** (fused, recommended), **Sound** only, **Motion** only, the three systems of the comparison. Live sound and motion levels with their alarm lines. **Demo** sends made-up scores (strong scream, shout, struggle, shout + struggle) through the real alarm rules; *Shout in 10 s (lock the phone)* shows the alarm on a locked phone. |
| **Contacts** | Add from the phone's contacts or type a number; call or remove a contact. |
| **Places** | Safe zones (home, hostel): inside one, motion on its own never starts a check. A new or removed zone applies at once. |
| **Activity** | Numbers measured on this phone: time protected, checks, false alarms (checks answered with the PIN) and per hour, automatic and button SOS, sound checks and the judge's time per check. Full timeline with the raw detector reasons. |
| **Settings** | Name and PIN, sensitivity (**Standard ★** default; *High* adds motion-only checks), countdown (15 / **30** / 60 s), siren, location updates (off / 2 / 5 min), **Test mode**, permissions and about. |

- **"Are you safe?"**: no automatic alarm sends an SOS without asking first. One sign (a medium shout, or in High
  sensitivity a struggle or fall with the phone put away) gives the user's countdown (30 s by default); a strong sign
  (a strict shout, or a shout with a struggle) gives at most 15 s. The check **rings and vibrates like an alarm clock**
  from the first second, on the alarm channel at full volume, and opens over the lock screen. The PIN answers it and
  counts it as a false alarm; no answer, or *I need help*, sends the SOS. While an alarm rings, and for 7 s after,
  sound is not acted on (the microphone hears the alarm).
- **SOS**: SMS with a map link to every contact, location updates every few minutes, an optional siren on the alarm
  channel, a *Call police (15)* button. Only the PIN stops it, and stopping it texts every contact "I'm safe".
- **Test mode** (default ON): the SOS is shown in the app and written to the timeline instead of being sent. Turn it
  off to send real SMS.
- Light and dark themes follow the phone's setting.

## Brand

- **Logo:** purple → magenta shield with a woman's profile and a white swoosh. Master SVGs in `docs/brand/`
  (`shealert_logo.svg`, one-colour `shealert_mark_mono.svg`). The Android files (in-app logo, adaptive launcher icon
  with a themed version, notification icon, splash) are generated by `python docs/brand/make_icons.py app/src/main/res`.
- **Wordmark and tagline:** SHEΛLERT ("SHE" indigo, "ΛLERT" in the logo gradient; the Λ is drawn, not a font glyph) and
  *"Because every woman deserves to feel safe."* (`BrandMarks.kt`).
- **Colours:** from the logo (`Theme.kt`, `Brand`): purple #7C2AE8, magenta #D6259B, indigo #2A1E5C, gradient
  #6D28E8 → #B026D6 → #EC1E86. Red is kept for emergencies only. Light and dark themes.
- **Font:** Plus Jakarta Sans (SIL Open Font License, `docs/brand/PlusJakartaSans-OFL.txt`), bundled.
- Design notes: `../docs/superpowers/specs/2026-12-18-app-redesign-design.md`.

## App alerts (SMS + the contact's SheAlert app)

- **Link a contact's app:** the contact opens Contacts → *Get alerts from someone* → *Show my code* (valid 15 minutes, works once).
  You tap *Link their SheAlert app* under their name and type it; the row shows *App linked*. Tap it to unlink.
- **On SOS:** every contact gets the SMS (unchanged); linked contacts also get a full-screen alarm (alarm sound, even on
  silent; over the lock screen) with *Open map*, *Call*, *Call 15*, *Stop sound*. Location updates move the map pin; the
  PIN stop sends "safe now". If the sender has no internet, the SMS still goes at once and the app alert retries after 30 s
  ("safe now" keeps retrying every 30 s, up to 10 tries, so a stopped SOS does not keep ringing).
- **Late or repeated messages:** every SOS has its own id and send time. The contact's phone ignores anything that
  arrives after "safe now" for that SOS, or is older than what it already showed; a *new* SOS always rings, even after
  *Stop sound*. Each person has their own alarm, so one person's "safe now" never silences another's SOS. After
  *Stop sound* a quiet "SOS still active" notification stays and opens the alert again.
- **Unlink offline:** the link is removed on the phone at once and on the server as soon as the phone is online again.
  This also holds for *Stop alerts* on the contact's phone; until the server copy is gone, their SOS is ignored there.
- **Links stay in step:** each time the app starts it asks the server for its links (`/v1/links`), so an *App linked*
  badge or a sender that no longer exists on the server disappears. Linking an app that was on another contact moves it.
- **Home banner:** while someone's SOS is active, a red banner on Home opens their alert.
- **Notifications off:** the *Get alerts from someone* card warns when notifications (or the SOS channel) are turned off.
- **Test mode:** the SMS is not sent, the app alert is sent and marked TEST ALERT.
- **Android 14+:** the contact may need to allow full-screen alerts (button in the same card).

## App alerts server (`server/`)

Every SOS is sent by SMS **and**, to contacts who linked their SheAlert app, as a full-screen alert in that app.
The apps talk only to a small Cloudflare Worker (free plan, no card); it checks the Firebase sign-in, keeps
links in Firestore (free Spark plan) and sends Firebase Cloud Messaging. Design:
`docs/superpowers/specs/2026-12-18-app-to-app-sos-design.md`.

- Live URL: `https://shealert-alerts.shealert-alerts.workers.dev` (set in `gradle.properties` as `shealert.workerUrl`).
- Tests: `cd server && npm test` (no installs needed, Node 20+).
- Endpoints: `register`, `code`, `link`, `unlink`, `alert`, `links` (POST `/v1/<name>`, Firebase sign-in token).
- Limits per account (counted in one server-side step, so simultaneous calls cannot slip through): 10 alerts a minute, 10 link attempts and 10 codes per 15 minutes, 20 registrations an hour
  (answer 429). A per-IP rule in the Cloudflare dashboard would also slow code guessing with many new accounts.
- Live check: `node scripts/smoke.mjs <url>`; to test the contact's phone by hand, `--link CODE`, then
  `--alert start|update|safe [sosId [sentAtMs]]` (an old `sentAtMs` sends a "late" message).
- Deploy (account owner): `npx wrangler@4 login`, then `npx wrangler@4 deploy`.
- Secret (once, never in git): Firebase console → Project settings → Service accounts → Generate new private key, then
  `npx wrangler@4 secret put SERVICE_ACCOUNT < <key.json>` and delete the downloaded file.
- Live check: `node scripts/smoke.mjs <url>` must end with `SMOKE TEST PASSED`.
- Logs: `npx wrangler@4 tail`.
- Firestore is closed to the apps (`firebase/firestore.rules`, the console's production-mode default).
