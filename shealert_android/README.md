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
          SOS at once  ◄───────────┴──────────►  "Are you safe?" PIN countdown (unanswered → SOS)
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

1. Make the two large model files (not in git, over 10 MB):
   ```
   cd shealert_audio_pipeline && python android_export/export_phone_judge.py     # ~3 min, writes output/phone_models
   cd ../shealert_motion_pipeline && python -m src.export_rf_android             # writes the app asset directly
   copy ..\shealert_audio_pipeline\output\phone_models\shealert_judge_fp16.tflite ..\shealert_android\app\src\main\assets\
   ```
2. Build and test: `set JAVA_HOME=F:\android-tools\jdk-17.0.21.1+2` then `gradlew testDebugUnitTest assembleDebug`
   (`local.properties` points to the SDK: `sdk.dir=F\:\\android-tools\\sdk`).
3. Phone: Settings → About phone → tap *Build number* 7 times → Developer options → *USB debugging* on.
   Connect by USB, accept the prompt, then `adb install -r app\build\outputs\apk\debug\app-debug.apk`.

## Using it

- **Start protection** asks for microphone, notifications and location. A notification shows while it runs.
- **Detection mode**: *Fused* (recommended), *Audio only*, *Motion only* — the three systems of the comparison.
  *High sensitivity* also asks "Are you safe?" when motion alone looks like a struggle or a fall.
- **Test mode** (default ON): an SOS is written to the event log instead of being sent. Turn it off and add
  contacts to send real SMS.
- The screen shows the voice flag, the smoothed p(Distress), the judge time per check on this phone, the motion
  score and the sensor rate. These are the numbers to note for the latency/battery measurements.
