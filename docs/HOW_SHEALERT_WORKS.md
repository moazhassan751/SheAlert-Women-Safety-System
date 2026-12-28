# How SheAlert works: the whole project in simple words

Read this from top to bottom once and you will understand everything: the idea, the AI models, the app, how
we tested it, and what is still weak. Every number here comes from a saved result in this repository.

Status: 28 Dec 2026. The app on the phone is **v5** (with the scream check), tested on the real phone on 27–28 Dec
(Part 8). All 418 automated tests pass (222 Python, 99 app, 66 server, 31 motion).

---

## Part 1. The idea in 2 minutes

**The problem.** Normal safety apps need the woman to do something: unlock the phone, open the app, press SOS, or
shake the phone. In a real attack she may be held, her phone may be taken, or she may freeze with fear. Then a
button is useless.

**Our answer.** SheAlert runs in the background and does three things all the time:
1. **Listens** with the microphone for danger sounds: Urdu words like "bachao", "madad karo", "choro mujhe", angry
   shouting, and (from v5) screams.
2. **Feels** the phone's movement (accelerometer + gyroscope) for a struggle, being dragged, or a fall.
3. **Combines** the two and decides: do nothing, or ask "**Are you safe?**".

If she does not answer with her secret PIN in 30 seconds (15 seconds when the sign is strong), the phone sends an
**SOS by SMS** to her contacts with a Google Maps link, plays a siren, and keeps sending her location.

**Three promises of the design:**
- **Passive:** no action is needed during an emergency.
- **Private and offline:** all AI runs on the phone; no audio is uploaded or saved.
- **Asks first:** every automatic alarm asks "Are you safe?" before the SOS, so a false alarm costs her one PIN
  entry, not a scared family.

---

## Part 2. Follow one moment from start to end

Imagine she is walking home with protection on and the phone in her pocket. Someone grabs her and she shouts
"Bachao!".

| Step | What happens | Where in the code |
|---|---|---|
| 1 | The microphone records all the time at 16,000 samples per second. Every **0.5 s** the app takes the **last 3 s** of sound (a "window"). | `AudioEngine.kt` |
| 2 | **Voice check (Tier 1):** is anyone's voice there? The window must be loud enough (RMS ≥ 0.005) and at least 15 % of its 30 ms pieces must sound like voice (Google's WebRTC voice detector). Silence, traffic hum or fan noise stop here. This saves battery. | `AudioEngine.kt` (`tier1`) |
| 3 | **The judge (AI):** the 3 s of sound go into one TFLite model on the phone. It gives 3 numbers: chance of **Distress**, **Aggression**, **Normal**. This takes about **0.2 s** on the real phone. | `Models.kt`, file `shealert_judge_fp16.tflite` |
| 4 | **Smoothing:** the app averages the Distress chance over the last 3 windows, so one strange window does not ring. | `Rules.kt` (`Smoother`) |
| 5 | **Sound rules:** "strict" = smoothed Distress ≥ **0.92** in 1 of the last 4 windows (a very clear shout). "Medium" = ≥ **0.82** in **all** last 4 windows (2 s of steady distress). | `Config.kt` (`PHONE_STRICT`, `PHONE_MEDIUM`) |
| 6 | **Motion:** at the same time, every second, the motion model looks at the last 2 s of movement and gives the chance it is **not normal** (struggle, forced, fall). Motion only counts when the phone is **put away** (screen off and the proximity sensor covered, as in a pocket), because a phone in the hand moves a lot. | `MotionEngine.kt`, `MotionForest.kt`, `Pocket.kt` |
| 7 | **Fusion (tiered):** strict sound alone = **strong sign**. Medium sound **and** motion ≥ 0.95 (2 of 3 seconds) within **10 s** of each other = **strong sign**. Medium sound alone = **weak sign**. Motion alone = nothing (at Standard sensitivity). | `Rules.kt` (`TieredFusion`) |
| 8 | **Ask first:** strong sign → "Are you safe?" for **15 s**. Weak sign → **30 s**. The phone **rings and vibrates like an alarm clock**, even over the lock screen. | `Escalation.kt`, `CheckAlarm.kt` |
| 9 | She enters the PIN → it is logged as a false alarm and protection continues. **No answer** (or she taps "I need help") → **SOS**. | `MonitorService.kt` |
| 10 | **SOS:** SMS to every contact with her name, the reason, the time and a Google Maps link; a siren; a new location SMS every 2 or 5 minutes; an alert in the SheAlert app of linked contacts. **Only the PIN stops it.** Then every contact gets "I'm safe". | `SosController.kt`, `SosSender.kt`, `AppAlertSender.kt` |

Two safety details:
- While a check or SOS is ringing, and for **7 s** after, the app **ignores sound**, because the microphone hears
  the alarm itself.
- After any alarm the rules stay quiet for **10 s** (the "refractory"), so one event does not ring 5 times.

---

## Part 3. The AI models, one by one

### 3.1 The audio judge ("experiment 5")

**What it is:** one TFLite file (`shealert_judge_fp16.tflite`, 22.6 MB) that contains three parts in a row:

```
3 s of sound (48,000 numbers)
   ├─► YAMNet (Google, frozen)        → 2,048 numbers: HOW it sounds (scream? speech? music?)
   └─► Whisper-tiny encoder (OpenAI, frozen) → numbers: WHAT is said (the words)
            ▼
   Scaler → Ridge classifier + small neural net (MLP), averaged
            ▼
   [Distress, Aggression, Normal]
```

- **Frozen** means we never change YAMNet or Whisper. We only train the small part at the end (Ridge + MLP).
  Why: our own Urdu data is small (1,238 clips). When we tried to change (fine-tune) YAMNet itself, it got worse
  (66.96 % vs 73.30 %), so we rejected it.
- **Why Whisper:** YAMNet only knows *how* something sounds, not *what* was said. Adding Whisper's word features
  lifted our clean Urdu test from **63.1 % to 97.2 %** Macro-F1.
- **Why "experiment 5":** we built 6 versions of continuous listening. Experiment 5 was the best:
  - It was trained on harder simulated audio (louder backgrounds, phrases close together).
  - Two judges (Ridge + MLP) vote, and it smooths over 3 windows.
  - Experiment 6 gave no gain, so experiment 5 stayed.
- **How it was put on the phone:**
  - Whisper normally needs special code (its STFT). We rebuilt that part with plain matrix maths, so all of it
    runs as one TFLite file.
  - We checked the phone file against the Python model: **100 % the same class** on test clips (FP16).

### 3.2 The scream check (new in v5)

- **Problem found:** the judge learned Distress from **spoken phrases**, so it caught **0 %** of screams it had never
  heard (offline), and only 1 of 3 real screams on the phone.
- **Fix:**
  - YAMNet already has a label "**Screaming**" (it was trained by Google on millions of YouTube sounds), so we
    needed no new training.
  - A second small TFLite file (`shealert_scream_fp32.tflite`, 14.3 MB) gives that score.
  - Rule: ≥ **0.45 in 2 of 4 windows**, then 30 s quiet.
- **Offline result** (on recordings it never saw):

  | Sound | Rings |
  |---|---|
  | Screams | **62 %** |
  | Urdu talk and angry shouting | 0 % |
  | Laughter, children playing | about 1 % |
  | Crying | 9 % |
  | Muffled, pocket-like screams | only 6 % |
- **In the app:**
  - By default it only **records**: Activity shows "Scream heard", and nothing rings.
  - Settings → "Scream check rings (test)" makes it ask "Are you safe?" (30 s).

### 3.3 The motion model (`motion_rf_v2`)

- **Input:** 2 s of movement at 50 readings per second: 3 accelerometer + 3 gyroscope numbers = a 100 × 6 window,
  checked every second.
- **Features:** we turn the window into **68 numbers** that do not depend on how the phone sits in the pocket
  (orientation-proof). Examples: shake strength, rotation speed, sudden jerks.
- **Model:** a **random forest** (300 decision trees, 3 copies with different seeds averaged). It gives 4 chances:
  Struggle, Forced (being pulled/dragged), Normal, Fall. The app uses **1 − Normal** = "not normal".
- **Result** (people it never saw):
  - catches **69.4 %** of struggles and forced moves and **96.1 %** of falls
  - about 7.6 false alarms per hour of everyday movement
- **Why a forest and not the LSTM:**
  - With extra (augmented) training data, the LSTM caught more on its own (81.7 %).
  - But inside the full system it gave **1.69 false SOS per hour**, against **0.04** with the forest.
  - So the app keeps the forest. The forest file (12 MB) is read by our own Kotlin code, and it matches Python to
    0.000000004.
- **Why motion never alarms alone at Standard sensitivity:** walking and stairs look like struggle to it (5.3 false
  SOS per hour in the simulation if motion could send an SOS alone). On 22 Dec, at High sensitivity, stairs started
  a check that was missed and an SOS went out. So at Standard, motion only **helps** sound.

### 3.4 Fusion: why "tiered"

We compared 6 ways of joining sound and motion on simulated tests:

| System | Scream + struggle caught | False SOS per hour |
|---|---|---|
| Sound alone | 78.8 % | 1.50 |
| Motion alone | 49.4 % | 5.34 |
| Either one (OR) | 74.9 % | 5.31 |
| Both together (AND) | 62.6 % | 0.88 |
| Weighted score | 78.8 % | 0.75 |
| **Tiered (ours)** | **76.0 %** | **0.04** |

Tiered keeps almost all the catches of sound alone, with about 37 times fewer false SOS.

### 3.5 How we got to this judge (the model history)

| Step | What we tried | Result | Decision |
|---|---|---|---|
| Stage 1 | Public audio, frozen YAMNet (2,048 numbers) + Ridge | **73.30 %** Macro-F1, 6.18 MB phone file | Our first phone-ready model |
| Stage 1, best offline | Ridge + MLP together (E2) | 75.05 % | Small gain, kept offline only |
| Stage 1, fine-tuning | Changed YAMNet itself (5 folds on Kaggle) | 66.96 % | Rejected: worse |
| Our Urdu data | Public model on our Urdu test / Ridge trained on our clips | 43.4 % / **63.1 %** | Public data does not fit Urdu: train on our own |
| Continuous listening | The clip model alone on simulated streams | ≤ 3 % of emergencies caught at ≤ 1 false alarm/h | Clips are not enough: train on streams |
| Experiment 4 | Stream-trained YAMNet + Whisper-tiny on every window | 50.0 % at 0.38 false/h; 75.0 % at 0.75 false/h | Whisper helps a lot |
| **Experiment 5** | + harder simulated audio, Ridge + MLP vote, 3-window smoothing | **62.5 % at 0 false alarms; 80.6 % at 1.88/h** | **The judge in the app** |
| Experiment 6 | More varied audio + 5-network vote | 58.3 % strict, 79.2 % at 6 false alarms | No gain: experiment 5 stays |
| Keyword check | Whisper looks for words like "bachao" | No gain | Rejected |
| v5 scream check | YAMNet's own "Screaming" score | 62.4 % of unseen screams (judge: 0 %) | Added, record-only for now |

All stream numbers are on **simulated** streams; the same test streams were reused for experiments 3–5.

---

## Part 4. The data

| Data | What | Size | Used for |
|---|---|---|---|
| Public audio | CREMA-D, RAVDESS, SEMOUR+, UrduSpeech, UrduSER, ESC-50, UrbanSound8K, AudioSet screams | 21,889 clips in the benchmark | Stage 1 model (73.30 %) |
| **Our Urdu dataset** | The team recorded people saying "bachao", "madad karo", "choro mujhe", shouting angrily, and talking normally | **1,238 clips, 72 speakers** | Training and testing the judge |
| Frozen test (fold 0) | 14 speakers, 255 clips, never trained or tuned on | 255 clips | The final, honest score |
| RealWorld-Urdu | Internet clips of strangers | 76 clips | "Does it work on strangers?" check |
| Our motion data | phyphox app, phone in the pocket, 6 people acting struggle and forced moves; everyday motion in a kameez pocket | Struggle 901, Forced 907, Normal 1,116 windows | Motion model |
| MobiAct (public) | Falls and everyday activities | 1,880 fall + 1,000 everyday windows | Falls (we did not record falls ourselves) |
| Nonspeech7k, VocalSound, ESC-50 | Screams and laughs | 605 screams, 440 laughs | Testing the scream check and laughter only |

**Splitting rule (very important):** we split by **person**, not by clip. Nobody in training is ever in testing,
otherwise the model just learns voices. An automated test checks that 0 speakers are shared.

**Simulated streams:**
- Real life is continuous, not neat 3 s clips. So we built long fake recordings: our phrases placed at random
  times inside real background noise.
- The test streams are 2.67 hours with 72 emergencies.
- They let us count **false alarms per hour**. Remember they are **simulated**, not real phone audio.

---

## Part 5. The app (`shealert_android/`)

**Built with:** native Kotlin + Jetpack Compose, TensorFlow Lite. Runs on Android (tested on an Infinix X6878,
Android 16).

### Screens
| Screen | What you see / do |
|---|---|
| Setup (first start, 4 pages) | Name, safety PIN, contacts, permissions (microphone, location, SMS, notifications) |
| **Home** | Big protection button, live sound and motion levels, detection mode, recent activity, **Demo** card |
| **"Are you safe?"** | Full-screen ringing check with countdown and PIN pad; "I need help" sends the SOS now |
| SOS | Siren, "SOS sent", location updates; only the PIN stops it |
| Contacts | Add from the phone book or type; call; remove; link a SheAlert app with a 6-letter code |
| Safe zones | Places (GPS) where motion-only checks are skipped (matters only at High) |
| Activity (history) | Time protected, checks, false alarms per hour, SOS count, judge time per check, timeline |
| Settings | Name, PIN, sensitivity, countdown, scream check, score diary, siren, location updates, test mode |

### Settings you should know
| Setting | Choices | Default | Meaning |
|---|---|---|---|
| Sensitivity | Standard / High | **Standard** | High: a struggle or fall in the pocket also asks, even without sound (more checks: stairs) |
| Countdown | 15 / 30 / 60 s | **30 s** | Time to enter the PIN; a strong sign gets at most 15 s |
| Scream check rings (v5) | on / off | **off** (record only) | On: a scream asks "Are you safe?" |
| Score diary | on / off | on | Saves detector **numbers only** (no audio) for 14 days, so we can count false alarms |
| Test mode | on / off | on | SOS is shown and logged, **no real SMS** (use for the demo) |
| Location updates | 2 or 5 min | – | How often the SOS sends her new location |

### Demo buttons (on Home)
They feed **made-up scores** through the **real** rules, so you can show the alarm without shouting:
- **Shout** → 30 s check.
- **Strong scream** → 15 s check.
- **Struggle** → a check only at High sensitivity.
- **Shout + struggle** → strong check.
- **Shout in 10 s (lock the phone)** → shows the alarm waking a locked phone.

### Important code files
| File | Job |
|---|---|
| `MonitorService.kt` | The heart: a foreground service that runs the mic, motion, rules and alarms in the background |
| `AudioEngine.kt` | Mic → 3 s windows → voice check → judge (+ scream check) |
| `Models.kt` | Loads and runs the TFLite judge and scream model |
| `MotionEngine.kt`, `MotionForest.kt`, `Pocket.kt` | 50 Hz windows, the forest, "is the phone put away?" |
| `Rules.kt`, `Config.kt` | Smoothing, k-of-n rules, tiered fusion, all thresholds in one place |
| `Escalation.kt`, `CheckAlarm.kt` | Ask-first logic, the 30/15 s countdown, the ringing alarm |
| `SosController.kt`, `SosSender.kt` | SOS: SMS, map link, location updates, siren, "I'm safe" |
| `AppAlertSender.kt`, `IncomingAlert*.kt`, `server/` | App-to-app alerts (Firebase + a free Cloudflare server) |
| `ScoreDiary.kt` | Writes the diary CSV (numbers only) |
| `Screens.kt`, `Onboarding.kt` | The user interface |

**Model files** (not in git, over 10 MB; made by scripts): `shealert_judge_fp16.tflite`
(`android_export/export_phone_judge.py`), `shealert_scream_fp32.tflite` (`android_export/export_phone_scream.py`),
`motion_rf_v2.bin` (`shealert_motion_pipeline/src/export_rf_android.py`). How to build: `shealert_android/README.md`.

---

## Part 6. The backend: how an SOS reaches other phones

SheAlert has **two delivery paths**, and both go out on every SOS, independently:

| Path | How | Needs internet? | When it is used |
|---|---|---|---|
| **SMS** (main) | The phone itself sends an SMS to every contact (`SosSender.kt`) | **No** (mobile network only) | Always |
| **App alert** (extra) | A full-screen alarm in the SheAlert app of contacts who linked their app | Yes | Only for linked contacts |

The SMS never waits for the app alert, so a failed app alert can never delay or block the SMS.

### What the SMS says
Her name, the reason in plain words (e.g. "distress shout heard"), the time, and a **Google Maps link** to her
location. During the SOS a new location SMS goes out every 2 or 5 minutes. When she stops the SOS with her PIN,
every contact gets an **"I'm safe"** SMS. In **test mode** nothing is sent: the message is written to the
Activity timeline instead.

### The app-alert backend (Cloudflare Worker + Firebase)

```
Her phone (SOS)                    Cloudflare Worker (our server code)            Contact's phone
   AppAlertSender.kt ──HTTPS──►  checks her Firebase sign-in token          ──FCM──►  full-screen red alarm
   (start / update / safe)       looks up her linked contacts in Firestore            (rings even on silent)
                                 sends a high-priority Firebase message               Open map · Call her · Call 15
```

- **Why this design:**
  - A closed app on another phone can only be woken by **Firebase Cloud Messaging (FCM)**.
  - FCM may only be sent from a trusted server, because the sending key must never be inside the app.
  - Firebase's own server option (Cloud Functions) needs a paid plan with a card. So the trusted server is a **free
    Cloudflare Worker**: it costs 0 rupees, needs no card, and never expires (100,000 requests a day free).
- **Parts:**
  - **Firebase** (free Spark plan): anonymous sign-in (each install gets an ID; no phone-number login), **Firestore**
    (stores who is linked to whom), **Cloud Messaging** (wakes the contact's phone).
  - **Cloudflare Worker** (`shealert_android/server/`, JavaScript): the only thing allowed to read or write the
    database and send messages. It holds the Firebase service key as a secret, never in git or in the app.
- **Endpoints** (all `POST /v1/...`, all need a valid Firebase sign-in token):

  | Endpoint | What it does |
  |---|---|
  | `register` | Saves the phone's messaging token, so it can be woken later |
  | `code` | The contact asks for a link code, e.g. `K7P-Q2M` (valid 15 minutes, single use) |
  | `link` | She types the contact's code: the link is saved and the code is deleted |
  | `unlink` | Either side removes the link |
  | `alert` | SOS `start`, location `update`, or `safe`, sent to all her linked contacts |
  | `links` | Lists her current links (keeps both apps in sync) |

  A daily scheduled job deletes alert records older than 7 days.
- **Linking, once per contact:**
  1. The contact taps "Receive alerts from someone" and gets a code.
  2. She taps "Link app" next to that contact and types the code.
  3. The row shows "App linked ✓".
- **Security:**
  - The database rules deny every app; only the Worker can use the database.
  - Every call must carry a valid Firebase token (otherwise `401`).
  - She can only alert her own linked contacts.
  - At most 10 alerts per minute per sender.
  - Codes expire and work once.
- **Privacy:** her location leaves the phone **only during an SOS** and only to her contacts. Sound never leaves
  the phone.
- **Failure handling:**
  - One retry after 30 s.
  - The timeline says, e.g., "App alert sent to 2 of 2 linked contacts" or "App alert failed: no internet; SMS sent".
- **Tested:**
  - 66 server tests pass (`node --test`).
  - On the emulator, the alarm woke a closed app with the screen off, location updates and "safe now" arrived, and
    it retried when there was no internet.
  - **Not yet tested phone-to-phone.**

**What we did NOT build from the SRS backend plan:** the FastAPI backend (replaced by the Cloudflare Worker), and
sending audio or camera snapshots with the SOS (no camera module; no audio leaves the phone, for privacy).

---

## Part 7. App versions (what changed and why)

| Version | Date | What changed | Why |
|---|---|---|---|
| v1 | 21 Dec | High sensitivity default | First phone build: many false alarms, even an SOS with the phone on a pillow at night |
| v2 | 22 Dec | Standard default; every alarm asks first and rings; 30 s / 15 s; "I'm safe" SMS | Stairs SOS on 22 Dec; the check used to be one silent buzz |
| v3 | 26 Dec | Sound lines set from the phone diary: strict 0.88, medium 0.82 for 4 of 4 windows | v2 gave 1.88 false checks/h → 0.25/h on the same diary |
| v4 | 27 Dec | Strict 0.88 → **0.92** | Loud name-calling and laughs rang v3 (0.93/h) → 0.37/h |
| v5 | 27 Dec | + scream check (record only) | The judge missed screams. Installed 27 Dec, real-phone tested 28 Dec. **On the phone now** |

All versions are in `F:\SheAlert_app_versions\` with `VERSIONS.txt`. v2–v5 can replace each other and keep the
data (same signing key).

---

## Part 8. How we tested, and the results

We test at **four levels**. Keep them separate when you talk: model numbers are not system tests.

### Level 1: automated code tests (418 tests, all pass, run on 27 Dec)

| Suite | Tests | How to run | What it checks (examples) |
|---|---|---|---|
| Audio / AI pipeline (Python) | **222** | `py -3.12 -m pytest -q` | Data manifest and 5 folds have **0 shared speakers**; the frozen test fold is never used for training (hash check); features, heads, simulated streams, alarm rules, fusion study, score-diary replay, scream check, Kotlin-vs-Python parity |
| App (Kotlin) | **99** | `gradlew testDebugUnitTest` (in `shealert_android/`) | Alarm rules (`RulesTest` 9), ask-first countdown (`EscalationTest` 15), scream rule (6), motion forest reader (2), "I'm safe" message (3), app alerts (`AppAlertSenderTest` 13, incoming alert screens 18+3, link codes 5, link sync 3, unlink queue 4, payload 7, cloud 4), saved settings (6), SMS reason (1) |
| Backend server (JavaScript) | **66** | `node --test "test/*.test.js"` (in `shealert_android/server/`) | No token or a bad token → `401`; link codes expire and work once; only your own linked contacts get alerts; rate limit; Firestore and FCM calls; a crash returns `500` without details |
| Motion pipeline (Python) | **31** | `py -3.12 -m pytest -q tests` (in `shealert_motion_pipeline/`) | No person in both training and test, rotation maths, class balance, reproducible results |

### Level 2: model evaluation (offline and simulated)
1. **Offline clip tests:** the frozen test of 255 clips from 14 unseen speakers, also with added noise and on
   strangers (RealWorld-Urdu).
2. **Simulated streams:** 2.67 h with 72 emergencies → catches and false alarms per hour.
3. **Simulated fusion:** audio streams paired at random with held-out motion people; 6 fusion systems compared.
4. **Motion:** leave-one-person-out, replayed as streams with 48.5 h of everyday movement.
5. **Scream check:** decided on one half of the data, judged once on the other half.

### Level 3: "does the phone model give the same answer as Python?" (parity tests)
| Model | Check | Result |
|---|---|---|
| Audio judge (FP16 TFLite) | Test clips + silence + hiss | **100 %** same class; Distress chance within 0.0015 |
| Scream model | Same kind of check | FP32 100 % → used; FP16 99.2 % → **rejected** |
| Motion forest (Kotlin reader) | Real windows vs scikit-learn | Difference ≤ 0.000000004 |

### Level 4: system tests on the emulator and the real phone
| Test | Where | Result |
|---|---|---|
| Every screen and button (setup, contacts, zones, demo, Activity) | Emulator (Android 15) | Pass; 5 bugs found and fixed on 14 Dec |
| Check rings + vibrates, PIN stops it, volume restored | Emulator | Pass |
| No answer → SOS → PIN → "I'm safe" | Emulator + phone (test mode) | Pass |
| Locked phone wakes and rings ("Shout in 10 s") | Emulator + **real phone** (28 Dec) | Pass |
| Hold-to-SOS needs a 1.5 s hold (a tap does nothing) | Emulator | Pass |
| App alert wakes a closed app | Emulator | Pass; phone-to-phone not yet |
| 9 shouted Urdu alarm words (hand, table, pocket) | **Real phone**, 26 Dec | **9/9 rang** |
| 3 real screams | Real phone, 26 Dec | 1/3 → scream check added (v5) |
| Everyday life, false checks per hour | Real phone, score diary | v2 1.88/h → v4 **0.37/h** |
| Judge speed | Real phone, 709 calls | **0.20 s** per 3 s window |
| Battery per hour | Real phone, 28 Dec | SheAlert about **0.5 % per hour** (Android's estimate); see below |

### Real-phone test of the final app (v5), 27–28 Dec

The final app on the real phone (Infinix, Android 16), Smart mode, Standard sensitivity, test mode on. A laptop
script told the tester what to do and when (`phone_full_test.py`), and the phone's own score diary was replayed
afterwards (`phone_full_results.py`). The replay of the app's rules matched the phone **exactly** (0 of 125,031
diary rows different), and the tester's own answers matched the phone's log in **20 of 20** acts.

**Staged acts** (one tester, male voice):

| Act | Rang |
|---|---|
| Shouted Urdu alarm words (bachao, madad karo, choro mujhe), phone on a table | **3 of 3** |
| Shout while struggling, and shout standing still, phone locked in a pocket | **2 of 2** |
| Angry shout, scream, silent struggle | 0 of 3 (the scream check heard the scream, but it only records in v5) |
| **Must not ring:** normal talk, loud laugh, walking, sitting down hard, stairs, calling a name, clapping, loud phone call, singing, cough, door knock, children playing | **0 of 12 rang** |
| Time from the start of a shout to the ring | median **4.9 s** (fastest 4.5 s) |

**Sound + motion recorded together** (panel point 3), the same acts replayed through each system:

| System | Shouts + scream (6) | Must not ring (12) | Shout + struggle (1) | Silent struggle (1) |
|---|---|---|---|---|
| Smart (the app) | 4 | **0** | 1 | 0 |
| Sound only | 4 | 0 | 1 | 0 |
| Motion only | 0 | 1 | 1 | 1 |

Small numbers, so this only shows the pattern: motion alone catches a silent struggle but also rings on everyday
movement; Smart keeps the false alarms at zero.

**Everyday life:** **14.2 protected hours** (night, home, and an evening out in busy road traffic and a loud salon;
the tests not counted): **0 "Are you safe?" checks** and 0 scream-check fires. Of 101,367 sound windows, 29 % had a
voice, 0.03 % reached the medium line 0.82, none
reached the strict line 0.92, and none became an alarm (panel point 4, the funnel).

**Checklist on the real phone:** pass for locked screen, wrong PIN refused and right PIN stops, no answer → SOS
screen, **airplane mode** (still rings: all AI runs on the phone), SOS hold button, siren stopped only by the PIN,
location updates during an SOS, **GPS off** (SOS still starts), app swiped away, battery saver, headphones
connected, and **microphone blocked in Motion-only mode** (rang on hard, long movement with the phone in a pocket).
After a **restart** protection is off until she opens the app (a known limit: no start at boot).

**Speed, memory and battery** (panel point 6):

| What | Result |
|---|---|
| Judge time per 3 s window | **184 ms** (36,416 calls) |
| Processor (share of one core, mean) | quiet 16 %, talking 41 %, screen locked 26 % |
| Memory | about 215–231 MB |
| SheAlert's own battery use | about **0.53 % per hour** (Android's estimate: 428 mAh in 12 h 20 min of protection, 6,500 mAh battery), about 4.8 % of all the phone's use |
| Whole phone, 11 h with protection on and normal use (a call, reels, WhatsApp) | 66 % → 13 % |
| Second phone, not used, protection on, 11 h | 74 % → 50 %, about 2.2 % per hour for the whole phone |

### Main results
| What | Result |
|---|---|
| Public benchmark (Stage 1, YAMNet + Ridge) | 73.30 % Macro-F1 |
| Our Urdu test, clean clips: public model / our Ridge / **YAMNet + Whisper** | 43.4 % / 63.1 % / **97.2 %** |
| Same, hard noise | 84.5 % |
| Strangers (RealWorld-Urdu) | 40.1 % (no clear gain: real-world accuracy unknown) |
| Simulated streams, emergencies caught | **62.5 % at 0 false alarms** in 2.67 h; 80.6 % at 1.88 per hour |
| Fusion, false SOS per hour | sound alone 1.50 → **tiered 0.04** |
| Motion alone | 69.4 % threats, 96.1 % falls, 7.6 false/h |
| Scream check (offline) | 62 % of unseen screams (judge 0 %) |
| **Real phone:** judge time | **0.18–0.20 s** per 3 s window |
| **Real phone:** shouted alarm words | **9 of 9** rang |
| **Real phone:** screams (judge) | 1 of 3 |
| **Real phone:** false checks per hour | v2 1.88 → v4 **0.37** (5.37 h evening) → v5 **0 in 14.2 h** (28 Dec) |
| **Real phone (v5):** staged danger acts / must-not-ring acts | **5 of 8** rang / **0 of 12** rang |
| **Real phone:** time to the ring | median **4.9 s** |
| **Real phone:** SheAlert battery | about **0.5 % per hour** |

### Honest weak points (say these before the panel asks)
1. **97.2 % is partly the model knowing our scripted sentences.** Test speakers are new, but the sentences are the
   same. On strangers there is no clear gain.
2. **Stream and fusion numbers are simulated**, not real phone recordings. The same test streams were reused across
   experiments 3–5, so they are a little optimistic. The real-phone fusion check (28 Dec) has only 20 acts.
3. **Small tests:** 62.5 % really means 50–74 %. "0 false alarms in 2.67 h" only proves fewer than about 1.4/h.
4. **Real phone tests are small:** one main tester (a male voice) and 14.2 everyday hours. Zero false alarms in
   14.2 h only proves fewer than about 0.2 per hour; more people, women's voices especially, are needed.
5. **Motion data:** 6 people, mostly men in trousers; stairs confuse it; falls come only from a public dataset.
6. **Screams and angry shouts:** the judge misses them. The scream check heard the one scream on the phone and
   never fired in 14.2 everyday hours, but it only records for now; muffled screams in a pocket are mostly missed.
7. **Battery:** Android's estimate, not a meter; one phone model.
8. **Not built:** the camera module from the SRS; the FastAPI backend (replaced by SMS + Firebase/Cloudflare).

---

## Part 9. The SRS requirements: what we built, what we changed, and why

Our SRS (Version 1.0, Oct 2026) has **52 functional requirements (FR)** in 9 modules and **25 non-functional
requirements (NFR)**. The panel checks that the work follows the approved scope **and that every change is
documented**. "Changed" below means: built in a different way, for a measured reason.

**FR summary:**

| Status | Count | Meaning |
|---|---|---|
| Done as written | 22 | Built and shown by a test or demo |
| Changed (built differently, reason measured) | 16 | e.g. random forest instead of LSTM, native Kotlin instead of Flutter |
| Partly done | 6 | Some of it works; the rest is listed below |
| Not built | 8 | 4 of these are the camera module |

- **Implemented: 38 of 52 (73 %).** Counting partly-done ones: 44 of 52.
- **Without the camera module:** 38 of 48 (79 %).
- The review's target is 60–70 % verified completion.

| ID | Requirement (short) | Status | Evidence / reason |
|---|---|---|---|
| **M1 Motion pipeline** | | | |
| FR-1.1 | Collect accelerometer + gyroscope at 50 Hz | Done | `MotionEngine.kt` (50 Hz grid) |
| FR-1.2 | 2 s windows, 50 % overlap | Done | 100-sample windows, 1 s step |
| FR-1.3 | z-score normalise each window | Changed | 68 orientation-proof features instead (the forest does not need z-scores) |
| FR-1.4 | Window to the model within 20 ms | Partly | Built; time not measured on the phone |
| FR-1.5 | Monitor sensor availability | Not built | – |
| **M2 Motion classification** | | | |
| FR-2.1 | 4 classes with an LSTM | Changed | LSTM built and tested; the **forest** is used: 0.04 vs 1.69 false SOS/h in fusion |
| FR-2.2 | Probability vector per window | Done | [Struggle, Forced, Normal, Fall] |
| FR-2.3 | Subject-disjoint cross-validation | Done | Leave-one-person-out (6 folds) |
| FR-2.4 | Deploy with TensorFlow Lite | Changed | LSTM TFLite exported (100 % match); the app runs the forest with our own Kotlin reader |
| FR-2.5 | Sensor-only fallback | Done | "Motion only" mode |
| FR-2.6 | Placement study | Done | Motion findings §13 (kameez vs trouser pocket) |
| FR-2.7 | LSTM autoencoder baseline | Done | Motion findings §23 |
| FR-2.8 | Collect struggle data from volunteers | Done | 6 people, 1,808 threat windows |
| **M3 Audio cascade** | | | |
| FR-3.0 | Noise cancellation first | Changed | Noise added in training instead (Python module exists, not used on the phone) |
| FR-3.1 | Microphone foreground service | Done | `MonitorService.kt` |
| FR-3.2 | Tier 1 WebRTC VAD | Done | `AudioEngine.kt` |
| FR-3.3 | Tier 2 rule filter | Changed (removed) | It blocked 92–95 % of real distress clips |
| FR-3.4 | YAMNet only after Tier 2 | Changed | The judge runs on every voiced window; a cheaper "doorman" was tested and rejected |
| FR-3.5 | Detect microphone interruption | Not built | – |
| FR-3.6 | Microphone only outside the home geofence | Changed | The microphone runs everywhere (danger can be at home); safe zones skip only motion-only checks |
| **M4 Urdu dataset and YAMNet** | | | |
| FR-4.0 | Integrate public corpora | Done | 8 public datasets, 21,889 clips |
| FR-4.1 | Record original Urdu clips | Done | 1,238 clips, 72 speakers |
| FR-4.2 | Combined corpus | Done | Manifest + 5 speaker-disjoint folds |
| FR-4.3 | MFCC and Mel features | Changed | Log-mel inside YAMNet and Whisper; MFCC not needed |
| FR-4.4 | Fine-tune YAMNet in 2 stages | Changed (tried, rejected) | 66.96 % vs 73.30 % frozen |
| FR-4.5 | TFLite + release the dataset | Partly | TFLite done; dataset not released (voices, consent) |
| **M5 Fusion engine** | | | |
| FR-5.1 | Weighted late fusion | Changed | **Tiered** fusion: 0.04 vs 0.75 false SOS/h for weighted |
| FR-5.2 | Adaptive weights by context | Changed | Not used in the tiered design (Python module only) |
| FR-5.3 | Threshold by ROC | Done | Operating points chosen on validation |
| FR-5.4 | Personal threshold per user | Partly | She chooses Standard/High; no per-user learning |
| FR-5.5 | Ablation, 4 conditions | Done | 6 systems compared |
| **M6 Confirmation window** | | | |
| FR-6.1 | Silent 10 s stage | Changed | One countdown that **rings from the first second** (a silent buzz was missed on 22 Dec) |
| FR-6.2 | Audible 10 s stage | Changed | 30 s (strong sign 15 s), ringing |
| FR-6.3 | Dead man's switch PIN | Done | Only the PIN stops a check or SOS |
| FR-6.4 | Show it reduces false alarms | Done | Real phone: false SOS on talk became PIN-answered checks |
| FR-6.5 | Usability under stress | Not built | Needs a volunteer study |
| **M7 Camera module** | | | |
| FR-7.1 to 7.4 | Camera check, evaluation, fail-safe, < 500 ms | Not built | Descoped: audio + motion first [confirm with supervisor] |
| **M8 SOS delivery** | | | |
| FR-8.1 | Alert with GPS, audio and snapshot | Partly | GPS + map link; no audio or snapshot (privacy, no camera) |
| FR-8.2 | Send by Firebase Cloud Messaging | Done | App alerts via the Cloudflare Worker |
| FR-8.3 | SMS fallback after 60 s | Changed | SMS is sent **at once**, in parallel (better: never waits) |
| FR-8.4 | FastAPI backend | Changed | Free Cloudflare Worker (no card needed) |
| FR-8.5 | Block SOS with no contacts | Partly | Home shows a warning; SOS is logged "no contacts" |
| **M9 App** | | | |
| FR-9.1 | Mandatory onboarding | Done | 4-page setup (native Kotlin instead of Flutter) |
| FR-9.2 | Main dashboard | Done | Home screen |
| FR-9.3 | Three sensitivity modes | Changed | Two sensitivities (Standard/High) + three detection modes (Smart/Sound/Motion) |
| FR-9.4 | Permission health | Done | Settings → Permissions list |
| FR-9.5 | Post-event feedback | Partly | A PIN answer is logged as a false alarm; no feedback form |
| FR-9.6 | Anonymous incident heatmap | Not built | – |
| FR-9.7 | Home location / geofence | Done | Safe zones (GPS) |

**NFR summary** (the review marks NFRs other than model accuracy):

| NFR | Target | Status / evidence |
|---|---|---|
| NFR-1, NFR-2 | Motion window < 20 ms, motion model < 30 ms | Not measured on the phone yet |
| NFR-3, NFR-11 | Camera | Not applicable (no camera); the SOS never depends on a camera |
| NFR-4 | Time from event to check (median, 95th percentile) | **Met**: measured on the real phone, median 4.9 s from the start of the shout (5 acts) |
| NFR-5 | Battery per hour | **Met**: SheAlert about 0.53 % per hour (Android's estimate, 12 h of protection) |
| NFR-6, NFR-7 | Per-class F1 reported | **Met**: motion and audio per-class results reported |
| NFR-8 | Geofence change within 60 s | Emulator only |
| NFR-9 | Fewer false SOS with the window | **Met**: real phone, false SOS on talk became PIN-answered checks |
| NFR-10 | SOS reaches contacts if push fails | **Met (better)**: SMS always sent at once |
| NFR-12 | Notice a lost microphone | Not built |
| NFR-13 | Keep working on motion alone | **Met**: real phone, microphone blocked, Motion-only mode rang on hard movement in a pocket |
| NFR-14 | Keep monitoring when location fails | **Met**: real phone with GPS off, the SOS still starts |
| NFR-15 | Usability under stress (volunteers) | Not done |
| NFR-16 | No wrong PIN cancels | **Met**: only the correct PIN stops it (tests, emulator, real phone) |
| NFR-17 | Backend accepts only authenticated calls | **Met**: no or bad token → `401` (server tests) |
| NFR-18 | Stored data does not identify a person | Partly: motion data uses IDs S01–S08; the score diary has numbers only |
| NFR-19 | No audio leaves the phone | **Met**: all AI on the phone; only location during an SOS |
| NFR-20 | No audio stored | **Met**: the score diary stores numbers only |
| NFR-21 | Automated tests per module | **Met**: 418 tests pass |
| NFR-22 | Models as separate files | **Met**: judge, scream and motion files |
| NFR-23 | Android 10/12/14, three phone tiers | Partly: Android 16 phone + Android 15 emulator |
| NFR-24 | Locked-screen monitoring on many brands | Partly: one brand (Infinix) |
| NFR-25 | Test on an unseen acoustic environment | **Met**: hard noise 84.5 %, strangers 40.1 % (gap reported) |

**NFRs:**
- 15 met with evidence, 6 partly met, 2 not done, 2 not applicable.
- **Quick wins today on the phone:** battery (NFR-5), GPS off (NFR-14), mic blocked in Motion-only mode (NFR-13),
  locked-screen ringing (NFR-24). Each takes 5–10 minutes.

---

## Part 10. How we score on the FYP-II review sheet (30 marks)

| Criterion (max) | Our evidence | Likely level | To reach "Excellent" |
|---|---|---|---|
| Scope & SRS/SDS revisions (3) | Part 9 table: every deviation has a reason; the panel's 7 items addressed | Good (3) → Excellent (4) if the revised SRS/SDS v2.0 is shown | **Finish the SRS/SDS v2.0** with this deviation table and a revision-history row per panel item |
| FR implementation & verified completion (5) | 38 of 52 FRs implemented (73 %), shown by tests and the live demo | Good → Excellent | Show the FR table on a slide; demo the core FRs live |
| NFR compliance (2) | 11 NFRs met with evidence | Good (3) | Measure battery, GPS-off and lock screen on the phone today |
| AI methodology & contribution (6) | Own Urdu dataset, frozen models + own heads, stream training, one-file TFLite export, tiered fusion, scream check | Excellent (4) | Explain clearly what we built vs reused |
| AI evaluation & results (5) | Frozen speaker-disjoint test, CIs, baselines, simulated streams, real failure cases | Excellent (4) | Say the limits first (scripted sentences, simulated streams) |
| Integration & functional testing (3) | All modules run together in the app; 418 tests; end-to-end phone tests; failure tests (no PIN, wrong PIN, no internet) | Good → Excellent | Show the Level-4 test table with real pass/fail |
| Repository & documentation (2) | Shared GitHub repo, attributable commits, CHANGELOG + WORK_LOG with evidence, design docs | Excellent (4) | – |
| Live demo, viva & individual contribution (4) | Live phone demo on unseen input (your own voice) | Depends on the day | **Each member must explain their own part** (Part 13 and slide 17) |

**The three biggest risks to marks:**
1. The SRS/SDS v2.0 revision is not written yet.
2. Each teammate must be able to explain their own module.
3. Real-phone tests have one main tester; more voices (women first) are the next step.

---

## Part 11. The repository map

| Folder | What is inside |
|---|---|
| `shealert_audio_pipeline/` | All audio work: Stage 1 (`head_experiments.py`, `cascade/`, `models/`), our Urdu work (`custom/`), fusion study (`fusion/`), phone exports (`android_export/`), checks (`analysis/`), tests (`tests/`) |
| `shealert_motion_pipeline/` | Motion: preprocessing, windows, splits, augmentation, forest/LSTM, findings (`outputs/findings.md`) |
| `shealert_android/` | The app (Kotlin) and its small server for app-to-app alerts (`server/`) |
| `kaggle_custom/` | Notebooks and packages for long training runs on Kaggle |
| `docs/` | Reports. Start with this file, then `FUSION_AND_PHONE_RESULTS.md`, `CUSTOM_URDU_PROGRESS_REPORT.md`, `FYP2_DEMO_SLIDES_CONTENT.md` |
| `CHANGELOG.md`, `docs/WORK_LOG.md` | Every change with its reason and numbers |
| `audio data set fyp/` | The datasets (not in git: voices and big files) |

**Useful commands** (from the repository folder):
- All Python tests: `py -3.12 -m pytest -q`
- Replay a phone diary: `py -3.12 shealert_audio_pipeline/analysis/replay_score_diary.py <diary.csv>`
- Screams in a diary: `py -3.12 shealert_audio_pipeline/analysis/scream_diary.py <diary.csv>`
- Build the app: see `shealert_android/README.md`
- Live demo on a laptop (microphone): `py -3.12 shealert_audio_pipeline/demo/live_listen.py --mic`
  (experiment 5 is the default; `--wav <file>` runs a recording instead)
- Server tests: `cd shealert_android/server` then `node --test "test/*.test.js"`
- Motion tests: `cd shealert_motion_pipeline` then `py -3.12 -m pytest -q tests`

### Who built what [CONFIRM with the team]

From the Git history (who committed which folders); Git does not always show who did the work.

| Member | Main parts |
|---|---|
| Moaz Hassan Khan Manj (audio lead and app) | Public audio pipeline (73.30 %), our Urdu pipeline and Kaggle notebooks, fusion study, scream check, the Kotlin app (service, rules, "Are you safe?", SOS, contacts, safe zones), phone exports, phone tests and diaries, the 222 Python tests |
| Mahad Jokhio | Whisper features, continuous-listening experiments 3–6 (experiment 5 is the judge), keyword check (rejected), app-to-app alerts (Firebase + Cloudflare Worker) and its 66 server tests, branding, live laptop demo |
| Hunain Ahmed | Motion pipeline: 50 Hz preprocessing, windows, leave-one-person-out splits, augmentation, forest and LSTM baselines (merged 5 Dec) |

---

## Part 12. Words you will hear

| Word | Simple meaning |
|---|---|
| Window | 3 s of sound (checked every 0.5 s) or 2 s of motion (every 1 s) |
| YAMNet | Google's sound model: knows 521 kinds of sounds. We use it frozen |
| Whisper-tiny | OpenAI's speech model: understands words. We use its encoder frozen |
| Ridge / MLP | Small classifiers we trained on top of YAMNet + Whisper |
| Random forest | Many decision trees voting; our motion model |
| TFLite | The file format that runs AI models on Android |
| FP16 / FP32 | Half / full precision numbers. FP16 is smaller; we use it only if it gives the same answers |
| Macro-F1 | One accuracy score that treats all classes equally (0–100 %) |
| Recall | Of the real emergencies, how many were caught |
| False alarms per hour (FA/h) | How often it rings when nothing is wrong |
| k of n | "At least k of the last n windows above the line", e.g. 2 of 4 |
| Threshold / line | The score a window must reach, e.g. 0.92 |
| Smoothing | Averaging the last 3 windows so one odd window does not ring |
| Refractory | Quiet time after an alarm (10 s) so one event rings once |
| Tiered fusion | Strong sign or sound + motion → 15 s check; one weak sign → 30 s check |
| Ask first | Every automatic alarm asks "Are you safe?" before the SOS |
| Speaker-disjoint | Nobody in the test set is in the training set |
| Frozen test (fold 0) | The 255 clips we never tune on; used once for the final score |
| Simulated stream | A long fake recording made from our clips + real noise |
| Score diary | The app's CSV of detector numbers (no audio), used to count false alarms |
| Test mode | The SOS is shown in the app but no real SMS is sent |

---

## Part 13. Ten questions the panel may ask (short answers)

1. **Why not just a panic button?** In an attack she may be held or frozen; SheAlert needs no action.
2. **Why frozen YAMNet and Whisper?** Our data is small; fine-tuning YAMNet made it worse (66.96 % vs 73.30 %).
3. **Why Whisper?** It hears the words, not just loudness: 63.1 % → 97.2 % on our test.
4. **Is 97.2 % real-world?** No. Part of it is the scripted sentences; on strangers there is no clear gain. We say so.
5. **How many false alarms?** On the real phone, the final app (v5): **0 checks in 14.2 everyday hours** (28 Dec),
   and 0 of 12 must-not-ring acts rang. Earlier v4: 0.37 per hour. A check is a PIN entry, not an SOS.
6. **Why does it ask first?** The first phone days sent false SOS on talk and stairs. Phones do the same for fall
   and crash detection: ring, count down, then call.
7. **What if the attacker presses Stop?** Only the secret PIN stops a check or an SOS.
8. **Does it work without internet?** Yes. All AI is on the phone, and SMS needs no internet.
9. **Battery?** Silence and noise are skipped by the voice check; the judge takes 0.2 s per window. The full battery
   measurement is still to do.
10. **What would you do next?** Re-record the test through a phone; more women's motion data in kameez; test the
    scream check on the phone; measure battery.
