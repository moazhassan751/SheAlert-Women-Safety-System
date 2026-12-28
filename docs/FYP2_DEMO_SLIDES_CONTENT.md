# SheAlert: content for the FYP-II demo presentation (28 Dec 2026)

One section per slide of the Air University BSAI template, in the same order. Every number comes from a saved
result file in this repository (source given in brackets). **[CONFIRM]** = we do not have it or the team must check it.

Rules for the slides (so the panel cannot catch us out):
- Say "simulated" for stream and fusion numbers, "offline" for clip tests, and "real phone" only for the phone diaries, the shout test and the 27–28 Dec phone test.
- Always give the false-alarm rate next to a catch rate.
- Do NOT use the old cheat-sheet claims: no camera module, no FastAPI backend, no MLP-only head, no 75.97 / 75.79 / 87.52 / 44.67 % or 8.46 MB.

### Where each review mark comes from (BSAI FYP-II end-semester review, 30 marks)

| Criterion (max marks) | Slides that earn it | Must show |
|---|---|---|
| Scope & SRS/SDS revisions (3) | 2, **2b (new)**, 11 | The panel's 7 revision items and what we did; every deviation from the SRS with its reason |
| FR implementation & verified completion (5) | 4, 10, 11, 19 | 38 of 52 FRs implemented (73 %), shown by tests and the live demo |
| NFR compliance (2) | 11, 15 | Measured non-model NFRs on the real phone: speed, time to ring, battery, CPU/memory, PIN security, offline, GPS off; privacy, server auth, tests |
| AI methodology & contribution (6) | 3, 6, 7 | Own work vs reused; why frozen models; stream training; TFLite export; tiered fusion |
| AI evaluation & results (5) | 8, 9 | Frozen speaker-disjoint test, CIs, baselines, at least one real failure case |
| Integration & functional testing (3) | 14, 15 | End-to-end, interface, failure and performance tests, with real outcomes |
| Repository & documentation (2) | 17, 19 | GitHub repo, commits per member, CHANGELOG / WORK_LOG |
| Live demo, viva & individual contribution (4) | 17, 19 | Live unseen input (own voice); **each member explains their own part** |

---

## Slide 1: Title

- **Project title:** SheAlert: A Passive Women Safety System with On-Device Audio and Motion AI
- **One line:** An Android app that listens and feels for danger in the background (Urdu distress speech, screams, struggle, falls), asks "Are you safe?", and sends an SOS with location if she cannot answer.
- **Members:**
  - Moaz Hassan Khan Manj, [REG. NO.] [CONFIRM]
  - Mahad Jokhio, [REG. NO.] [CONFIRM]
  - Hunain Ahmed, [REG. NO.] [CONFIRM]
- **Group ID:** [FYP-XX] [CONFIRM]
- **Supervisor:** [NAME] [CONFIRM]
- **Department:** Department of Creative Technologies, Air University
- **Demo date:** 28 December 2026

---

## Slide 2: Problem statement, objectives and scope

**PROBLEM**
- **Target users:** women in Pakistan (about 241 million people, Urdu speakers) who travel, commute or live alone.
- **Why current practice falls short:**
  - Safety apps such as bSafe, Shake2Safety and ResQ Pakistan need a deliberate action: unlock, tap SOS, or shake.
  - In an attack the victim may be held, the phone taken, or she may freeze with fear. She cannot press a button.
- **Why AI is needed:** the phone must recognise danger by itself from sound (Urdu "bachao", "madad karo", "choro mujhe", screams, angry shouting) and motion (struggle, being dragged, fall). It must also ignore normal talk, laughter and walking, and no fixed rule can do that.

**PROPOSED SOLUTION**
- **AI task:**
  - Classify each 3 s of sound as Distress / Aggression / Normal.
  - Classify each 2 s of motion as Struggle / Forced / Normal / Fall.
  - Fuse the two into one alarm decision.
- **Input and output:**
  - In: microphone audio (16 kHz) and accelerometer + gyroscope (50 Hz).
  - Out: no alarm, an "Are you safe?" check, or an SOS (SMS with Google Maps link, location updates, siren).
- **How it solves the problem:**
  - Fully passive: no action is needed in a crisis.
  - Runs offline on the phone, and no audio leaves it.
  - Asks first, so a false alarm costs one PIN entry, not a panicked family.

**OBJECTIVES**
1. **AI:** detect Urdu distress speech, screams and struggle on the phone in real time.
2. **System:** a working native Android app with protection service, "Are you safe?" PIN check, SOS by SMS and location, contacts and safe zones.
3. **Evaluation:**
   - Measure on speakers and people never seen in training.
   - Report false alarms per hour, not only accuracy.
   - Test on a real phone.

**Scope:**
- Android phone (tested on Infinix X6878, Android 16).
- Urdu + English audio, 3 sound classes.
- Phone-in-pocket motion.
- SMS SOS plus optional app-to-app alerts.

**Exclusions:**
- Camera module (in the SRS, not built).
- iPhone.
- Police/control-room integration.
- Smartwatch.
- Detecting who the attacker is.

---

## Slide 2b (add this extra slide): Approved scope, panel revisions and deviations

**The panel's 7 items from the 60 % review, and what we did:**

| # | Panel asked | What we did (evidence) |
|---|---|---|
| 1 | Improve audio or explain its failure; separate the baseline from the rejected fine-tuning | Frozen YAMNet + Ridge 73.30 % (public); fine-tuning rejected (66.96 %); own Urdu data 43.4 % → 63.1 % → **97.2 %** with Whisper; continuous listening, experiment 5 chosen |
| 2 | Representative, subject-diverse motion data | Leave-one-person-out on 6 people; augmentation study; kameez placement study; forest kept for fusion (0.04 vs 1.69 false SOS/h) |
| 3 | Real multimodal fusion vs single modalities | Tiered fusion study (false SOS 1.50 → 0.04/h, simulated) + **real phone, 28 Dec**: the same 20 acts recorded with sound and motion together: Smart 0 of 12 false, motion alone 1 of 12 false |
| 4 | Distress rejection per tier | Tier 2 removed (it blocked 92–95 % of real distress); a YAMNet-only "doorman" tested and rejected; the judge runs on every voice window |
| 5 | Validation-only thresholds, no leakage, per-class / out-of-distribution results | Frozen fold 0, speaker-disjoint folds checked by tests, RealWorld-Urdu out-of-distribution check; phone thresholds set on phone diaries only |
| 6 | Real Android latency, battery | Real phone: **0.18 s per window**, ring **4.9 s** after the shout starts, SheAlert **≈ 0.5 % battery/h**, 215–231 MB memory |
| 7 | False alarms per monitoring hour | Real phone: **1.88 → 0.37 checks/h** (v4) → **0 in 14.2 h** (final v5, 28 Dec); ask-first design, so a false check is not a false SOS |

**Main deviations from the approved SRS (each with a measured reason):**
- Random forest instead of the LSTM for motion: fewer false SOS inside fusion.
- Native Kotlin instead of Flutter.
- Tiered fusion instead of a weighted sum: 0.04 vs 0.75 false SOS/h.
- Tier 2 filter removed: it blocked real distress.
- Free Cloudflare Worker instead of FastAPI.
- SMS sent at once instead of after 60 s.
- One ringing countdown instead of a silent stage: a silent buzz was missed on a real phone.
- Camera module not built [confirm the descope with the supervisor].

---

## Slide 3: Existing solutions and proposed contribution

| Existing approach / reference | What it does | Gap / limitation | Our contribution |
|---|---|---|---|
| bSafe, Shake2Safety (apps) | SOS button or shake, GPS sharing | Needs an action; fails if she is held or in shock; does not judge danger | Passive detection, no action needed |
| ResQ Pakistan, Himmat Plus (apps) | Manual SOS, police link | Manual only; no AI; no audio or motion analysis | Audio + motion AI with Urdu support |
| Women-safety app research (Chand & Paul 2015; Yarrabothu & Thota 2015, "Abhaya"; Kumar & Lenin Fred 2018) | Reviews and apps built on manual triggers | English-only audio; no Urdu assault-distress dataset found | Own Urdu distress dataset (1,238 clips, 72 speakers) |
| Audio event classification (YAMNet/VGGish, Hershey et al. 2017; AudioSet, Gemmeke et al. 2017) | General sound labels (521 classes) | Not trained on Urdu distress words; we measured 43 % Macro-F1 on our Urdu test | Frozen YAMNet + Whisper-tiny features + own heads trained on Urdu: 97.2 % clean clips (scripted-sentence caveat) |
| **Proposed: SheAlert** | Continuous on-phone listening + motion + tiered fusion + ask-first alarm | – | Simulated: 62.5 % of emergencies at 0 false alarms in 2.67 h; real phone: false checks 1.88/h → 0.37/h → **0 in 14.2 h** (final app) |

**What we developed versus reused:**
- **Reused:**
  - YAMNet (Google, frozen) and the Whisper-tiny encoder (OpenAI, frozen)
  - TensorFlow / TFLite, scikit-learn
  - WebRTC voice detector
  - public datasets (CREMA-D, RAVDESS, SEMOUR+, UrduSpeech, UrduSER, ESC-50, UrbanSound8K, AudioSet, MobiAct)
  - Firebase and a Cloudflare Worker (free tier) for app-to-app alerts
- **Our own work:**
  - the Urdu distress dataset and its recording
  - the speaker-disjoint splits and frozen test
  - all classifier heads (Ridge, MLP, ensemble), stream-style training and simulated-stream evaluation
  - the TFLite export of YAMNet + Whisper + head as one file
  - the motion pipeline and features (68 orientation-proof features)
  - the tiered fusion rules, the scream check
  - the full Kotlin app and the phone score diary with its replay tools

---

## Slide 4: Major modules and implementation status

| Module | Type | Core functionality | Status / evidence |
|---|---|---|---|
| M3/M4 Audio detector (Urdu) | Core AI | 3 s windows every 0.5 s → voice check → judge (YAMNet + Whisper-tiny → Ridge + MLP) → Distress / Aggression / Normal | Done. Frozen custom test: 97.2 % Macro-F1 on clips. Simulated streams: 62.5 % at 0 FA/h. Runs on the phone in 0.20 s per window |
| Scream check (new, v5) | Core AI | YAMNet "Screaming" score, 0.45 in 2 of 4 windows | Built (record-only). Offline: 62.4 % of unseen screams vs 0 % before |
| M1/M2 Motion detector | Core AI | 2 s × 50 Hz windows → random forest (68 features) → Struggle / Forced / Normal / Fall | Done. Unseen people: 69.4 % threats, 96.1 % falls at 7.6 everyday FA/h |
| M5 Tiered fusion | AI + SE | Strong sound, or sound + motion together → strong check (15 s); one sign → check (30 s) | Done. Simulated: false SOS 1.50/h → 0.04/h |
| M6 "Are you safe?" check | SE | Rings like an alarm clock; PIN = safe; no answer = SOS | Done; emulator + real phone |
| M8 SOS delivery | SE | SMS + map link to all contacts, location every 2/5 min, siren, "I'm safe" SMS, app-to-app alert | Done; SMS in test mode on the phone; app-to-app on emulator |
| Supporting features | SE | Contacts, safe zones (GPS), Activity statistics, demo buttons, setup wizard | Done |
| M7 Camera verification | AI | (in SRS) | Not built, out of final scope [CONFIRM with supervisor] |

**Progress:**
- 8 of 9 SRS modules built (M1–M6, M8, M9; camera M7 not built).
- 38 of 52 FRs implemented (22 as written + 16 changed with a reason); 6 partly done; 8 not built (4 are camera).
- All 4 AI parts evaluated (audio, scream, motion, fusion): offline and simulated, plus a full real-phone test (27–28 Dec).

---

## Slide 5: Dataset description and preparation

**DATA SOURCE**

| Dataset | Source | Size | Labels |
|---|---|---|---|
| Public audio | CREMA-D, RAVDESS, SEMOUR+, UrduSpeech, UrduSER, ESC-50, UrbanSound8K, AudioSet screams (public downloads) | 31,956 harvested → 30,264 after quality checks → 22,368 training manifest; 21,889 used in the benchmark | Distress 33.4 % / Aggression 29.7 % / Normal 36.9 % |
| **Own Urdu dataset** | Recorded by the team, with consent | 1,238 clips, 72 speakers. Phrases: "bachao", "madad karo", "choro mujhe", angry shouting, normal talk | Distress / Aggression / Normal |
| RealWorld-Urdu | Internet clips (strangers) | 76 clips | Out-of-distribution check only |
| Own motion | phyphox app, phone in the pocket | Struggle 901 and Forced 907 windows from 6 people (S01–S06); own Normal 1,116 windows (4 people, kameez pocket) | Struggle / Forced / Normal |
| MobiAct (public) | Public fall/everyday dataset | 1,880 fall windows + 1,000 everyday windows | Fall / Normal |
| Nonspeech7k, VocalSound, ESC-50 laughs | Public | 605 screams; 440 laughs | Used only to test the scream check and laughter |

**PREPARATION**
- **Cleaning (audio):**
  - Quality rules: ≥ 0.3 s, SNR ≥ 3 dB, clipping check. 1,692 clips rejected (1,307 low SNR, 323 clipped, 62 too short).
  - Resampled to 16 kHz, 3 s windows.
- **Cleaning (motion):** 50 Hz common grid, anti-alias low-pass for faster phones, calm start/end of each recording dropped.
- **Augmentation:**
  - Audio: background noise from a split noise pool, gain changes, pocket-muffle and cheap-mic filters, simulated continuous streams.
  - Motion: jitter, scaling, rotation ≤ 15°, time/magnitude warp.
- **Imbalance:** Normal capped at ≤ 40 %; class weights; motion minority classes topped up with capped copies.
- **Privacy:**
  - No audio or recordings in git, and the app stores no audio.
  - Motion files are renamed to S01…S08; the identifying files stay private.

**DATA SPLIT & EVIDENCE**
- **Audio:**
  - 5 speaker-disjoint folds; nobody is in both training and testing (0 shared speakers, checked by an automated test).
  - **Fold 0 of our own dataset is the frozen test:** 14 speakers, 255 clips (112 Distress, 75 Aggression, 68 Normal). It is never used for training or tuning.
- **Motion:** leave-one-person-out (train on 5 people, test on the 6th).
- **Phone thresholds:** set on the phone's own score diary, never on the frozen test.
- **Known limitations:**
  - Own test clips were recorded in a quiet room with scripted sentences.
  - Motion comes from only 6 people, mostly in trousers.
  - Falls come only from MobiAct.

*Insert: a pie chart of the class balance, a table of the 5 folds, and 2–3 sample waveforms or spectrograms labelled with their class.*

---

## Slide 6: Proposed AI methodology

| INPUT | PREPARE | AI METHOD | OUTPUT |
|---|---|---|---|
| Microphone, 16 kHz; accelerometer + gyroscope, 50 Hz | 3 s sound window every 0.5 s; voice check (loudness + WebRTC VAD); peak normalise. 2 s motion window; 68 orientation-proof features | Frozen YAMNet (2,048 numbers) + Whisper-tiny encoder → Ridge + MLP judge, 3-window smoothing; YAMNet "Screaming" score; random forest for motion; tiered fusion rules | Distress probability → nothing / "Are you safe?" 30 s / strong check 15 s → SOS if no PIN |

**Method selection:**
- **Frozen pretrained models:** our dataset is small (1,238 clips). Fine-tuning YAMNet was tried and was worse (66.96 % vs 73.30 %).
- **Whisper:** it understands *words*, so it hears "bachao" instead of only loudness. Adding it lifted the clean Urdu test from 63.1 % to 97.2 %.
- **Forest for motion:** it beats the LSTM inside fusion (0.04 vs 1.69 false SOS/h) and keeps falls (96 %).
- **Tiered fusion:** it cuts false SOS 37-fold compared with audio alone (simulated).

---

## Slide 7: AI model architecture and implementation

**SELECTED METHOD**
- **Model:**
  - Audio judge = YAMNet (MobileNet-v1, frozen) + Whisper-tiny encoder (frozen) → standard scaler → Ridge + MLP ensemble ("experiment 5").
  - Motion = random forest, 300 trees.
- **Input and output:**
  - Audio: [48,000] samples (3 s @ 16 kHz) → [3] probabilities (Distress, Aggression, Normal).
  - Scream: [48,000] → [8] YAMNet class scores.
  - Motion: [100 × 6] → 68 features → [4] probabilities.
- **Key components:** YAMNet embedding (mean + max), Whisper-tiny encoder on the 3 s window (rebuilt in TensorFlow so it runs as TFLite), 3-window smoothing, k-of-n alarm rules.
- **Reason for selection:** experiment 5 was the best of experiments 3–5 on validation; experiment 6 gave no gain on the test, so experiment 5 stays.

**IMPLEMENTATION**
- **Training:**
  - Heads trained on windows cut from 16 h of simulated continuous audio (folds 1–4).
  - Harder simulated audio: louder backgrounds, phrases closer together.
- **Configuration:**
  - Ridge + MLP averaged, smoothing over 3 windows.
  - Phone lines: strict 0.92 in 1 of 4 windows (strong check), medium 0.82 in 4 of 4 (check).
  - Scream 0.45 in 2 of 4.
  - Motion p ≥ 0.95 in 2 of 3, within 10 s of sound.
- **Framework and compute:** Python, TensorFlow 2, scikit-learn, Kaggle (free GPU) for long runs. Android: Kotlin + Jetpack Compose, TensorFlow Lite.
- **Model versions:**
  - `shealert_judge_fp16.tflite` (22.6 MB, FP16, 100 % class agreement with Python)
  - `shealert_scream_fp32.tflite` (14.3 MB; FP16 failed parity so FP32 is used)
  - `motion_rf_v2.bin` (12 MB; Kotlin reader matches scikit-learn to 4e-9)

**STUDENT CONTRIBUTION**
- **Implemented:**
  - all heads, stream-style training and simulated streams
  - the one-file TFLite export of YAMNet + Whisper
  - the motion features and forest reader in Kotlin
  - fusion rules, the ask-first alarm, the score diary and its replay tools
- **Adaptations:**
  - thresholds re-set from real phone data (v3, v4)
  - the scream check added when the judge missed screams (v5)
- **Experiments:** 6 audio stream experiments, Whisper sizes (tiny/base/small) and word hints (rejected), a YAMNet-only "doorman" (rejected), motion LSTM/CNN/autoencoder/augmentation, a fusion study (6 systems).
- **Reused:** YAMNet and Whisper weights (frozen), the WebRTC VAD.

*Replace the first panel with the architecture diagram (Slide 11).*

---

## Slide 8: AI model evaluation and results

| Metric (unit) | Test set / protocol | Target or baseline | Actual result |
|---|---|---|---|
| **Primary:** emergencies caught (event recall) at a fixed false-alarm level | Simulated test streams: 2.67 h, 72 Distress events, frozen fold-0 speakers | Old clip model: 0–3 % at ≤ 1 FA/h | **62.5 % [50.3, 73.6] at 0 false alarms; 80.6 % [69.5, 88.9] at 1.88 FA/h** |
| **Secondary:** Macro-F1 on clips | Frozen custom test, 14 unseen speakers, 255 clips | Public-only model: 43.4 %; own-data Ridge: 63.1 % | **97.2 % [93.5, 99.6]** (part of it recognises our scripted sentences) |
| Public benchmark Macro-F1 | 5-fold speaker-disjoint, 21,889 public clips | – | Ridge 73.30 %; ensemble 75.05 % |
| **Robustness** | Same test in hard noise; RealWorld-Urdu strangers | Clean 97.2 % | Hard noise 84.5 %; moderate noise 92.5 %; RealWorld-Urdu 40.1 % (vs 37.5 %, no clear gain) |
| Motion (alone) | Leave-one-person-out streams, 48.5 h everyday motion | – | Threats 69.4 %, falls 96.1 %, at 7.6 everyday FA/h |
| Fusion (whole system) | Simulated pairing, test people + test streams | Audio alone: 1.50 false SOS/h | **Tiered: 0.04 false SOS/h**, scream + struggle 76.0 % [64.9, 85.6], falls 94.2 % |
| Scream check (offline) | Unseen Nonspeech7k screams, report half | Judge: 0 % | **62.4 % [52.8, 71.8]**; Urdu talk 0 %; laughter 1.1 %; crying 8.6 % |
| **Inference time** | Real phone (Infinix X6878), 36,416 judge calls | Must be < 0.5 s (window step) | **0.18 s per 3 s window** (laptop 60–100 ms) |
| **Time to ring** | Real phone, 5 shouts, 28 Dec | – | median **4.9 s** from the start of the shout |
| **Battery** | Real phone, 12 h of protection (Android's estimate) | – | SheAlert **≈ 0.53 % per hour** |
| Real-phone false checks | Phone score diary, everyday life | 22 Dec app: 1.88 checks/h | v4: 0.37 checks/h (5.37 h) → final v5: **0 checks in 14.2 h** (28 Dec) |

**Evidence:** attach the stream recall vs false-alarm curve (`output/stream_boost/`), the fusion table (`docs/FUSION_AND_PHONE_RESULTS.md` section 2), and a screenshot of the Activity tab.

---

## Slide 9: Comparative analysis and error analysis

**COMPARISON (same test, same metric)**
- **Clip Macro-F1, frozen custom test:** public-only 43.4 % → own-data Ridge 63.1 % → **YAMNet + Whisper 97.2 %**.
- **Simulated streams, event recall at about 1 FA/h:**

  | Model | Event recall at about 1 FA/h |
  |---|---|
  | Clip model | 0–3 % |
  | Stream-trained | 9.7 % |
  | Two-stage + Whisper | 26.4 % |
  | Experiment 4 | 50 % |
  | **Experiment 5** | **62.5 % (at 0 FA)** |
- **Fusion, false SOS/h:** audio alone 1.50; motion alone 5.34; OR 5.31; AND 0.88; **tiered 0.04**.
- **Screams:** judge 0 % → scream check 62.4 %.

**ERROR CASES (real ones from our phone tests)**

| Failed input | Expected vs actual | Likely reason | Frequency / severity |
|---|---|---|---|
| Loudly calling a friend's name ("Ali!") | Nothing → strong-sign check rang (v3) | The sound model hears *how* (loud, high pitch), not only *what* | 5 times in 5.37 h with v3; v4 (0.92) → 0 strong checks |
| Light laugh while talking | Nothing → check rang | Laugh + talk looks like distress energy | Rare after v4; offline 0 of 440 laughs |
| Real scream on the phone | Check → missed (1 of 3 caught) | Judge learned spoken phrases, not screams | High severity → scream check added (v5) |
| Phone in pocket on stairs (22 Dec, High sensitivity) | Nothing → motion-only check, silent buzz missed, **SOS sent** | Stairs look like struggle to the forest | Fixed: Standard default (motion alone never alarms), the check now rings |
| Scream from inside a pocket | Detected → mostly missed (5.7 %) | Cloth removes the high frequencies | Known limit: say it honestly |

**LIMITATIONS & MITIGATION**
- **Unseen conditions:** stream and fusion numbers are simulated; our test sentences are scripted; motion comes from 6 people, mostly men in trousers.
- **Uncertainty:** small tests, so wide CIs (62.5 % means 50–74 %). "0 false alarms" only proves fewer than about 1.4/h.
- **Safeguards:**
  - Every automatic alarm asks first ("Are you safe?", 30 s; strong sign 15 s).
  - The PIN stops the check or the SOS.
  - Sound is ignored while the alarm itself rings.
  - Test mode for demos.
- **Planned:** re-record the test through a phone; more everyday data; more women's motion data; scream check measured on the phone.

---

## Slide 10: Completed modules

| Module | Implemented features | Test / evaluation evidence | Developed by [CONFIRM] |
|---|---|---|---|
| Audio detector (core AI) | Public pipeline (QC, splits, YAMNet + Ridge), Urdu dataset pipeline, phone judge TFLite | 73.30 % public; 97.2 % clean Urdu clips; FP16 parity 100 % | Moaz (public + custom pipeline, export); Mahad (Whisper features, experiments 3–6) |
| Continuous listening + scream check | Stream-trained judge (exp. 5), smoothing, k-of-n rules, scream check | 62.5 % at 0 FA (simulated); scream 62.4 % offline | Mahad (exp. 3–6); Moaz (rules, scream check) |
| Motion detector | phyphox data, preprocessing, leave-one-person-out, augmentation, forest/LSTM | 69.4 % threats, 96.1 % falls at 7.6 FA/h | Hunain (pipeline, data, LSTM TFLite); Moaz (stream tests, augmentation, Kotlin port) |
| Fusion + Android app (integration) | Protection service, tiered fusion, "Are you safe?", SOS, contacts, safe zones, Activity, demo | 99 Kotlin tests; emulator checks; real phone use 18–27 Dec | Moaz |
| App-to-app alerts + branding | Linked-contact full-screen SOS (Firebase + Cloudflare), logo and redesign | Emulator: woke the screen with the app closed | Mahad |

**Demo:** show the app protecting live on the phone (see Slide 18).

---

## Slide 11: Functional and non-functional requirements

| ID / type | Key requirement | Acceptance target | Status / evidence |
|---|---|---|---|
| FR-3.x (core AI) | Detect Urdu distress speech from the microphone | Alarm on "bachao" / "madad karo" | **Met**: 9/9 shouted alarm words (26 Dec) and 5/5 shouts in the final test (28 Dec) rang on the real phone |
| FR-2.x (core AI) | Detect struggle / fall from motion | Threats and falls caught at a low false-alarm rate | **Met (changed)**: random forest instead of LSTM; 69.4 % / 96.1 % at 7.6 FA/h |
| FR-6.x (supporting) | "Are you safe?" window; only the PIN cancels | PIN stops it; no answer → SOS | **Met**: emulator + phone; 30 s / 15 s, rings |
| FR-8.x (supporting) | SOS to contacts with location | SMS + map link, updates | **Met** in test mode; real SMS delivery [CONFIRM if tested] |
| NFR (AI performance) | Few false alarms in daily life | ≤ 1 check per hour | **0 checks in 14.2 h** (final app, real phone, night, home, busy traffic, loud salon); 0 of 12 must-not-ring acts |
| NFR (latency) | Judge faster than the window step | < 0.5 s per window | **0.18 s** on the real phone; ring 4.9 s after the shout starts |
| NFR-16 (security) | Attacker cannot cancel without the PIN | Only the PIN stops it | **Met**: the PIN is the only stop |
| NFR-19/20 (privacy) | No audio leaves the phone or is stored | 0 audio files saved | **Met**: the score diary saves numbers only |
| NFR-17 (backend security) | Server accepts only signed-in calls | No token → rejected | **Met**: `401` without a valid token (server tests) |
| NFR-10 (delivery) | SOS reaches contacts if push fails | SMS fallback | **Met (better)**: SMS always sent at once, in parallel |
| NFR-21 (quality) | Automated tests per module | Tests pass | **Met**: 418 tests pass (222 Python, 99 app, 66 server, 31 motion) |
| NFR-5 (battery) | Battery per hour reported | Measured on the phone | **Met**: SheAlert ≈ 0.53 %/h (Android's estimate); idle second phone with protection on 2.2 %/h in total |
| NFR-14 (location fails) | Keep working with GPS off | SOS still sent | **Met**: real phone, GPS off, SOS starts |
| NFR-13 (mic blocked) | Keep working on motion alone | Rings without the microphone | **Met**: real phone, mic blocked, Motion-only rang on hard movement in a pocket |

**Coverage:**
- **FRs: 38 of 52 implemented (73 %)**: 22 as written, 16 changed with a reason, 6 partly done, 8 not built (4 camera).
- **NFRs: 15 of 23 applicable met with evidence, 6 partly met, 2 not done** (2 more are camera-only).
- Full table, one row per FR and NFR: `docs/HOW_SHEALERT_WORKS.md` Part 9.

---

## Slide 12: Overall system architecture

| Layer | Contents |
|---|---|
| **PRESENTATION** | Android app (Kotlin + Jetpack Compose): Home (protection on/off, live levels, demo card), "Are you safe?" PIN screen (over the lock screen), Contacts, Safe zones, Activity, Settings, setup wizard. **In:** voice, motion, PIN, taps. **Out:** ringing check, siren, SMS, notifications |
| **APPLICATION** | On the phone: MonitorService (foreground service, microphone + sensors); TieredFusion rules; ask-first manager (30 s / 15 s); SOS manager (SMS + map link, location every 2/5 min, siren, "I'm safe"); safe-zone check (GPS); test mode. **Backend (only for app-to-app alerts):** Cloudflare Worker (JavaScript; endpoints register / code / link / unlink / alert / links; checks the Firebase sign-in token on every call; 10 alerts per minute limit) + Firebase (anonymous sign-in, Firestore for links, Cloud Messaging to wake the contact's phone) |
| **AI PROCESSING** | On the phone, offline: voice check (RMS + WebRTC VAD) → judge TFLite (YAMNet + Whisper-tiny + Ridge/MLP) → smoothing → k-of-n; scream check TFLite; motion forest (68 features); fusion |
| **DATA & RESOURCES** | Model files in app assets (judge 22.6 MB, scream 14.3 MB, motion 12 MB); settings and contacts stored on the phone; score diary CSV (numbers only, no audio); training data and results in the Git repository |

**Design choices:**
- All AI runs on the phone: it works with no internet, and no audio leaves the phone.
- SMS is the main delivery channel; app-to-app alerts are an extra.
- Each model is a separate file.

---

## Slide 13: Use case diagram

- **System:** SheAlert
- **Actors:**
  - **User (woman)**, primary.
  - **Emergency contact**, receives the SMS or app alert.
  - **Phone sensors / timer**, system actor.
  - No admin role: the app is offline and has no admin panel. Show "Developer: reviews the score diary" only if the template needs a second actor.
- **Use cases:**
  - Set up (PIN, contacts, permissions)
  - Start / stop protection
  - *Detect danger automatically* (includes: analyse sound, analyse motion, fuse)
  - Answer "Are you safe?" (enter the PIN)
  - Send SOS (SMS + location + siren; extends "Answer" when there is no answer)
  - Hold-to-SOS (manual)
  - Stop SOS (PIN → "I'm safe" SMS)
  - Manage safe zones
  - View activity
  - Run demo / test mode
  - Receive SOS alert (contact)

---

## Slide 14: System workflow / activity diagram

Main path (lanes: User | System):

1. **User:** starts protection.
2. **System, every 0.5 s:** takes the last 3 s of sound.
3. **Decision "Voice present?"**
   - No → skip (saves battery).
   - Yes → judge + scream check → smooth over 3 windows.
4. **System:** reads motion every second (phone put away: screen off and pocket).
5. **Decision "Danger?"**
   - Strict sound line, or sound + motion within 10 s → **strong check, 15 s**.
   - Medium sound line → **check, 30 s**.
   - Otherwise → keep listening.
6. **System:** the check rings and vibrates (also over the lock screen).
7. **Decision "PIN entered in time?"**
   - Yes → logged as a false alarm, protection continues.
   - No → **SOS**: SMS + map link to every contact, siren, location every 2/5 min.
8. **User:** enters the PIN → SOS stops → "I'm safe" SMS.
- **Exception path:** while a check or SOS rings, and for 7 s after, sound is ignored (the mic hears the alarm); a model fails to load → the rest keeps running.

---

## Slide 15: System integration and testing

| Test scenario | Input / condition | Expected outcome | Actual outcome / status |
|---|---|---|---|
| End-to-end, shouted alarm words | Real phone, 9 shouted Urdu alarm words (26 Dec) | "Are you safe?" rings | **9/9 pass** |
| End-to-end, real screams | Real phone, 3 screams | Check rings | **1/3: fail** → scream check v5 (62 % offline; on the phone it heard 1/1 scream and never fired in 14.2 h; records only) |
| Everyday life (false alarms) | Phone diary, 26–27 Dec evening, 5.37 h | ≤ 1 check/h | **0.37/h (v4): pass**; 22 Dec app would have rung 21 times |
| Everyday life, final app | Phone diary, 28 Dec night + day (incl. road traffic, salon), 14.2 h | ≤ 1 check/h | **0 checks: pass** |
| Final app, staged acts | Real phone, 28 Dec, guided script | Danger rings, normal does not | Danger **5/8**; must-not-ring **0/12: pass** |
| Failure cases on the phone | Airplane mode, GPS off, mic blocked (Motion only), app swiped away, battery saver, wrong PIN, headphones | Keeps working | **All pass** (28 Dec) |
| Model interface: TFLite vs Python | Fold-2 clips + silence + hiss | Same class | **100 % agreement (FP16 judge): pass** |
| Motion reader vs scikit-learn | Real windows | Same output | **≤ 4e-9 difference: pass** |
| Locked phone | Lock the phone, shout | Wakes, rings over the lock screen | **Pass** on emulator and real phone (28 Dec) |
| Failure: no answer | Strong check, no PIN | SOS after 15 s | **Pass** (test mode: SMS written to the timeline) |
| Failure: attacker presses Stop | Stop without the PIN | SOS continues | **Pass**: only the PIN stops it |
| Failure: scream model missing | Asset not loaded | App runs as v4 | By design (code path); not tested on the phone |
| Performance | Real phone, 36,416 judge calls | < 0.5 s per window | **0.18 s: pass**; SheAlert ≈ 0.53 % battery per hour |
| Backend: no sign-in token | Call the server without or with a bad token | Rejected | **`401`: pass** (66 server tests) |
| Backend: link code reused or expired | Second use / after 15 min | Rejected | **Pass** (server tests) |
| App alert to a linked contact | SOS with the app closed on the receiver | Full-screen alarm | **Pass on emulator**; phone-to-phone not yet |
| No internet during an SOS | App alert fails | SMS still sent; retry after 30 s | **Pass** (emulator) |
| Regression | All automated tests | Pass | **418 pass: 222 Python, 99 app, 66 server, 31 motion** |

---

## Slide 16: User interface and key features

Screenshots to take on the phone:
1. **Home:** protection on, live sound level, sensitivity "Standard", demo card.
2. **"Are you safe?":** the ringing check with the countdown and the PIN pad (full screen, over the lock screen).
3. **SOS active:** siren, "SOS sent to N contacts", location updates.
4. **Activity:** time protected, checks, false alarms per hour, judge time per check, timeline.
5. Contacts / safe zones / Settings (sensitivity, countdown 15/30/60 s, test mode, "Scream check rings").

**Demonstrate:** shout "Bachao!" → the check rings → enter the PIN (false alarm logged). Then the demo "strong scream" → let it run out → SOS → stop with the PIN → "I'm safe".

---

## Slide 17: Individual contribution of group members [CONFIRM with the team]

From the Git history (who committed which folders). **Check this with Mahad and Hunain before the slide.** Git only shows who committed, not always who did the work.

**Moaz Hassan Khan Manj (audio lead and app)**
- **AI:**
  - public audio pipeline (corpus, quality checks, speaker-disjoint folds, YAMNet + Ridge 73.30 %)
  - custom Urdu pipeline and Kaggle notebooks 01–05
  - fusion study
  - motion stream tests and augmentation
  - scream check
- **Software:**
  - native Kotlin app (service, rules, "Are you safe?", SOS, contacts, safe zones, Activity)
  - one-file TFLite export of the judge, Kotlin port of the motion forest
- **Testing:**
  - real-phone tests 18–27 Dec, score diary and replay tools
  - v3/v4 thresholds, shout test
  - the 222 Python tests and the app's alarm-rule tests
- **Evidence:** about 200 commits; `shealert_audio_pipeline/`, `shealert_android/`, `docs/FUSION_AND_PHONE_RESULTS.md`

**Mahad Jokhio**
- **AI:**
  - Whisper features (YAMNet + Whisper-tiny)
  - continuous-listening experiments 3–6; experiment 5 is the judge in the app
  - Whisper keyword check (tested, rejected)
- **Software:**
  - app-to-app SOS alerts (Firebase + Cloudflare Worker, link codes, full-screen incoming SOS) and its 66 server tests
  - app branding and redesign
  - live laptop demo
- **Evidence:** 28 commits; `shealert_audio_pipeline/custom/stream_*.py`, `shealert_android/server/`

**Hunain Ahmed**
- **AI:**
  - motion-sensing pipeline (Modules 1–2): preprocessing to 50 Hz, windowing, leave-one-person-out splits, augmentation
  - random forest and LSTM baselines, LSTM TFLite export
- **Data:** motion recordings with phyphox [CONFIRM: who recorded which people]
- **Evidence:** `shealert_motion_pipeline/` (merged 5 Dec, PR #1)

**Team collaboration:**
- One shared GitHub repository with feature branches and merges.
- CHANGELOG and WORK_LOG with evidence for every change.
- Automated tests.
- Shared handoff zips for datasets.

---

## Slide 18: Remaining work, limitations and timeline

| Remaining task / limitation | Planned action | Owner [CONFIRM] | Due date [CONFIRM] |
|---|---|---|---|
| Stream results are simulated; test sentences scripted | Re-record the frozen test through a phone; collect unscripted phrases from new speakers | Moaz + Mahad | [date] |
| Scream check: rings or record only | 0 everyday fires in 14.2 h so far; collect more days, then switch to "rings" | Moaz | [date] |
| Motion data: 6 people, mostly men in trousers; stairs confuse it | Record women in kameez/abaya pockets; re-test LSTM vs forest | Hunain | [date] |
| More voices on the phone (women first) | Guided phone test with more people | Team | [date] |
| Real SMS delivery and lock-screen ringing on several phones | Test on 2–3 other Android brands | Team | [date] |
| Final verification | Re-run all tests + phone checks, final APK, revised SRS/SDS | Team | [date] |

**Completion target:** [final submission date] [CONFIRM]

**Major risk:** false alarms in real life (talk, laughter, stairs). Mitigation: ask first with a ringing check, phone-set thresholds (1.88 → 0.37 checks/h → 0 in 14.2 h), and motion never alarms alone at Standard sensitivity.

---

## Slide 19: Live demonstration and questions

**LIVE DEMO (about 4 minutes; phone in test mode, so no real SMS)**
1. **Unseen input:** start protection, then shout "Bachao!" / "Madad karo!" at the phone.
2. **AI pipeline:** the voice check → judge → the "Are you safe?" check rings (30 s) → enter the PIN → Activity shows a false alarm.
3. **Strong sign + SOS:** demo button "Strong scream" → 15 s → let it run out → SOS screen and siren → timeline shows the SMS with the map link → stop with the PIN → "I'm safe".
4. **Locked phone:** "Shout in 10 s (lock the phone)" → lock it → it wakes and rings over the lock screen.
5. **Failure case (honest):** talk and laugh normally → nothing rings. Explain that a muffled scream in a pocket is mostly missed, and that loud name-calling used to ring before v4.

**LINKS AND CONTACT**
- **Repository:** https://github.com/moazhassan751/SheAlert-Women-Safety-System
- **Demo:** APK on the phone (no web URL)
- **Contact:** [team email] [CONFIRM]

**Be ready to explain:**
- why frozen models (small data)
- why Whisper (understands words)
- why the forest over the LSTM (false SOS inside fusion)
- why ask first (phone tests)
- who did what

---

## Quick numbers card (for questions)

| Question | Answer |
|---|---|
| Best audio result? | 97.2 % clean clips (scripted caveat); 62.5 % of emergencies at 0 false alarms (simulated) |
| Public benchmark? | Ridge 73.30 % Macro-F1; fine-tuning YAMNet rejected (66.96 %) |
| False alarms on the real phone? | Final app: **0 checks in 14.2 h**, 0 of 12 must-not-ring acts (earlier 1.88 → 0.37/h); each check is a PIN entry, not an SOS |
| Speed on the phone? | 0.20 s per 3 s window (judge) |
| Model sizes? | Judge 22.6 MB, scream 14.3 MB, motion 12 MB |
| Fusion benefit? | False SOS 1.50 → 0.04 per hour (simulated) |
| Screams? | Judge 0 % → scream check 62 % offline; muffled in a pocket 6 % |
| Tests? | 418, all pass: 222 Python, 99 app, 66 server, 31 motion |
| FRs done? | 38 of 52 implemented (73 %); camera module not built |
| What is not real yet? | Stream numbers are simulated; the real-phone test has one main tester; no real attacks |
