# Public datasets for SheAlert: search results and plan (26–27 Dec 2026)

**Why this file:** On the real phone, SheAlert still rings "Are you safe?" for some loud normal voices (calling a friend's name, a laugh mixed with talk). Screams are caught less well than shouted words. Motion data comes from few volunteers. This file records a deep search, done on 26–27 December 2026, for public data that could help. It covers both **sound** and **motion**, with **Urdu and Pakistan preferred**. It ends with a step-by-step plan.

**How it was searched:** About 30 web searches (dataset pages, papers, Zenodo, Mendeley, Hugging Face, UCI, IEEE DataPort). Sizes and licences are **as reported by those pages**. Only VocalSound was actually downloaded and tested (section 3.3). **Check every licence again on the official page before use.**

---

## 1. Bottom line

1. **No public Urdu distress dataset was found.** Nothing with "Bachao", "Madad karo" or "Choro mujhe" shouted for real exists anywhere. The only Urdu distress corpus the searches returned was **our own** (1,238 clips, 72 speakers).
2. **No public victim-side assault or struggle motion dataset was found.** Published assault, bullying and phone-theft studies collected their own acted data and did not release it (section 4.3).
3. There is **good public data for "normal" sounds and motion**, the things that cause false alarms:
   - Urdu everyday speech: Common Voice, IndicVoices-R, FLEURS
   - loud non-danger voices: FSD50K Shout/Yell, UMED angry
   - laughter: VocalSound, Nonspeech7k
   - South Asian street and household sounds: SAS-KIIT with Azan and rickshaw horn, a Karachi road dataset
   - phone motion in pockets, bags, vehicles and during sleep: ExtraSensory, SHL, MotionSense, Capture-24
4. **Nothing is added to the app before the presentation on 28 Dec.** Retraining needs days of careful testing. These datasets are for the work after the presentation.
5. **Our own recordings are the project's unique contribution.** The plan in section 6 keeps them as the main "danger" examples. Public data is used mainly as "normal" examples and for testing.

---

## 2. What we already have

| Kind | Dataset | Where |
|---|---|---|
| Urdu speech and emotion | UrduSER (3,500 clips, 7 emotions incl. angry and fear), URDU-Dataset (400 talk-show clips, 38 speakers), SEMOUR+, UrduSpeech (US-Std part), RealWorld-Urdu (76 clips, test only) | `audio data set fyp/` |
| Own Urdu recordings | 1,238 clips, 72 speakers, Distress / Aggression / Normal | `audio data set fyp/custom dataset/` (never committed) |
| Other emotion speech | CREMA-D, RAVDESS | `audio data set fyp/` |
| Screams and sounds | AudioSet Screaming subset, ESC-50, UrbanSound8K | `audio data set fyp/` |
| Laughter (new, 26 Dec) | VocalSound: 400 laughs (200 female, 200 male) | `audio data set fyp/VocalSound/laughter/` (never committed) |
| Motion, public | MobiAct (the only public motion set in use; UCI HAR, WISDM and UniMiB are named in the SRS but not used now) | `shealert_motion_pipeline/data/external/mobiact` |
| Motion, own | volunteer recordings (identifying: never shared outside the team, never committed) | motion pipeline |

---

## 3. Sound: what exists

### 3.1 Urdu and Pakistani speech

Useful mainly as **normal speech** (fewer false alarms) and **loud or angry non-danger speech**.

| Dataset | What it is | Size and people | Licence / access | Use for SheAlert |
|---|---|---|---|---|
| **UMED** (Urdu Multimodal Emotion) | Urdu video segments with audio; emotions: happy, sad, **angry**, love, neutral | about 17 h, 8,278 segments (≈13.5 GB, audio archive separate) | CC BY 4.0, Zenodo (v2, 2024); Hugging Face copy | angry and happy Urdu as **loud non-danger** examples; test for false alarms |
| **Mozilla Common Voice Urdu** (v25, Mar 2026) | read Urdu sentences | 294.6 h (79.7 h validated), **501 speakers** | CC0 on the v25 card; the v24 card says do not re-host, so check terms | many normal Urdu voices, many phones and microphones |
| **IndicVoices-R (Urdu part)** | Urdu speech, AI4Bharat | 78.6 h, 30,935 utterances, **460 speakers** | CC BY 4.0 | normal Urdu speech |
| **Kathbath** (Urdu is one of 12 languages) | read speech | 1,684 h over 12 languages (Urdu share not found) | CC0 or CC BY 4.0 (sources differ) | normal Urdu speech |
| **Google FLEURS `ur_pk`** | Urdu (Pakistan) read speech | train/val/test splits | CC BY 4.0 | normal Urdu speech, Pakistani accent |
| **Common Voice Pashto** | Pashto read speech | 147 h, **1,483 speakers** | Common Voice terms | normal speech from Pakistan's second-largest language group |
| **Common Voice "39 Pakistani languages"** project | new community corpus (LREC 2026): daily-life sentences, poetry, folk songs | 39 languages | Common Voice | regional Pakistani voices (normal) |
| **Common Voice Punjabi** | Punjabi read speech | — | CC BY-SA 4.0 (AIKosh listing) | normal speech |
| **RoU-AudioTox** | Roman-Urdu **offensive / abusive** speech, audio + text | — | IEEE DataPort, login | **aggression** examples (abusive, not distress) |

### 3.2 South Asian emotion and distress (nearest to "Bachao")

| Dataset | What it is | Size and people | Licence / access | Use for SheAlert |
|---|---|---|---|---|
| **SUBESCO** (Bangla) | acted emotional speech incl. **fear** and **anger** | 7 h 40 min, 20 actors (**10 female, 10 male**) | CC BY 4.0, Zenodo + Hugging Face | South Asian fear voices; test only, or extra positives with care |
| **IIIT-Delhi IUEC** | **screams and crying** plus sounds of 6 everyday contexts, collected from **mobile phones**, films and the internet | — | project page; access to confirm (request) | closest public match to our phone situation |
| **Indian EmoSpeech Command** | command words spoken with emotion (keyword + fear/anger) | about 8 keywords × 4 emotions | check page | keyword-with-emotion idea; "bachao" may not be included |
| **Hindi keyword dataset** (2026) | Hindi command words | about 40,000 clips | paper | normal Hindi words only |
| Indian distress app ("bachao"/"help" in Hindi, Down to Earth article) | crowdsourced distress commands | — | **not released**: ask the team | would be ideal; request only |

### 3.3 Screams, cries, laughter and other non-speech voice sounds

| Dataset | What it is | Size and people | Licence / access | Use for SheAlert |
|---|---|---|---|---|
| **VocalSound** | laughter, sigh, cough, throat clearing, sneeze, sniff | 21,024 clips, **3,365 people**, about half female; gender, age, country per clip | CC BY-SA 4.0. Original Dropbox link dead; Hugging Face copy `MahiA/VocalSound` | **done 26 Dec:** 0 of 400 laughs rang (section 3.6) |
| **Nonspeech7k** | breath, cough, cry, **laugh**, **scream**, sneeze, yawn | 7,014 clips | CC BY-NC-SA 4.0 | screams as extra positives; laugh and cough as negatives |
| **ASVP-ESD** | emotional sounds from films, TV and YouTube | 7,812 files; **fear/scream/panic 799**, **pain/groan 706** | Zenodo / Hugging Face; check licence | real panic screams for scream recall |
| **VIVAE** | non-speech fear, pain, anger, pleasure etc. at 4 intensities | 1,085 clips, **11 female speakers** | CC BY-NC-SA 4.0, access on request | **female** screams at different strengths |
| **MIVIA Audio Events** | screams, glass breaking, gunshots mixed into background at 5–30 dB SNR (extended set: 0 and −5 dB) | 6,000 events (4,200 train, 1,800 test); extended 8,000 per class | official MIVIA page (check registration); Hugging Face copy is gated | screams in noise; tests noise robustness |
| **FSD50K** | 51,197 clips, 200 sound classes incl. **Shout, Yell, Screaming, Laughter, Children shouting** | — | CC BY overall; licence per clip (some non-commercial) | loud non-danger voices: **our name-calling problem** |
| AudioSet (YouTube) | classes Shout, Yell, Children shouting (673 videos), Screaming, Laughter, Crying | — | YouTube links | we already use Screaming; Shout/Yell/Laughter could be added |

### 3.4 Everyday sounds in Pakistan and South Asia (false-alarm tests)

| Dataset | What it is | Licence / access | Use for SheAlert |
|---|---|---|---|
| **SAS-KIIT** (2026) | South Asian soundscapes (India, Bangladesh, Nepal, Bhutan, Afghanistan); **rickshaw horn** is a class and **Azan** appears in the class list (confirm); 4 s segments, 450 per class (sources give 10 and 21 classes) | paper CC BY 4.0; data access to check | does Azan or a rickshaw horn ring the alarm? |
| **Karachi emergency-siren dataset** (Scientific Data 2022) | road audio recorded **in Pakistan**: sirens vs traffic without sirens | open (Scientific Data) | Pakistani street noise as negatives |
| **Vaani Noise Event Dataset** (IISc/ARTPARK) | speech recorded on **ordinary phones** in kitchens, streets and farms, with noise labels (horn, dog bark, …) | gated (share contact info) | phone-microphone household noise |
| **Multi-label Indian urban audio** (Mendeley, IISER Bhopal 2023) | Indian street audio: vehicle, bicycle bell, human, bird, … | check licence | street negatives |
| **The Sounds of Home** | residential audio, speech removed | Zenodo | household negatives |
| **MUSAN** | 109 h of music, speech and noise | CC BY 4.0 (per-file licences) | TV, music and background talk as negatives |
| Azan recordings (e.g. assabile.com, 259 MP3s) | not a research dataset | licence unclear | only for an informal test |

### 3.5 Violence and women's fear (other set-ups)

| Dataset | What it is | Licence / access | Use for SheAlert |
|---|---|---|---|
| **XD-Violence** | 4,754 videos **with audio**, 217 h: abuse, fighting, riot, shooting, car accident, explosion + normal | download from authors; no clear data licence (films/YouTube) | test only: does fight audio ring the alarm? |
| **WEMAC** (UC3M4Safety, Spain) | **100 women**, fear for gender-based-violence detection: speech features + pulse, skin conductance, skin temperature | free after signing a EULA by email | women's fear in speech (Spanish; no phone motion) |

### 3.6 Already measured: laughter (26 Dec 2026)

Script `shealert_audio_pipeline/analysis/laughter_check.py`, results in `shealert_audio_pipeline/output/laughter_check/`.

| Laughs (never in training) | Clips | Rang with the final app | Typical score |
|---|---|---|---|
| ESC-50 laughing | 40 | 0 | 0.29 |
| VocalSound, female | 200 | 0 | 0.25 |
| VocalSound, male | 200 | 0 | 0.25 |

Clean recordings were fed straight into the model, not through a phone microphone. One phone alarm on 26 Dec came from a laugh mixed with talk close to the phone, so real phone audio can score higher.

---

## 4. Motion: what exists

Our model expects phone motion at 50 Hz. Other rates must be resampled. For example, ExtraSensory records at 40 Hz.

### 4.1 Everyday life: pocket, bag, vehicles, sleep (false-alarm tests)

| Dataset | What it is | Size and people | Licence / access | Use for SheAlert |
|---|---|---|---|---|
| **ExtraSensory** | **real everyday life** ("in the wild"); labels incl. **phone in pocket / in hand / in bag / on table**, sleeping, lying down | 60 users, 300k+ minutes; phone accelerometer 40 Hz, 20 s per minute; **also audio MFCCs from the same minutes** | free (check terms on the site) | false alarms per hour in daily life and at night; **sound + motion from the same minutes** (panel point 3) |
| **SHL** (Sussex-Huawei) | phones at **hips, bag, torso, hand**; walk, run, bike, **car, bus, train**, subway, still | 3 people, 750 h labelled (≈2,800 h raw); preview set on IEEE DataPort | check shl-dataset.org | vehicle and bag motion: rickshaw/bus-like bumps |
| **Capture-24** | free-living wrist accelerometer, about 24 h each, labels from cameras and **sleep diaries** | 151 people, 2,500+ h labelled | CC BY 4.0 (article; check data terms) | sleep and daily life (wrist, not phone: test only) |
| **RealWorld HAR** (Mannheim) | phone at 7 body spots incl. **thigh (pocket)**, chest, upper arm, waist; stairs, jumping, running, … | 15 people, ≈3.5 GB | CC BY 4.0 (per a dataset list; confirm) | stairs and jumping with the phone in a pocket |
| **MotionSense** | iPhone 6s in the **front trouser pocket**, 50 Hz; stairs up/down, walking, jogging, sitting, standing | 24 people, men and women (gender per person) | GitHub; check LICENSE | pocket motion at our sampling rate |
| **KU-HAR** (Bangladesh) | 18 activities, phone at the **waist** | **90 South Asian** people (75 male, 15 female), 18–34 years | Mendeley; check licence | closest public South Asian motion data |
| **UniMiB SHAR** | daily activities + falls, phone in trouser pocket | 30 people, 11,771 samples | free | normal motion and falls |
| Placement study (510 traces) | phone in hand, trouser pocket, shirt pocket, **handbag** | — | paper | evidence that handbag placement matters |

### 4.2 Falls

| Dataset | What it is | Licence / access | Use for SheAlert |
|---|---|---|---|
| **UMAFall** | falls + daily activities; **smartphone in the right trouser pocket** + sensors on ankle, waist, wrist, chest | figshare (DOI 10.6084/m9.figshare.4214283) | fall class; pocket phone |
| MobiAct (have) | falls + daily activities, phone in front trouser pocket, 57 people | have | already used |
| SisFall, UP-Fall | falls and daily activities (waist device / lab multimodal) | public | more falls (not phone) |
| **FARSEEING** | **real-world** falls (300+ events in the repository) | about 20 events **on request** | honest test on real falls |

### 4.3 Aggression, struggle and phone snatching: closest analogues (none public for our case)

| Study | What they recorded | Released? | Use for SheAlert |
|---|---|---|---|
| School bullying, Ye et al. 2014 + Oulu 2020 | actors wearing accelerometers act out **beat, push, push-down** vs daily activities | not confirmed: **ask the authors** | closest to **victim-side struggle** |
| Bullying with smartphones (Univ. of Bari, Electronics 2023) | smartphone sensors, daily actions + questionnaire app | not confirmed: ask | smartphone-based |
| Phone theft (UC Berkeley 2018) | Nexus 5X accelerometer; **acted snatching from the hand**, pickpocketing | not confirmed: ask | **phone snatching**, a real Pakistani street risk |
| ADHD aggression (2023) | waist accelerometer on children; aggression found from fast acceleration | not confirmed | attacker side only |
| **Vicon Physical Action** (UCI) | motion capture of 10 normal + 10 **aggressive** actions (punching, pushing, slapping, kicking, pulling) on a bag | **public** (UCI) | attacker's limbs, not the victim's phone: limited use |
| Boxing IMU sets (IIT Madras 2025, IM-AccGyro) | wrist IMUs during punches / boxing | public (Zenodo, UCI) | attacker side; limited use |

---

## 5. Gaps that no public data fills (our own data must cover these)

1. **Urdu distress words shouted on real phones:** "Bachao", "Madad karo", "Choro mujhe", by many women and men.
2. **Pakistani women's screams** recorded on phones (VIVAE is the only all-female scream set found; it is studio-recorded and not Pakistani).
3. **Loud normal Urdu life:** calling names across a room, family laughter, TV dramas with shouting, street vendors, Azan.
4. **Victim-side struggle and snatching** with the phone in a **kameez pocket, handbag or hand**.
5. **Real everyday hours from many phones**, to measure false alarms per hour honestly. Our app already keeps a score diary for this.

---

## 6. Plan

Each step has a clear test, and nothing is decided on fold 0 of `dataset_splits.csv`, which stays frozen.

### Step 0: before the presentation (27–28 Dec)
- **No retraining, no app change.**
- One presentation slide:
  - "No public Urdu distress or assault-motion dataset exists, so we built our own."
  - "440 laughs from public data: none set off the alarm."
  - "Next: add public 'normal' data to cut false alarms."

### Step 1: measure first, no training (week 1 after the presentation)
Run public "normal" data through the **app's own models**, the same way `laughter_check.py` does, to find what rings:
- **Sound:**
  - Common Voice Urdu (random speakers)
  - UMED angry and happy
  - FSD50K Shout/Yell/Laughter
  - SAS-KIIT Azan and rickshaw horn
  - the Karachi road dataset
  - MUSAN music and speech
  - XD-Violence (test only)
- **Motion:** ExtraSensory (pocket, bag, sleeping), SHL (bag, bus, car), MotionSense and RealWorld HAR (stairs, jogging), run through `motion_rf_v2` → false alarms per hour by situation.
- **Result:** a table of "what rings and how often" in a new `docs/` note. Only the sounds and motions that ring become training material in step 2.

### Step 2: retrain with "hard normal" examples (weeks 2–3)
- Add only what rang in step 1 as **normal** examples. Speakers and subjects must not appear in both training and test.
- Optional: screams from Nonspeech7k, ASVP-ESD and VIVAE as **extra** distress examples. Use them only if they improve recall on **our own** validation recordings. Foreign acted screams are not real Urdu distress (project rule: Stage 2 is for consented Pakistani/Urdu data).
- **Decision rule, written before the run:**
  - keep the new model only if, on validation folds 1–4, it catches at least as many of our own Distress clips at the same or lower false-alarm rate, **and**
  - replaying the phone diaries gives fewer checks per hour.
- Then test once on the frozen test fold and re-check on a real phone.

### Step 3: ask for data that is not public (start in week 1, answers take time)
Short polite emails, using a university email and the supervisor's name:
- IIIT-Delhi (IUEC phone screams and cries)
- UC3M4Safety (WEMAC EULA)
- Ye et al. / Univ. of Oulu (bullying push and beat)
- Univ. of Bari (smartphone bullying)
- UC Berkeley (phone-theft accelerometer)
- FARSEEING (real falls)
- the Indian "bachao" app team

### Step 4: own data (the most valuable step)
- **Sound:**
  - more volunteers, **at least half women**, on **their own phones**, held in the hand, in a pocket and in a bag
  - the 3 alarm phrases + screams (danger)
  - loud name-calling, laughter, normal chat and family TV (normal)
- **Motion:**
  - acted struggle and **snatching** with the phone in a **kameez pocket, handbag and hand** (safe, padded, supervised)
  - everyday hours from 5+ phones with the score diary on
- Follow `RECORDING_PROTOCOL.md`: written consent, initials only, raw data never shared outside the team, never committed.

---

## 7. Rules when using public data

1. **Licences:**
   - NC (non-commercial) is fine for the FYP and research, but not for a commercial release.
   - SA (share-alike) means derived data must keep the same licence.
   - Always cite the dataset paper.
   - Do not re-host data whose terms forbid it (Common Voice v24 card).
2. **Never commit audio or raw motion data.** Commit only scripts, settings and result tables, and say how to re-download.
3. **Fold 0 of `dataset_splits.csv` stays frozen.** Tune only on validation folds.
4. **Speaker and subject separation:** nobody in both training and test.
5. **Label mapping written down:** e.g. UMED "angry" → Aggression/normal, never Distress; laughter → Normal.
6. **Resampling:**
   - sound: 16 kHz mono
   - motion: 50 Hz (ExtraSensory is 40 Hz)
   - write down the phone position of every motion set
7. **Honest claims:** public-data results are "offline, clean recordings" until tested through a phone microphone.

---

## 8. Short answers for the panel

- **"Did you look for public data?"** Yes, about 30 searches. Public Urdu distress audio and public assault-motion data do not exist. That is why we recorded our own: 1,238 Urdu clips from 72 speakers, plus volunteer motion data.
- **"Why does loud calling ring?"** The sound model judges how a voice sounds, not the words. Loud non-danger Urdu speech is missing from training. Public sets like Common Voice Urdu, UMED and FSD50K Shout/Yell fill exactly that gap, and adding them is our next step.
- **"Does laughter set it off?"** We tested 440 laughs from public data (200 female, 200 male, 40 others): none rang.

---

## Sources

**Urdu and Pakistani speech**
- [UMED corpus (Zenodo v2)](https://zenodo.org/records/13988610) · [UMED v1](https://zenodo.org/records/13923117) · [UMEDNet paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12192677/) · [UMED on Hugging Face](https://huggingface.co/datasets/Maisum-Abbas-123/UMED-Urdu-Multimodal-Emotion-Dataset)
- [Common Voice Urdu 25.0](https://prod.datacollective.mozillafoundation.org/datasets/cmn2h58bw01mwmm07t3ypteqz) · [Common Voice Urdu 24.0](https://datacollective.mozillafoundation.org/datasets/cmj8u3pz600t9nxxbz9l2ck2n)
- [IndicVoices-R](https://ai4bharat.iitm.ac.in/indicvoices_r) · [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) · [IndicVoices paper](https://arxiv.org/html/2403.01926v1) · [FLEURS card](https://huggingface.co/datasets/google/fleurs/blob/main/README.md?code=true)
- [Pakistani languages Common Voice (LREC 2026)](https://aclanthology.org/2026.lrec-1.265/) · [Pashto Common Voice](https://arxiv.org/pdf/2603.27021) · [Pashto release analysis](https://arxiv.org/html/2602.14062v1) · [Punjabi speech datasets](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10749247/) · [Common Voice Punjabi (AIKosh)](https://aikosh.indiaai.gov.in/home/datasets/details/punjabi_asr_benchmark_dataset_common_voice_punjabi.html)
- [RoU-AudioTox](https://ieee-dataport.org/documents/rou-audiotox-roman-urdu-audio-text-dataset-offensive-speech-detection-and-transcription)
- [UrduSER (Mendeley)](https://data.mendeley.com/datasets/jcpfjnk5c2/3) · [UrduSER paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12151234/) · [URDU dataset (DagsHub)](https://dagshub.com/kingabzpro/URDU-Dataset) · [URDU dataset (Kaggle)](https://www.kaggle.com/datasets/kingabzpro/urdu-emotion-dataset) · [Urdu emotion corpus (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9138108/) · [UrduSpeech paper](https://arxiv.org/pdf/2605.17846) · [UrduSpeech (Hugging Face)](https://huggingface.co/datasets/ASLP-lab/UrduSpeech)

**South Asian emotion and distress**
- [SUBESCO paper](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8087046/) · [SUBESCO (Zenodo)](https://zenodo.org/records/4526477) · [SUBESCO (Hugging Face)](https://huggingface.co/datasets/sustcsenlp/bn_emotion_speech_corpus)
- [IIIT-Delhi distress detection / IUEC](https://www.iiitd.edu.in/~anils/taslp/taslp_distress_detection.html) · [Smartphone Audio Based Distress Detection](https://arxiv.org/pdf/2608.04176)
- [Indian EmoSpeech Command](https://arxiv.org/html/1910.13801v1) · [Hindi keyword spotting](https://arxiv.org/pdf/2605.02928) · [IndicSUPERB](https://github.com/AI4Bharat/IndicSUPERB) · [Distress-speech SOS app (Down to Earth)](https://www.downtoearth.org.in/science-technology/an-app-that-can-detect-distress-speech-and-trigger-sos-67354)

**Screams, laughter and non-speech sounds**
- [VocalSound GitHub](https://github.com/yuangongnd/vocalsound) · [VocalSound (MIT)](https://sls.csail.mit.edu/downloads/vocalsound) · [VocalSound paper](https://arxiv.org/abs/2205.03433v2) · [VocalSound copy used (Hugging Face)](https://huggingface.co/datasets/MahiA/VocalSound)
- [Nonspeech7k](https://doi.org/10.1049/sil2.12233) · [ASVP-ESD (Zenodo)](https://zenodo.org/records/4782712) · [ASVP-ESD (Hugging Face)](https://huggingface.co/datasets/EdwardLin2023/ASVP_ESD) · [Non-speech emotion paper (VIVAE details)](https://arxiv.org/pdf/2305.00725) · [SER datasets list](https://superkogito.github.io/SER-datasets/)
- [MIVIA Audio Events](https://mivia.unisa.it/datasets/audio-analysis/mivia-audio-events/) · [COPE paper (extended MIVIA)](https://arxiv.org/pdf/1901.06904)
- [FSD50K paper](https://arxiv.org/abs/2010.00475) · [FSD50K (Zenodo)](https://zenodo.org/records/4060432) · [FSD50K licence](https://huggingface.co/datasets/Fhrozen/FSD50k/blob/main/LICENSE-DATASET.md) · [AudioSet Shout](https://research.google.com/audioset/dataset/shout.html) · [AudioSet Children shouting](https://research.google.com/audioset/dataset/children_shouting.html)

**Everyday South Asian sounds**
- [SAS-KIIT](https://arxiv.org/html/2603.08154) · [Karachi siren dataset (Scientific Data)](https://link.springer.com/10.1038/s41597-022-01727-2) · [Vaani Noise Event Dataset](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-Noise-Event-Dataset) · [Vaani paper](https://arxiv.org/pdf/2609.02474) · [Indian urban audio (Mendeley)](https://data.mendeley.com/datasets/4553jk9dvz/1) · [Sounds of Home](https://arxiv.org/pdf/2409.11262) · [MUSAN (OpenSLR)](https://openslr.org/17) · [AClassiHonk](https://arxiv.org/pdf/2401.00154)

**Violence and women's fear**
- [XD-Violence](https://roc-ng.github.io/XD-Violence) · [XD-Violence paper](https://arxiv.org/abs/2007.04687v2) · [WEMAC paper](https://arxiv.org/pdf/2203.00456) · [WEMAC (Scientific Data)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11525988) · [UC3M datasets](https://www.uc3m.es/instituto-estudios-genero/DATASETS)

**Motion**
- [ExtraSensory](http://extrasensory.ucsd.edu/) · [ExtraSensory paper](https://arxiv.org/pdf/1609.06354) · [ExtraSensory (DCASE list)](https://dcase-repo.github.io/dcase_datalist/datasets/scenes/extrasensory.html)
- [SHL dataset](https://www.sussex.ac.uk/strc/research/wearable/locomotion-transportation) · [SHL (IEEE DataPort)](https://ieee-dataport.org/node/1073)
- [Capture-24](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11484779/) · [Capture-24 data (Oxford)](https://ora.ox.ac.uk/objects/uuid:99d7c092-d865-4a19-b096-cc16440cd001)
- [RealWorld HAR](https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld) · [MotionSense](https://www.GitHub.com/mmalekzadeh/motion-sense) · [KU-HAR](https://data.mendeley.com/datasets/45f952y38r) · [UniMiB SHAR](https://doi.org/10.3390/APP7101101) · [MobiAct paper](https://www.scitepress.org/papers/2016/57924/57924.pdf) · [Placement study (handbag)](https://www.researchgate.net/publication/261056239_Activity_recognition_using_smartphone_sensors)
- [UMAFall](https://pmc.ncbi.nlm.nih.gov/articles/PMC5539544) · [SisFall](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5298771/) · [Smartphone fall feature paper (FARSEEING)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12568134/)
- [Bullying detection, Ye et al. 2014](https://onlinelibrary.wiley.com/doi/10.1155/2014/740358) · [School violence, single MEMS sensor (Oulu)](https://oulurepo.oulu.fi/bitstream/handle/10024/26672/nbnfi-fe2020042922928.pdf?sequence=1&isAllowed=y) · [Bullying with smartphone sensors (Bari)](https://mdpi.com/2079-9292/12/2/261) · [ADHD aggression](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10221870/)
- [Phone theft detection (Berkeley)](https://jasonxyliu.github.io/paper/phone-theft_iciss18.pdf) · [Vicon Physical Action (UCI)](https://archive.ics.uci.edu/dataset/214/vicon+physical+action+data+set) · [IM-AccGyro (UCI)](https://archive.ics.uci.edu/dataset/578/intelligent+media+accelerometer+and+gyroscope+im+accgyro+dat)
- [SOS assault detection paper](https://link.springer.com/article/10.1007/s12083-016-0428-5) · [Interpersonal violence alert system](https://www.researchgate.net/publication/369749030_A_Context-Aware_Human_Distress_Alert_System_for_Safety_from_Interpersonal_Violence_Using_Smartphone_Sensors)
