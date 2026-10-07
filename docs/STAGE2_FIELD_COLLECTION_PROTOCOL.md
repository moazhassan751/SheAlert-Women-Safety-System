# SheAlert — Stage 2 Custom Urdu Distress Audio Collection Protocol

**Document Version:** 1.0 (Field Collection & Ethics Protocol)  
**Standard Compliance:** Proposal Version 2.1 (Section 9.1 to 9.3, Section 10.4, FR-4.1, FR-4.2, OB-2, OB-3)  
**Assigned Leads:** Moaz Hassan Khan Manj (Reg. 231168), Hunain Ahmed (Reg. 231156), Mahad Jokhio (Reg. 231242)  
**Supervisors:** Dr. Samana Batool, Dr. Madiha Yousaf, Maryam Aamir Ashraf  

---

## 1. Objectives & Scope

This protocol establishes the standardized procedure for recording authentic Pakistani Urdu female vocal distress and ambient control audio across real-world acoustic settings. The resulting dataset will be ingested by [`stage2_ingest_and_qc.py`](file:///f:/SheAlert-Women-Safety-System/shealert_audio_pipeline/stage2_ingest_and_qc.py) to calibrate the final on-device model (`stage2_final_fp16.tflite`).

### Core Targets:
- **Participant Pool:** 20 to 30 native Urdu-speaking female volunteers (Air University students, faculty, staff).
- **Acoustic Environments:** 6 realistic mobile operating environments in Islamabad.
- **Inter-Annotator Agreement:** Multi-annotator labeling with Cohen's Kappa ($\kappa \ge 0.80$).
- **Technical Standards:** 16,000 Hz, 16-bit PCM Mono, duration $\ge 3.0$ seconds, $\text{SNR} \ge 10.0$ dB.

---

## 2. Participant Recruitment & Ethical Protocol

1. **Informed Consent:** Every volunteer must review and sign the Institutional Review Board (IRB) consent form acknowledging that audio is captured for academic safety research.
2. **Voluntary Participation & Distress Warning:** High-arousal screaming can be physically taxing. Participants are instructed that vocalizations must remain within comfortable physiological limits. Water must be provided.
3. **Anonymization Invariant:** No participant names, phone numbers, or biographical metadata are stored alongside audio files. Each participant is assigned a randomized global identifier (`AU_VOL_01` to `AU_VOL_30`).

---

## 3. Standardized Urdu Utterance Scripts

Each participant completes 3 rounds of recordings across each designated environment:

### Category A: Acute Peril & Distress Vocalizations (Label: `Distress`, 0)
* High-pitch, urgent screams, shrieks, and emergency vocal calls:
  1. **"بچاؤ! بچاؤ!"** (*"Bachao! Bachao!"* — Help! Help!)
  2. **"کوئی ہے؟ مدد کرو!"** (*"Koi hai? Madad karo!"* — Is anyone there? Help me!)
  3. **"چھوڑو مجھے! مت چھونا!"** (*"Choro mujhe! Mat choona!"* — Leave me! Don't touch me!)
  4. **"پولیس کو بلاؤ جلدی!"** (*"Police ko bulao jaldi!"* — Call the police quickly!)
  5. **Non-Verbal Panic:** High-energy distress screams, shrieks, and sudden fear gasps ($0.5\text{s} - 3.0\text{s}$).

### Category B: Aggressive Confrontation & Harassment Dialogue (Label: `Aggression`, 1)
* Raised-voice confrontational resistance and angry deterrence:
  1. **"پیچھے ہٹو! کیا مسئلہ ہے تمہارا؟"** (*"Peechay hato! Kya masla hai tumhara?"* — Step back! What is your problem?)
  2. **"خبردار اگر آگے بڑھے!"** (*"Khabardar agar aagay barhay!"* — Watch out if you take another step!)
  3. **"دفع ہو جاؤ یہاں سے!"** (*"Dafa ho jao yahan se!"* — Get out of here!)

### Category C: Neutral Conversational & Ambient Speech (Label: `Normal`, 2)
* Calm, regular conversational speech acting as negative control:
  1. Normal phone conversations: *"Haan mein raste mein hoon, 10 minute mein pohanch rahi hoon."*
  2. Academic dialogues: *"Class kab shuru ho rahi hai? Assignment submit kar di hai."*
  3. Passive background environment (quiet room, campus ambient sounds, cafeteria chatter).

---

## 4. The 6 Acoustic Recording Environments

Audio must be gathered across 6 distinct mobile settings using standard Android smartphones held at pocket/handbag distance (0.5m to 1.5m):

| Setting ID | Environment Location | Target Acoustic Characteristic | Ambient Noise Level |
|:---:|---|---|:---:|
| **ENV-1** | **Quiet Classroom / Lab** | High direct-to-reverberant ratio, low ambient noise | $< 40$ dB |
| **ENV-2** | **Enclosed Corridor / Stairwell**| Severe acoustic reflections, flutter echo, tiled surfaces | $45 - 55$ dB |
| **ENV-3** | **University Cafeteria** | Competing background multi-talker babble, cutlery noise | $65 - 75$ dB |
| **ENV-4** | **Campus Lawn / Outdoor Garden** | Wind noise, open-field acoustic dispersion | $50 - 60$ dB |
| **ENV-5** | **Moving Vehicle Interior (Car/Bus)**| Low-frequency engine rumble, road tire vibration | $60 - 70$ dB |
| **ENV-6** | **Commercial Market (G-9 Markaz)** | Traffic horns, generator hum, loud urban crowd chatter | $75 - 85$ dB |

---

## 5. Storage Directory Structure & Filename Convention

Recordings must be saved on Android devices directly to SD card / external storage using this standard schema:

```
stage2_raw_audio/
├── volunteer_01/
│   ├── env1_distress_bachao_take1.wav
│   ├── env1_distress_scream_take1.wav
│   ├── env1_aggression_peechay_take1.wav
│   ├── env1_normal_speech_take1.wav
│   ├── env2_distress_bachao_take1.wav
│   └── ...
├── volunteer_02/
└── ...
```

### Automated Ingestion Pipeline Execution:
Once files are transferred from the mobile devices into `audio data set fyp/stage2_raw_audio/`, run the ingestion script:

```bash
python shealert_audio_pipeline/stage2_ingest_and_qc.py \
    --input-dir "audio data set fyp/stage2_raw_audio" \
    --output-manifest "shealert_audio_pipeline/output/stage2_manifest.csv"
```

The script automatically executes:
1. Resampling to 16,000 Hz 16-bit PCM Mono.
2. Duration verification ($\ge 3.0$ seconds).
3. Signal-to-Noise Ratio gate ($\text{SNR} \ge 10.0$ dB).
4. Subsampling to guarantee the $\text{Normal} \le 40.0\%$ balance ceiling.
5. Multi-annotator Cohen's Kappa agreement check ($\kappa \ge 0.80$).

---

## 6. Model Domain Adaptation (Stage 2 Transfer Learning)

After manifest generation, execute domain fine-tuning:

```bash
python shealert_audio_pipeline/train_stage2_urdu.py \
    --manifest "shealert_audio_pipeline/output/stage2_manifest.csv" \
    --epochs 15 \
    --lr 1e-5
```

This applies:
- Section 9.3 audio augmentations: Pitch shift ($\pm 1.5$ semitones), time stretch ($0.9\times - 1.1\times$), and noise injection (SNR 5–15 dB).
- Conservative gradient updates ($lr = 1\times 10^{-5}$) with gradient clipping.
- Automated compilation and export of the final standalone deployment binary:
  `shealert_audio_pipeline/output/models/stage2_final_fp16.tflite`.
