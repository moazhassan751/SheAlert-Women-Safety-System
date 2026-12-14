# SheAlert 60% Demonstrable Implementation Plan

**Plan date:** 2026-11-23
**Presentation date:** 2026-12-14
**Available period:** 21 days

This document defines a realistic, demonstrable 60% implementation target for the
14 December presentation. It is not a claim that the full SheAlert system is
60% complete. It defines which modules will be integrated and visible in the
presentation, while incomplete modules remain explicitly labelled.

## Status update (2026-12-14)

Done since this plan was written (details: `CHANGELOG.md`, `docs/FUSION_AND_PHONE_RESULTS.md`):
- **Android app** `shealert_android/` (native Kotlin, not Flutter): audio judge + motion forest on the phone,
  tiered fusion, PIN countdown, SOS by SMS with a map link, contacts, safe zones (geofence UI), statistics.
  Tested on an emulator only.
- **Continuous false-alarm streams and temporal smoothing**: experiment 5 on simulated streams.
- **Fusion comparison** audio vs motion vs fused: simulated pairing, not synchronised real data.

Still open: real-phone latency and battery, real SMS delivery test, Firebase/backend, camera, representative
female motion data, synchronised real fusion data. Section 7's "do not say" list still applies.

## 1. Presentation goal

By 14 December, demonstrate:

- Public-corpus and custom audio are inventoried and separated.
- The current ridge/TFLite audio model is runnable.
- 3-second 16 kHz audio inference works.
- Tier 1 and Tier 2 early-exit logic works on real and synthetic clips.
- A simple mobile or desktop demo shows threat probabilities.
- A staged PIN cancellation window works.
- An SOS payload and SMS text can be generated.
- Public motion data can demonstrate subject-disjoint training and a motion
  model.
- New motion recordings are preserved with participant and recording metadata.
- A mock synchronized fusion screen can compare audio-only, motion-only and
  combined scores, but it must not claim real fusion improvement.
- 82 automated project tests pass.

Do not claim in the presentation:

- Real mobile battery measurement
- Real Android CPU/RAM/latency measurement
- Real synchronized multimodal performance
- Real Firebase/SMS delivery
- Representative motion performance
- Authentic distress recognition for custom Urdu phrases
- Female/overall population generalization

## 2. What already exists

### Implemented and verified

- Public-dataset manifest and corrected split
- Exact-content duplicate and speaker/group leakage audits
- UrduSpeech ambiguous-label quarantine
- Frozen YAMNet plus mean/max 2048-dimensional embeddings
- Verified ridge decision head
- FP16 ridge TFLite
- FP32 ridge TFLite
- Ridge/FP16 real-audio class agreement
- Nested 3-way train/validation/test protocol
- Temperature scaling and matched-FAR scripts
- Spectral noise reduction
- WebRTC Tier 1 VAD
- Tier 2 RMS/pitch/ZCR filter
- Python cascade engine
- Kotlin cascade, fusion, confirmation and payload handover classes
- Ridge Keras/TFLite export
- Unit and integration-style Python tests

Measured evidence:

- Ridge macro-F1: 73.2984%
- Ridge weighted-F1: 73.3619%
- Ridge accuracy: 73.5529%
- Distress F1: 66.3629%
- Distress recall at 5% Normal FAR: 42.87%
- Distress ROC-AUC: 0.8356 +/- 0.0121
- FP16 model size: 6.178 MB
- Host mean latency: 13.73 ms
- Host measurements are not Android measurements
- 82 project tests pass

### Implemented but not device-verified

- Raw-waveform TFLite wrappers
- 3-second window preprocessing
- Keras/TFLite parity for the ridge candidate
- Cascade early exit
- Context-adaptive fusion code
- Two-stage PIN countdown
- SOS JSON and SMS payload formatting

### Not currently implemented or verified

- Flutter application
- Android foreground service
- Background microphone collection
- Motion LSTM/TFLite trained by the team
- Camera/MobileNet integration
- Real synchronized audio/motion fusion
- Firebase or live SMS delivery
- FastAPI backend
- Geofencing application
- Physical Android benchmarks
- Continuous false alarms per monitoring hour
- Authentic assault-specific Urdu phrases

## 3. 60% scope definition

The following weighted target is a presentation readiness target, not an academic
grade or a safety certification.

| Work area | Weight | 14 December acceptance |
|---|---:|---|
| Data integrity and corrected protocols | 15% | Manifests, labels, split audit and reproducible commands work |
| Audio model and TFLite | 20% | Ridge model loads and infers real public clips |
| Cascade | 10% | Tier 1/Tier 2/Tier 3 demo and rejection table work |
| Motion public/public recording data | 10% | Public motion CV plus collected recordings inventory |
| Mobile/desktop prototype | 15% | At least one runnable demo with audio and controls |
| PIN and alert payload | 10% | Countdown, wrong/correct PIN and payload generation work |
| Fusion/demo | 5% | Mock/rule-based synchronized demonstration only |
| Benchmarking | 5% | One phone or repeated host benchmark, clearly labelled |
| Tests and presentation evidence | 10% | 82 tests plus demo scripts and screenshots |

If the team completes the first 75% of these work items, the result will
comfortably demonstrate a 60% implementation level. The motion model is not
required to be perfect, but its data, training and subject-disjoint evaluation
must be honest.

## 4. Recording plan for the remaining 21 days

### 4.1 Female and male original audio recordings

Continue collection of public-safety Urdu recordings already in progress.

Immediate goals:

- Complete the existing female recording set.
- Add male recordings in 4 to 5 more focused collection sessions.
- Use anonymous subject IDs.
- Record Distress, Normal and, if ethical and controlled, Aggression separately.
- Target at least 3 seconds per clean clip.
- Record 16 kHz mono PCM where possible.
- Record in at least one quiet room and one ordinary ambient environment.
- Save participant consent separately and never use personal identities in the
  training manifest.
- Do not silently infer labels from folder names or filenames.

Any recording counts collected must be reported exactly. Do not add assumed or
planned counts to a final result table.

Assault-specific phrases remain outside public Stage 1. If authentic recordings
contain prohibited or stressful phrases, collect only with consent and preserve
privacy.

### 4.2 Motion data

The repository already references a six-male volunteer feasibility plan. Improve
quality before increasing quantity:

- Use one consistent phone placement and sample rate.
- Verify 50 Hz where the phone supports it.
- Record 2-second windows with 50% overlap.
- Produce a subject-level metadata file.
- Use public motion data for the initial public-motion model.
- Add your own male/female motion recordings only after QC and consent.
- Use subject-disjoint cross-validation.
- Do not claim representative performance from six male volunteers.

If female recruitment remains difficult:

- Mark female coverage as limited or unavailable.
- Keep collected male data.
- Add public female-representative motion datasets only if available and licensed.
- Do not invent a female participant count.

## 5. 21-day work schedule

### 23-26 November: freeze scope and data

- Freeze the exact demo modules.
- Inventory female and male recordings.
- Generate a clean custom-audio manifest.
- Add source, subject, label, duration and consent metadata.
- Run manifest existence/readability checks.
- Separate public training data from custom recordings.
- Update the SRS/SDS implementation-status tables.

Acceptance:

- One manifest
- No ambiguous custom audio labels
- Public/custom separation documented
- One canonical model report

### 27-30 November: custom audio QC and first retraining attempt

- Standardize collected audio to 16 kHz mono.
- Apply explicit label review.
- Run quality gates for duration, clipping and SNR.
- Add only verified custom clips to a separate Stage 2 experiment folder.
- Keep custom data out of public validation/test.
- Do not touch Stage 2 without authentic data.

Acceptance:

- Recorded counts are exact
- Rejected clips are logged
- No custom clip enters public test/OOD
- The public ridge model remains the baseline

### 1-3 December: motion baseline

- Integrate public motion datasets already available or install/download only
  after licence and source verification.
- Prepare 2-second/50%-overlap subject-disjoint splits.
- Train a simple subject-disjoint public motion baseline.
- Save confusion matrix and per-class metrics.
- Add collected volunteer recordings as a separate, clearly labelled pilot set.

Acceptance:

- Public motion baseline
- Pilot motion data inventory
- No subject overlap
- No claim that pilot data is representative

### 4-6 December: runnable prototype

Create one of the following:

- A lightweight Android Studio prototype using the Kotlin handover, or
- A Python desktop/audio demonstration connected to the existing TFLite and
  cascade code.

The Android version is preferable for the panel, but one complete runnable
demo is enough if Android setup is not ready.

Required demo controls:

- Load audio sample
- Display Tier 1/Tier 2 stage
- Display Distress/Aggression/Normal probabilities
- Run mock motion score
- Show fused threat score
- Start 10-second Stage 1 PIN countdown
- Advance to Stage 2
- Generate SOS payload text

Acceptance:

- One demonstrable end-to-end synthetic/real public test
- No hidden crash
- No Firebase requirement for the demo

### 7-8 December: cascade and matched-FAR evidence

- Expand representative cascade table to include source and SNR.
- Add 1%, 5%, 10% and 20% Normal FAR operating points.
- Record false positives and false negatives.
- Build a two-minute demo with normal, noise and distress clips.
- Test 2-of-3 and 3-of-3 cascade variants.

Acceptance:

- Stage rejection table
- Matched-FAR table
- Per-class confusion matrix

### 9-10 December: calibration and temporal smoothing

- Use validation-only temperature fitting.
- Test k-of-n smoothing on held-out clip sequences.
- Record one event-level demonstration.
- Do not present false alarms/hour until a continuous stream exists.

Acceptance:

- Validation threshold is traceable
- Test threshold is fixed
- k/n chosen before final test presentation

### 11 December: benchmark

Run a benchmark if an Android device is available:

- One low-end or mid-range phone
- 50 TFLite inference runs
- Cold/warm timing
- Mean, median and p95
- CPU/RAM if available
- Battery percentage after a fixed one-hour run

If no phone is available:

- State that only laptop host CPU data exists
- Do not put Android latency or battery figures on the presentation slide

### 12 December: integration freeze

- Freeze models and demo clips.
- Create SHA-256 checks for key checkpoints and TFLite files.
- Export exact commands.
- Copy demo artifacts to one folder.
- Re-run 82 tests.
- Rehearse backend-offline and error fallback cases.

### 13 December: presentation rehearsal

- Test on the same machine/device used in the demonstration.
- Prepare one fallback slide and one offline demo.
- Prepare one archived failed-fine-tuning slide.
- Prepare one 5-minute scientific explanation.

### 14 December: final presentation

Presentation order:

1. Problem and scope
2. Dataset and leakage correction
3. Public ridge audio result
4. Fine-tuning failure and why it was rejected
5. Cascade funnel
6. Collected motion data and limitation
7. Public motion baseline
8. Mock or synchronized fusion status
9. PIN/SOS demo
10. Honest limitations and next 60/100% implementation

## 6. 60% module checklist

### Strongly achievable

- [ ] Current model canonical documentation
- [ ] 82 tests passing
- [ ] Public audio experiment
- [ ] Ridge FP16 model
- [ ] Real-audio parity
- [ ] Cascade demo
- [ ] Dataset/quarantine audit
- [ ] Matched-FAR table
- [ ] PIN countdown demo
- [ ] SOS payload generation
- [ ] Public motion baseline
- [ ] Collected motion metadata

### Possible with focused work

- [x] Android Studio audio prototype (full app, emulator-tested, 2026-12-14)
- [x] Continuous false-alarm stream (simulated)
- [x] Temporal smoothing (3-window, experiment 5)
- [x] Geofence UI (safe zones in the app)
- [ ] Keras/TFLite parity page
- [ ] Camera fail-safe mock

### Honest non-goals for 14 December

- [ ] Representative female motion data
- [ ] Real synchronized multimodal fusion improvement
- [ ] Firebase delivery
- [ ] SMS fallback delivery
- [ ] FastAPI production backend
- [ ] Flutter production app
- [ ] Low-end/mid-range Android battery benchmark
- [ ] Assault-specific Urdu custom model

## 7. What not to say in the presentation

Do not say:

- "The system is complete."
- "Fusion improves performance."
- "Battery is optimized" unless measured.
- "The motion model supports real assaults."
- "The Urdu model understands bachao/madad karo/choro mujhe."
- "A 60% implementation means safety certification."
- "82 tests prove the complete mobile app works."
- "The public OOD result proves distress detection."

Use instead:

- "The component-level model and pipeline are demonstrable."
- "Real-world integration is still under validation."
- "The data is partial and the limitations are documented."
- "Fusion is compared in a future controlled ablation."
- "False alarms/hour are not claimed until continuous streams are available."

## 8. Reviewer-comment response summary

For the revision form:

1. Audio: corrected and partially improved; fine-tuning failure investigated.
2. Motion: existing collection is acknowledged; representative expansion remains.
3. Fusion: code exists but synchronized real-world improvement is not measured.
4. Cascade: representative rejection funnel exists; full funnel remains.
5. Threshold/leakage: nested 3-way validation protocol and audits are implemented.
6. Phone benchmark: the Android app is built and emulator-tested; no real-phone benchmark yet.
7. Multiple datasets: mappings and per-class metrics exist; false alarms/hour missing.

## 9. Evidence-quality controls

Before 14 December, every presentation claim must pass these controls:

1. **Measured or not measured**
   - Every numerical claim has a source artifact.
   - Every missing result is written as `NOT MEASURED`.
   - No historical or simulated metric is presented as current.

2. **Dataset denominator**
   - Every percentage names the clip or subject denominator.
   - Public, custom, CV, OOD and synthetic populations remain separate.
   - No custom Urdu clip is silently moved into public training/test data.

3. **Split integrity**
   - Speaker/group overlap is checked.
   - Exact and near-duplicate leakage is documented.
   - Thresholds and hyperparameters come from train/validation only.
   - Test labels are never used for model or threshold selection.

4. **Model status**
   - Ridge is labelled as the latest validated candidate.
   - Fine-tuning is labelled failed/rejected unless a complete corrected rerun proves otherwise.
   - Stage 2 remains dry-run/synthetic until authentic recordings exist.

5. **Presentation hardware**
   - The demo is rehearsed on the exact machine or phone used at presentation.
   - A recorded offline fallback exists.
   - One failure in backend/network/Firebase is not presented as a model failure.

6. **Mobile claims**
   - Host latency is labelled laptop CPU latency.
   - Android latency is absent until measured on a device.
   - Battery percentage/hour is absent until measured.
   - Model size is based on the exact TFLite artifact shown.

7. **Motion claims**
   - Collected motion subjects and public datasets are named separately.
   - Female coverage is reported exactly; it is not inferred or invented.
   - Subject-disjoint CV is required before reporting final motion metrics.

8. **Fusion claims**
   - No fusion improvement claim is allowed without synchronized real-world events.
   - Audio-only, motion-only and multimodal comparisons require the same test set.
   - A mock/fallback fusion demo is labelled a demonstration, not a validation result.

9. **Camera claims**
   - No person-detection claim is made without a running camera model.
   - If camera is absent, it is documented as fail-safe optional work.

10. **Revision form**
    - Complete, partial, not started and other fields are used consistently.
    - Every partial item has the exact remaining work.
    - Every unmeasured item is marked not measured rather than completed.

## 10. Mandatory final 60% verification

Before 14 December, run and record:

```powershell
python -m pytest -q shealert_audio_pipeline/tests
python shealert_audio_pipeline/audit_dataset_integrity.py --probe-all-audio
python shealert_audio_pipeline/audit_label_assignments.py
python shealert_audio_pipeline/export_verified_ridge_head.py
python shealert_audio_pipeline/evaluate_ridge_operating_points.py
python shealert_audio_pipeline/analysis/verify_verified_ridge_parity.py
```

The presentation packet should include:

- 82-test pass result
- Dataset integrity audit JSON
- Label assignment audit JSON/CSV
- Ridge 3-seed metrics
- Matched-FAR table
- 100-real-clip TFLite parity
- Cascade representative funnel
- Model and TFLite SHA-256 hashes
- Exact motion recording counts
- Exact custom female/male audio counts
- One runnable demo script or APK
- One screenshots/video evidence file
- One offline fallback procedure

## 11. Final 60% readiness statement

The project can present a 60% implementation status if the audio, cascade,
dataset protocol, ridge model, TFLite export, PIN/payload, public motion baseline
and demo artifacts are complete and rehearsed. Missing real Android, battery,
backend, camera, representative motion, real fusion and continuous false-alarm
results must remain explicitly marked as future work.
