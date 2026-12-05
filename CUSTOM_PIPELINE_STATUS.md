# SheAlert custom-data pipeline: status as of 2026-12-05

Every number below was measured in this session. It comes either from a file under `shealert_audio_pipeline/output/` or from a script named below. **Update:** the Kaggle runs (notebooks 01–04) are done. Their results, and what they mean, are in `docs/CUSTOM_URDU_PROGRESS_REPORT.md` and `CHANGELOG.md`. This file keeps the Phase 0 findings.

## Phase 0 findings

### Custom dataset integrity (`dataset_manifest.csv` vs `dataset_splits.csv`)

- 1,238 rows in each file and 1,238 matched. There are no duplicates, and no mismatches in speaker, gender or class.
- Class matches the filename code and the folder for every clip. No speaker appears in more than one fold, and all 1,238 files are on disk.
- **Test fold 0:**
  - 14 speakers: F007, F018, F025, F034, F035, F036, F040, F044, F045, F053, F064, M026, M030, M033;
  - 255 clips: 112 Distress, 75 Aggression, 68 Normal.
- Folds 1–4 have 255, 254, 248 and 226 clips from 14, 16, 15 and 13 speakers. Class shares per fold are close to 44 / 29 / 26 % (Distress / Aggression / Normal).
- **All 255 test clips were recorded in the quiet room (E01).** All non-quiet recordings (E02/E03/E04/E06, 76 clips) are in folds 2–4. The clean test set therefore says nothing about noise; the noisy test sets and simulated streams have to carry that question.
- The test fold contains incomplete speakers:
  - F045 and F053 have 2 Distress clips each and nothing else;
  - F007 and F025 have no Normal clips.

  The test set is frozen, so it is left as is and stated here.
- `SheAlert_Dataset_Metadata.csv` has 1,287 rows. 85 of its names are not in the manifest and 41 manifest names are not in it (the 56 male clips removed locally, plus renames). It is not used for training.
- Pinned identity: splits SHA-256 `cd7d12c8…`, manifest `42a34864…`, audio-set digest `e617808e…`.

### Group F review: `augment_audio.py` and `verify_augmentation.py` (both left untouched)

| # | Finding | Evidence | Effect |
|---|---|---|---|
| F1 | `--fold` semantics: when the split file has a `fold` column and no `split` column, "train" means every fold except `--fold`. With `--fold 1` that **includes the test fold 0**. | `augment_audio.py:204-206` | Test-leakage trap. The existing run used the `split` column, so the old augmented set has **0 test-speaker copies** (verified). |
| F2 | The 40 % class-share rule counts all originals, test fold and rejected clips included (`orig_counts` is incremented before the split filter). | `:599-601`, `:458-494` | The Distress multiplier was cut to 1 while Aggression and Normal got 2. The augmented mix moved Distress from 44 % to 35.5 %. |
| F3 | The `--min_duration` default is 3.0 s, which would reject 56 % of clips (Distress 58 %). The old run used 1.0 s (the report shows `too_short_lt_1.0s`), but the arguments are not written to the report or manifest. | `:93-97`, `augmentation_report.txt` | Not reproducible from the outputs alone. |
| F4 | No real background noise: the old run had no `--noise_dir`. Augmentation was white noise, pitch, stretch and gain only. | report technique counts | No real-world noise exposure at all. |
| F5 | `--noise_dir` is never split by file, and white-noise SNR is computed against whole-clip RMS, so silences inflate the effective SNR. | `:221-227`, `:303-309` | Noise could repeat between training and test, and the effective SNR is wrong. |
| F6 | The source QC drops 37 clipped or low-SNR clips (SNR < 10 dB) from augmentation. | `:275-283` | Augmentation is biased toward the cleanest recordings. |
| F7 | `verify_augmentation.py` checks leakage only when `--split_file` is given. Its class-share check also counts test originals, and it has no check on noise-file separation or per-level counts. | `verify_augmentation.py:139-153` | Replaced by `custom/verify_augmentation_v2.py`. |
| F8 | Manifests store absolute `c:\dataset_fyp\…` paths. | CSV headers | Not portable; the new loader resolves paths relative to the dataset root. |

### Zero-shot shipped Ridge (public data only)

| Test set | Macro-F1 | Accuracy | Distress recall | Aggression recall | Normal → Distress |
|---|---|---|---|---|---|
| Custom test fold 0, official preprocessing (scored once) | **41.3 %** [36.9, 45.7] | 46.7 % | 53.6 % | **9.3 %** | 23.5 % |
| Custom test fold 0, phone preprocessing | 40.7 % [36.0, 45.4] | 45.9 % | 51.8 % | 9.3 % | 23.5 % |
| RealWorld-Urdu (76 clips, explicit arguments) | accuracy **43.42 %** | | (no Distress clips) | 10.8 % (4/37) | 23 % (9/39) |

The public model does not transfer to our own Urdu recordings. Aggression is almost never recognised, and about a quarter of Normal clips are called Distress. Training on custom data is necessary.

### Preprocessing mismatch (custom folds 1–4, never seen by the public model, so a valid validation set)

| Variant | Macro-F1 | Agreement with training preprocessing | Mean cosine |
|---|---|---|---|
| A: whole-clip normalisation, zero pad (training/cache) | 40.9 | 100 % | 1.000 |
| B: per-window normalisation, zero pad (phone) | 40.4 | 99.4 % | 0.998 |
| C: per-window, loop pad | 40.3 | 86.0 % | 0.750 |
| D: per-window, synthetic room-tone pad | 35.4 | 83.8 % | 0.758 |
| E: per-window, no padding (native length) | 42.5 | 89.3 % | 0.744 |

- **Normalisation** (whole clip vs per window) is negligible, so the phone rule is adopted everywhere.
- **Padding** moves the embeddings a lot. The public model was trained with zero padding, which biases this comparison towards A and B. The padding policy is therefore chosen on validation after retraining, among zero, native and real-noise padding (Phase 4 step 1).
- **Time:** YAMNet takes about 21–24 ms per 3 s window on this host CPU (not a phone number).

### Tier 2 gate measured on real recordings (`analysis/tier2_kotlin_parity.py`, folds 1–4 plus ESC-50)

The Python Tier 2 as configured (RMS > 1500, pitch > 300 Hz, ZCR > 0.3, 2 of 3) passes:

- **only 7.5 % of Distress windows**;
- 8.8 % of Aggression windows;
- 10 % of noise windows.

If Tier 2 sits in front of the classifier, it would block about 92 % of real distress phrases. Phase 5 therefore reports every stream result with and without Tier 2. The likely fix is to keep Tier 1 (VAD) as the power gate and drop or retune Tier 2 on validation streams. This is not yet decided and is flagged for you.

## Ranked improvements (expected gain vs risk)

| Rank | Improvement | Evidence | Gain | Risk | Status |
|---|---|---|---|---|---|
| 1 | Train on custom data (custom only, or public + custom) | Zero-shot 41.3 % on the custom test | Large: needed to be usable on our own Urdu | Low | Code ready; Kaggle 01/02 |
| 2 | Re-evaluate Tier 2 (drop, or retune on validation streams) | Passes 7.5 % of Distress windows | Large for real-time recall | Low (simulation first) | Measured in Kaggle 03 |
| 3 | Fix Kotlin output shape and Tier 2 parity | The app would throw on the first inference | The app works at all | Low | **Done** (not tested on a phone) |
| 4 | Augmentation v2 (real noise, reverb, mic band, clipping, dropouts; level sweep) | Old augmentation had no real noise and the test set is all quiet room | Expected 2–4 points on noisy sets (to be measured) | Low | Code ready; Kaggle |
| 5 | Calibrated threshold plus k-of-n on validation streams; remove the uncalibrated "D + A ≥ 0.50" rule (Phase 6) | 23 % Normal → Distress zero-shot | Fewer false alarms per hour | Low | Needs Phase 5 numbers and your approval |
| 6 | Single threshold/temperature code; provenance and cache refusal | CODE_REVIEW issues 6, 7, 14 | Reproducibility | None | **Done** |
| 7 | `FastRidgePath` | 7.4× faster than sklearn, identical to 1e-15 | Faster grids | None | **Done** |
| 8 | 4th Background class | Not measured yet | Possibly fewer false alarms on non-speech | Changes the label set (needs your OK to ship) | Experiment only, Kaggle 03 |

## What is still unknown

- ~~Every Phase 4 and Phase 5 number~~: measured on Kaggle; see `docs/CUSTOM_URDU_PROGRESS_REPORT.md`.
- Whether stream-style training or keyword spotting makes continuous listening usable.
- The re-recorded test (needs the demo phone and a speaker).
- How the Kotlin behaves on a real phone (latency, the TFLite runtime, the microphone path). Nothing was compiled or run on a device.
- Live-device performance: next phase, per `RECORDING_PROTOCOL.md`.
