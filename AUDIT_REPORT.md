# SheAlert — Read-Only Technical Audit

**Date:** 2026-12-05
**Scope:** whole repository, audio pipeline, the custom dataset (where access allowed), augmentation, real-time readiness, tests.
**Method:** I read the code, CSV/JSON result files and the file listing, and recomputed numbers myself where I could. Nothing was modified, moved, trained or regenerated. This file is the only file created in the repository.

**Labels used for every claim**

- **CONFIRMED**: I checked it myself against code, data or saved results.
- **NOT CONFIRMED**: I checked it and the evidence disagrees, or the claim is mislabelled.
- **UNVERIFIABLE**: I could not check it here. The reason is given each time.

**Access limits in this audit (important)**

Your `.claude/settings.json` blocks reads of `audio data set fyp/**`, `output/cached_embeddings/**`, every `*.npz`, `*.wav` and `*.tflite`, and `output_frozen_split_v1/**`. A shell `ls` of the custom dataset was also refused. I did not work around these rules. As a result:

- I could **not** open `augment_audio.py`, `verify_augmentation.py`, `dataset_manifest.csv`, `dataset_splits.csv`, `augmentation_manifest.csv`, `augmentation_report.txt`, `DATASET_SUMMARY.md` or `SheAlert_Dataset_Metadata.csv`.
- I analysed the custom dataset from file names only, using `complete_file_structure.txt` (repo root, 141,650 lines, written 2026-12-05 00:09). The names follow `SHEA_<speaker>_<class>_<line>_R<take>_E<env>[__aug<n>_<ops>].wav`, so speaker, gender, class, phrase, take, environment and augmentation type can all be read from them.
- I could **not** re-run the saved model on embeddings or audio (Section 7). I re-derived every metric I could from the saved CSV and JSON results instead.

To unlock the remaining checks, see Section 10, "Decisions you need to make", item 1.

---

## Summary

### What works (CONFIRMED)

- **Tests:** 82/82 pass under Python 3.12.4 with TensorFlow 2.20.0, taking 46.6 s.
- **Public-data split hygiene:**
  - `splits.csv` and `verified_splits.csv` have 0 duplicate paths and 0 speaker/source groups in more than one fold.
  - No group IDs fall back to per-file IDs.
  - Fold class shares are within about 1 point of each other.
  - The `splits.csv` SHA-256 matches `SPLIT_INFO.txt`.
- **`verified_splits.csv`:** it is exactly `splits.csv` minus 340 UrduSpeech rows. No fold or label changed.
- **Ridge numbers:** 73.30% pooled macro-F1, 73.55% accuracy, and per-class recall of Distress 62.70%, Aggression 77.70% and Normal 79.80% all match `verified_head_variants.json` and `head_experiments/results_table.csv`.
- **Matched-FAR numbers:** 1%/5%/10%/20% FAR give 19.14/42.87/55.65/70.53% Distress recall. These match `ridge_matched_far.json`, and the thresholds were fitted on validation folds.
- **E2 ensemble:** 75.05% pooled macro-F1 matches `results_table.csv`.
- **Kaggle Step 1B means:** recomputed from `result_kaggle/comparison_summary.csv` (15 rows) they are Ridge 73.31 ± 1.04, MLP 71.11 ± 1.98 and Step 1B 66.96 ± 2.56. All match.
- **Ridge FP16 parity:** 100% class agreement on 100 clips, maximum probability difference 0.01006 (`stage1_verification/verified_ridge/real_audio_parity.json`).
- **Kotlin preprocessing:** peak normalisation on the 48,000-sample window is implemented as documented.

### What is broken or misleading

1. **No real held-out test set for the deployed model.**
   - `export_verified_ridge_head.py` (lines 51–56) fits the shipped ridge on all 21,889 CV clips.
   - The only data it has never seen is 76 RealWorld-Urdu clips, none of them Distress.
   - The 73.30% is a cross-validation estimate of the method, not a test score of the shipped file.
2. **The model does poorly on real phone recordings.** On RealWorld-Urdu the shipped ridge flags only 10 of 37 Aggression clips as a threat (27%). It also flags 10 of 39 Normal clips as a threat (26%). That is close to chance at the threat level.
3. **The Android handover folder ships the wrong model.**
   - `android_handover/models/` holds `shealert_e2e_audio_fp16.tflite` and `stage1_head_fp16.tflite`.
   - The first file is byte-identical to `output/models/stage1_e2e_raw_fp16.tflite` (SHA-256 `127e33bf…`). It is the legacy MLP head trained on all folds of the old split.
   - The official ridge `.tflite` is not in the folder.
   - The Kotlin thresholds (0.20/0.25/0.35/0.45, plus a rule that alerts whenever Distress + Aggression ≥ 0.50) come from that old model. They are not the ridge's calibrated thresholds, which are about 0.65 at 5% FAR and need temperature 0.559 applied first.
4. **The "fine-tuned FP16 parity failed (68%)" claim is mislabelled.** `export_shealert_e2e.py` (line 104) overwrote `stage1_e2e_raw_fp16.tflite` with the legacy frozen-head model. `analysis/verify_tflite_parity.py` (lines 31–33) then compared a fine-tuned Keras model against that overwritten file.
5. **The only augmentation experiment (E3) was set up to fail.**
   - It trained on 100% noisy copies and kept no clean originals (`run_e3_augmented.py`, lines 61–62).
   - Its noise pool was every ESC-50 and UrbanSound8K file, including Normal-class clips from the validation and test folds (`cache_augmented_embeddings.py`, lines 34–40).
   - Its 48.46% result therefore does not show that noise augmentation hurts. The rule "do not retry naive 0–20 dB noise caching" in `.claude/rules/audio-ml-protocol.md` rests on this flawed test.
6. **The custom dataset (1,238 originals, 72 speakers) is not connected to the pipeline.** No loader, config entry or script references it. Its 1,468 augmented files were never used in training, embeddings or evaluation.
7. **Training and live audio are preprocessed differently.**
   - Training peak-normalises the whole clip, then centre-crops (`cache_embeddings.py`, lines 87–90 then 131–137).
   - 70–81% of clips are under 3 s, so their 3 s window is padded with digital silence.
   - Live windows are normalised per window and never contain digital zeros.
   - The Python cascade also feeds noise-reduced audio to the classifier, which training never saw, and the Kotlin side has no noise reduction.
8. **The default `python` on PATH (3.15.2) has no packages.** `pytest`, the command given in CLAUDE.md, fails with "No module named pytest". The working interpreter is `py -3.12`.

### What is unknown

- The contents of the custom-dataset CSVs and scripts (blocked, see above).
- Whether the 16 custom-set speakers with no augmented copies are the held-out test split. It is plausible, but I cannot confirm it.
- Durations, SNR and clipping of the custom clips.
- Real per-hour false alarms, Android latency and battery use. None of these has been measured anywhere.

---

## 1. Repo map

### 1.1 Top level

| Path | What it is | Status |
|---|---|---|
| `shealert_audio_pipeline/` | All Python code, results, models and tests | **Current** |
| `audio data set fyp/` | Raw public corpora plus `custom dataset/dataset_fyp/` | Data (read-blocked) |
| `kaggle_step1b_retry/` | Step 1B Kaggle export, verifier and notebook | Current (finished, decision was to keep ridge) |
| `result_kaggle/` | Kaggle 5-fold outputs | Current, evidence only |
| `docs/` | Status docs. `CURRENT_MODEL_STATUS.md` is the canonical one | Mixed: 12 docs still contain superseded numbers (Section 3.3) |
| `docs_backup_before_fix/` | Old docs | **Stale** |
| `complete_file_structure.txt` | 10.6 MB file listing | Helper only |
| `SHEALERT_MASTER_CONTEXT.md`, `SHEALERT_CONTEXT.md`, `FINAL_REPORT.md`, `SHEALERT_PROGRESS.md`, `SHEALERT_PROJECT_QUICK_OVERVIEW.md`, `SheAlert_SRS_SDS (1).md` | Older context and report docs | **Stale**: they cite 75.79%, 87.52%, 22,291 clips and 8.46 MB as current |

### 1.2 Pipeline scripts in run order (official path)

1. **`consolidate.py`**: uses `loaders/*.py` and `config.py`. Writes `output/unified_manifest.csv` (30,201 rows), `training_manifest.csv` (22,305), `splits.csv` (22,305 = 22,229 CV + 76 OOD) and `SPLIT_INFO.txt`. Group IDs come from `utils.extract_group_id` (`utils.py`, lines 69–149).
2. **`audit_dataset_integrity.py`**: writes `dataset_integrity_audit*.json`.
3. **`audit_label_assignments.py`**: writes `label_assignment_audit.csv` and `verified_splits.csv` (21,965 rows = 21,889 CV + 76 OOD; 340 UrduSpeech rows excluded).
4. **`cache_embeddings.py --window-mode center-3s`**: writes `output/cached_embeddings/center_3s/fold_{0-4,ood}.npz`. It reads `splits.csv`; the 340 excluded rows are dropped at load time.
5. **Evaluation:**
   - `run_verified_head_variants.py` → `verified_head_variants.json` (ridge 73.30%)
   - `head_experiments.py` → `output/head_experiments/` (R0…E3)
   - `run_stage1_improvement.py` → `output/stage1_verified/E0_center-3s_nested3way.json` (MLP baseline 71.64%)
6. **`evaluate_ridge_operating_points.py`**: writes `ridge_matched_far.json`.
7. **`export_verified_ridge_head.py`**: writes `stage1_verification/verified_ridge/verified_ridge_head.keras` and `ridge_parameters.npz`. Fits on all CV data with alpha 1.0.
8. **TFLite export:** produces `stage1_verification/verified_ridge/export/stage1_e2e_raw_fp{16,32}.tflite`. These were copied by hand to `output/models/shealert_verified_ridge_fp{16,32}.tflite`; the hashes match (`9b5774f8…` and `b6c94f4d…`). **No script writes the official file names.**
9. **`analysis/verify_verified_ridge_parity.py`**: writes `real_audio_parity.json`.
10. **`evaluate_ood.py`**: writes `stage1_verification/verified_ridge/ood/ood_evaluation.txt` (43.42%).

### 1.3 Current vs stale outputs

| Item | Verdict | Evidence |
|---|---|---|
| `verified_splits.csv` | **Official split** | Used by every current script: `export_verified_ridge_head.py` line 42, `evaluate_ridge_operating_points.py` line 66, `run_verified_head_variants.py` line 62 |
| `splits.csv` | Parent of the verified split; official for caching only | SHA `3cb37ae7…` matches `SPLIT_INFO.txt` |
| `output_frozen_split_v1/` | **Stale** (Oct 1, pre-dedup; 46 cross-fold duplicate groups per the docs) | Read-blocked, so this is UNVERIFIABLE directly |
| `output_backup_before_*` (3 folders) | **Stale** | Dated Sep 30 to Oct 1 |
| `cached_embeddings/fold_*.npz` (top level, Oct 2) | **Stale**: full-clip, old 22,291 split | File dates |
| `cached_embeddings/center_3s/` | **Official embeddings** | Default in every current script |
| `cached_embeddings/multicrop_3s`, `multicrop_3s_corrected`, `augmented_3s` | Stale or incomplete | Docs say the corrected multicrop run was stopped (CPU too slow) |
| `output/stage1_improvement/` | **Stale**: old split. Its confusion matrices sum to 66,873 = 3 seeds × 22,291 | Recomputed |
| `output/stage1_improvement_corrected/` | Intermediate: dedup split before label quarantine, 66,687 = 3 × 22,229 | Recomputed |
| `output/stage1_verified/` | **Current** MLP baseline (65,667 = 3 × 21,889) | Recomputed |
| `stage1_verification/oof_probs.csv` | **Stale**: 22,291 rows (old split) | `wc -l` |
| `stage1_metrics/` | Mostly stale (Oct 2 and Oct 7 files) | Dates |
| `output/models/stage1_head_*`, `stage1_e2e_raw_*`, `shealert_e2e_audio_fp16` | **Stale or legacy**. See Issue 3 | Hashes |
| `scratch_*.py` (9 files, Oct 7) | **Stale** exploration scripts | `scratch_export_final_head.py` trained the legacy head on all folds |

**Official model:** frozen YAMNet → 2048-d mean+max of centre 3 s → StandardScaler + Ridge (alpha 1.0, folded into one Dense softmax layer). Files: `output/models/shealert_verified_ridge_fp16.tflite` (6,478,268 bytes = 6.18 MiB) and its FP32 twin.

---

## 2. Data sources

### 2.1 Stage 1 (public data only), from `config.py`, the loaders and `verified_splits.csv`

| Source | Rows in verified CV | Groups | Mapping to SheAlert labels | Evidence |
|---|---:|---:|---|---|
| SEMOUR+ | 10,435 (47.7%) | **24 actors** | Fearful→Distress, Anger→Aggression, Neutral→Normal | `config.py` line 85 |
| UrduSpeech | 5,208 (5,548 before quarantine) | 935 speakers | Already sorted into D/A/N (identity map); 340 ambiguous rows quarantined | `config.py` line 88; `loaders/urduspeech.py` |
| CREMA-D | 2,532 | 91 actors | FEA→Distress, ANG→Aggression. **Neutral not used** | `loaders/cremad.py` line 19 |
| UrduSER | 1,500 | **10 actors** | Fear→Distress, Angry→Aggression, Neutral→Normal | `config.py` line 76 |
| AudioSet screaming | 830 | 830 videos | All mapped to Distress | `loaders/audioset_scream.py` line 29 |
| UrbanSound8K | 640 | 409 | All mapped to Normal (one class excluded in the loader) | `loaders/urbansound8k.py` |
| RAVDESS | 384 | 24 actors | 05 angry→Aggression, 06 fearful→Distress | `loaders/ravdess.py` line 21 |
| URDU-Dataset-master | 200 | 9 speakers | Angry→Aggression, Neutral→Normal | `config.py` line 79 |
| ESC-50 | 160 | 157 | All mapped to Normal | `loaders/esc50.py` |
| RealWorld-Urdu (OOD only) | 76 | 76 (one per file) | Angry→Aggression, Neutral→Normal; **no Distress** | `config.py` line 82 |

All of these are **proxy labels**. Acted fear, sadness-free "Fearful" and generic screams stand in for "Distress". Acted anger stands in for "Aggression". None of them is a real assault phrase. CONFIRMED.

### 2.2 Stage 2

- **Code:** `stage2_ingest_and_qc.py` and `train_stage2_urdu.py`.
  - `train_stage2_urdu.py` expects `output/stage2_custom_data/stage2_manifest.csv`. **That folder does not exist.** CONFIRMED.
  - It starts from the **rejected** fine-tuned weights in `stage1_verification/e2e_anchor_fold2/` (lines 54 and 60).
  - It has **no validation or test split**; the "accuracy" it prints is training accuracy (lines 213–300).
  - It has only ever run in synthetic dry-run mode.
- **The custom dataset is not connected.** A grep across the repo (excluding the listing file) for `custom dataset`, `dataset_fyp`, `dataset_splits`, `dataset_manifest`, `SHEA_` and `data_augmented` finds **one** hit: a print string in `train_stage2_urdu.py` line 252. CONFIRMED: there is no loader and no use in training, embeddings, evaluation or OOD tests.

### 2.3 What the custom dataset contains (from file names, CONFIRMED)

- **Originals:** 1,238 WAVs: Distress 550, Aggression 365, Normal 323.
- **Speakers:** 72 (58 female with 827 clips, 14 male with 411 clips).
- **Per gender and class:** F/A 240, F/D 382, F/N 205, M/A 125, M/D 168, M/N 118.
- **Folder checks:** folder gender matches the file prefix in every case; folder class matches the class code in every case; no duplicate keys.
- **Phrases:** Distress uses 4 phrase codes (BCH, CHM, HLP, MAD). Aggression uses lines 01–09. Normal uses Q01–Q09.
- **Takes:** R1 937, R2 245, R3 56.
- **Environment:** E01 1,163 (**93.9%**), E02 30, E04 23, E03 20, E06 2. **The 93.9% quiet-room concern is CONFIRMED.**
- **Incomplete speakers:**
  - M028 has only 1 of 9 Normal clips; M032 has 8 of 9 Aggression.
  - 14 female speakers have **only 1–4 Distress clips**: F008, F011, F012, F026, F033, F038, F043, F045, F051, F053, F054, F057, F059, F068.
  - 8 have no Normal at all: F007, F023, F025, F030, F039, F047, F052, F069.
  - F016 and F070 have only 1–2 Normal clips.
- **Environment per speaker:** one environment only for every speaker (for example F027 is all E04, F029 all E03, F069 and F071 all E02). **Environment is fully confounded with speaker.** A model can learn "this room = this person", and environment cannot be tested separately from speaker.

---

## 3. Experiment history

### 3.1 Results table (each number recomputed from the file named)

| Experiment | Data / split | Embedding | Head | Pooled macro-F1 | Acc. | Recall D / A / N | Other | Source file | Verdict |
|---|---|---|---|---:|---:|---|---|---|---|
| Legacy 5-fold (Oct 2) | Old 22,291 split (had duplicates) | Full clip, mean+max | MLP | 75.79–78.61 (docs) | – | – | – | `stage1_metrics/5fold_results.json` | Superseded; not deployment-matched |
| E0 full | Old 22,291 | Full clip | MLP | 65.68 | 65.64 | 88.6 / 51.6 / 56.0 | Earlier log row says **73.72** | `stage1_improvement/E0_full_nested3way.json` | **Contradiction:** same config logged twice with different results |
| E0 centre-3 s | Old 22,291 | Centre 3 s | MLP | 71.60 | 71.82 | 62.1 / 74.4 / 78.7 | Log also has **64.41** twice for the same config | `stage1_improvement/E0_center-3s…json`, `…results.csv` | **Contradiction:** unstable or code changed between runs |
| E1 multicrop | Old 22,291 | 5 random 3 s crops | MLP | 72.74 | 72.98 | 62.9 / 74.1 / 81.2 | Alert: 87.5% Distress recall at 40.1% Normal FAR | `stage1_improvement/E1_multicrop…json` | Old split, never redone on the verified split |
| E2 label cleaning / E4 focal + weight decay | Old split | Centre 3 s | MLP | 65.45 (both) | – | – | **E2 and E4 log identical F1 values** (65.31 / 65.45 / 67.11) | `stage1_improvement_results.csv` | **Suspicious:** likely a logging or copy bug; the baseline inside them (65.45) ≠ E0 (71.60) |
| E3 noise augmentation | Old split | Augmented 3 s | MLP | 48.46 | 51.09 | 28.9 / 43.4 / 77.5 | ESC-50 + US8K noise, 0–20 dB, **train on augmented only** | `stage1_improvement/E3_augmented…json` | Flawed design (Section 5) |
| E5 source balancing | Old split | Centre 3 s | MLP | 46.23 | – | – | – | `…results.csv` | Negative result |
| E0b corrected | Dedup 22,229 | Centre 3 s | MLP | 70.61 | 71.02 | 58.7 / 71.8 / 81.6 | – | `stage1_improvement_corrected/…json` | Intermediate |
| **E0 verified (MLP baseline)** | **Verified 21,889** | Centre 3 s | MLP | **71.64** | 72.01 | 60.3 / 76.7 / 78.6 | Val-threshold alert: 88.1% D recall at 43.4% Normal FAR | `stage1_verified/E0_center-3s…json` | CONFIRMED |
| **R0 Ridge (official)** | Verified, 5 folds × 3 seeds (11, 29, 43), nested (val = t+1) | Centre 3 s, mean+max 2048-d | StandardScaler + RidgeClassifier, alpha ∈ {0.1, 1, 10} chosen on val | **73.30** | 73.55 | 62.7 / 77.7 / 79.8 | 5% FAR → 43.54% D recall; OOD 43.42% | `head_experiments/results_table.csv`, `verified_head_variants.json` | CONFIRMED |
| LDA shrinkage | Same | Same | LDA | 73.36 | 73.51 | 64.5 / 77.5 / 78.3 | – | `verified_head_variants.json` | CONFIRMED (not mentioned in the docs) |
| R1 | Same | Same | Ridge + source-class weights | 70.18 | – | 62.5 / 78.4 / 70.7 | – | `results_table.csv` | CONFIRMED |
| L1 | Same | Same | Logistic regression | 73.70 | – | 63.8 / 77.2 / 80.3 | 5% FAR → 45.39% | Same | CONFIRMED |
| M0 | Same | Same | MLP 2048-256-64-3 | 74.51 | – | 66.2 / 75.5 / 81.5 | 5% FAR → 46.92% | Same | CONFIRMED |
| M1 | Same | Same | MLP + weights + dropout + FAR penalty | 68.57 | – | – | – | Same | CONFIRMED |
| E1 (head) | Same | Same | R0 + M1, calibrated | 73.82 | – | – | – | Same | CONFIRMED |
| **E2 (head)** | Same | Same | R0 + M0, calibrated | **75.05** | – | 65.5 / 77.6 / 82.1 | 5% FAR → 48.16%; OOD 44.74% | Same | CONFIRMED |
| E3 (head) | Same | Same | L1 + M0 | 74.70 | – | – | 5% FAR → 48.32% | Same | CONFIRMED |
| Ridge matched-FAR | Verified | Same | Ridge + temperature (mean T = 0.559 ± 0.017) | – | – | – | 1/5/10/20% FAR → 19.14/42.87/55.65/70.53% D recall; thresholds 0.870/0.651/0.508/0.332 | `ridge_matched_far.json` | CONFIRMED |
| Step 1B Oct 7 (fine-tune, w = 1.3, batch size 1) | Fold 2 only, old split | Raw waveform | Fine-tuned layer 13/14 + head | 44.67 (vs 46.72 frozen) | – | – | Normal FAR 72.78% | `docs/STAGE_1_VALIDATION_AUDIT.md` | Rejected. The 46.72 baseline used the leaky legacy head |
| Step 1B Kaggle (fair) | Verified, 5 folds, seed 11 | Random 3 s train / centre 3 s eval | Fine-tuned layer 13/14 + head | 66.96 ± 2.56 | – | – | 5% FAR → 37.29%; OOD 49.73% | `result_kaggle/comparison_summary.csv` | CONFIRMED (KEEP RIDGE) |
| Shipped ridge (all-data fit) | Trained on all 21,889 | Centre 3 s | Ridge, alpha 1.0 | Training F1 **81.70** | 81.88 | 73.9 / 83.8 / 87.4 | Training confusion matrix [[5325,805,1071],[559,5438,496],[696,339,7160]] | `verified_ridge_summary.json` | This is training data, not a test score |
| Shipped ridge on OOD | 76 RealWorld-Urdu | Centre 3 s | Same | – | 43.42 | – / 10.8 / 74.4 | Confusion matrix A: [6,4,27], N: [9,1,29] | `verified_ridge/ood/ood_evaluation.txt` | CONFIRMED |

### 3.2 Contradictions between files

1. **OOD Aggression recall:** `results_table.csv` (R0, fold models) says **5.41%**; the shipped all-data ridge says **10.81%**. Both report 43.42% accuracy. They are different models, but the docs quote both without saying so.
2. **MLP baseline:** `WORK_LOG.md` says the "corrected authoritative E0b" is 70.61%. `CURRENT_MODEL_STATUS.md` says the frozen MLP baseline is 71.6431%. Both exist, on different splits (dedup vs verified). The work log calls the wrong one authoritative.
3. **E0 log rows disagree:** `stage1_improvement_results.csv` logs the same E0 configuration with three different results (71.60 / 64.41 / 64.41 for centre 3 s; 73.72 / 65.68 for full clip). Only the last value of each is in the JSON.
4. **E2 and E4 identical:** they report identical numbers in `stage1_improvement_results.csv`. Their "did not beat baseline" conclusion is therefore not trustworthy.
5. **Parity of the same TFLite file:** SHA `127e33bf…` gives 100% agreement in `e2e_benchmark_summary.json` (Oct 7, 50 clips) and 68% in `tflite_real_parity_audit.json` (Nov 23). The second compares against a different, fine-tuned Keras model (Issue 4).
6. **FP16 size:** `tflite_e2e_benchmark.json` says `stage1_e2e_raw_fp16` is **7.20 MB**; the file on disk is **8.46 MB** (8,872,640 bytes). This proves it was overwritten.
7. **Status doc vs Kaggle:** `SHEALERT_COMPLETE_PROJECT_STATUS.md` §15 says "Five-fold fine-tuned CV … only Fold 2". This is superseded by the Kaggle 5-fold run, but the paragraph was not updated.
8. **Recordings:** `SHEALERT_COMPLETE_PROJECT_STATUS.md` §22 says "repository evidence finds no real custom recordings". **NOT CONFIRMED today:** 1,238 custom originals now exist.

### 3.3 Docs that still cite superseded numbers (75.79 / 75.97 / 87.52 / 87.5% / 8.46 MB / 78.9%)

`SHEALERT_MASTER_CONTEXT.md` (6), `WORK_LOG.md` (6, historical entries), `SheAlert_SRS_SDS (1).md` (4), `docs/FYP_VIVA_DEFENSE_SLIDES_OUTLINE.md` (4), `docs/CURRENT_MODEL_STATUS.md` (2, in its rejected list, which is fine), `FINAL_REPORT.md`, `SHEALERT_PROGRESS.md`, `SHEALERT_PROJECT_QUICK_OVERVIEW.md`, `docs/STAGE_1_IMPROVEMENT_REPORT.md`, `README_HANDOVER.md`, `SHEALERT_COMPLETE_PROJECT_STATUS.md`, `CLAUDE.md` (1 each).

**The viva slide outline is the risky one.**

---

## 4. Leakage and split health

### 4.1 Main pipeline (CONFIRMED by script, `splits.csv` and `verified_splits.csv`)

- **Group leakage:** 0 groups in more than one fold, in both files. There are 2,535 groups in `splits.csv` and 2,489 in `verified_splits.csv`.
- **Labels:** the label in `splits.csv` matches `training_manifest.csv` for all 22,305 rows. `label_assignment_audit.csv` changed 0 labels; it only excluded 340 rows (252 Distress, 88 Aggression).
- **Fold sizes (verified):** 4,379 / 4,374 / 4,376 / 4,377 / 4,383.
- **Class shares per fold:** Distress 32.6–33.2%, Aggression 29.0–30.2%, Normal 37.0–38.0%.
- **Source imbalance across folds (CONFIRMED, a real weakness):**
  - **UrduSER** has 10 actors over 5 folds: folds 2 and 3 contain **one actor each** (150 clips).
  - **URDU-Dataset-master** fold 0 has **4 clips**.
  - Per-source recall on these is therefore very noisy. UrduSER Distress recall swings from 22% to 48% across Kaggle folds.
- **Script and content overlap (not speaker leakage, but inflation risk):**
  - All 12 CREMA-D sentences appear in all 5 folds.
  - SEMOUR+ (47.7% of CV) is scripted, with only 24 actors.
  - The model may partly learn sentence and recording-studio identity. UNVERIFIABLE without audio-level near-duplicate checks; near-duplicates were never measured (status doc §8).
- **UrduSpeech:**
  - Groups are `SPEAKER_####`. All 12 programme types (DRAMA, FILM, …) span all folds, as expected.
  - I **cannot verify** whether speaker numbers are global or per-episode diarisation labels. If they are per episode, the same person or the same episode audio could sit in two folds.
  - 935 speakers; median 3 clips per speaker, maximum 102.
- **RealWorld-Urdu (OOD):** grouped one per file (WhatsApp audio) and separate from CV. Exact-content dedup across all sources was done (`consolidate.py`, lines 110–158). Speaker overlap with URDU-Dataset-master is **UNVERIFIABLE** (no speaker IDs).
- **`output_frozen_split_v1`:** read-blocked, UNVERIFIABLE directly. The docs report 46 cross-fold exact-duplicate groups in it.

### 4.2 Results that may be inflated by leakage

| Result | Why | Confidence |
|---|---|---|
| Every number from `stage1_head_best.keras`, `shealert_e2e_audio_fp16.tflite` or `stage1_e2e_raw_fp16.tflite` (current file): the Oct 7 ROC "Fold 2 F1 74.3%", the parity "85–100%", the simulator scenarios, the 78.9% OOD threat claim, the 46.72% baseline in the Step 1B audit | `scratch_export_final_head.py` lines 12–22 trains this head on **all 5 folds** (old split), so any fold evaluation is on training data | High |
| Oct 2 5-fold 75.79–78.61% | Old split with 46 cross-fold duplicate groups (per the docs) | Medium (docs-based) |
| `stage1_improvement/*` (E0–E5) | Old 22,291 split, before dedup | Medium |
| Ridge `keras_to_ground_truth_agreement_pct` 85% | Fold 2 clips were in the shipped ridge's training data | High |
| Current R0/E2 CV numbers | No speaker leakage found. Possible scripted-sentence and studio effects (SEMOUR+, CREMA-D) | Low to medium |

### 4.3 Custom dataset: `dataset_manifest.csv` vs `dataset_splits.csv`

**UNVERIFIABLE.** Both files are read-blocked, so I could not check row matches, duplicates, label mismatches, speaker overlap across folds, or per-fold class and gender balance.

From file names:

- 0 duplicate (speaker, class, phrase, take, environment) keys.
- 0 folder/label mismatches.
- 0 gender mismatches.
- Incomplete speakers are listed in Section 2.3.

**Indirect evidence about the split:**

- 16 speakers have **no** augmented copies: F007, F011, F012, F018, F025, F034, F035, F036, F040, F044, F045, F053, F064, M026, M030, M033. They have 258 originals (20.8%: D 115, A 75, N 68; 13 female, 3 male).
- In the other 56 speakers, 941 of 980 originals (96%) have augmented copies.
- That pattern strongly suggests augmentation was limited to non-test speakers, and that those 16 are the test speakers.
- **PLAUSIBLE, not confirmed.** Check it against `dataset_splits.csv`.

---

## 5. Augmentation health

### 5.1 Custom `data_augmented/` (1,468 files): CONFIRMED from file names

- **Count:** 1,468 = Aggression 558 + Normal 499 + Distress 411. 941 source clips: 527 with 2 copies, 414 with 1.
- **Copies per class:** Aggression 2 per clip, Distress 1 per clip, Normal mostly 2. This is consistent with a class-share balancing rule (after augmentation: D 961, A 923, N 822).
- **Operations present:** `wnoise` 687, `pitch` 645, `stretch` 632, `gain` 498. Combinations: wnoise+gain, wnoise, wnoise+pitch, pitch+gain, pitch+stretch, wnoise+stretch, stretch, stretch+gain, pitch.
- **Not present:** no background or real-noise operation, no clipping, no dropout or missing-audio, no reverberation.
- **Every augmented file traces back to an existing original.** Originals are kept separately in `female/` and `male/`.

### 5.2 Your known concerns, one by one

| Concern | Verdict | Evidence |
|---|---|---|
| min_duration 3.0 s skips ~53% of clips, mostly Distress/Aggression | **NOT CONFIRMED by file names.** Only 39 of 980 originals from augmented speakers (4%) lack copies: D 24, A 11, N 4. Overall 297/1,238 have no copies, and 258 of those are the 16 probable held-out speakers. The 53% may come from `augmentation_report.txt` or an older run. | Listing analysis |
| SNR 15–30 dB white, 10–25 dB background is too mild | Script ranges are **UNVERIFIABLE** (blocked). File names show **only white noise**; no background-noise file was produced. Separately, `train_stage2_urdu.py` uses 8–15 dB white noise (line 106) and E3 used 0–20 dB real noise | Listing; code |
| 93.9% quiet room (E01) | **CONFIRMED** (1,163/1,238), and environment equals speaker | Listing |
| No clipping or missing-audio simulation; no level control | **CONFIRMED** for the files produced. No `clip`, `drop`, `mask` or `gap` operations exist, and each source has a fixed 1 or 2 copies, so there is no 20/30/50% control | Listing |
| Class-share rule uses QC-filtered counts | **UNVERIFIABLE** (script blocked). The copy counts are consistent with a class-share rule | Listing |
| Train and test noise separated? | Custom set: no real-noise files were used, so not applicable. **Public E3: NOT separated.** The noise pool is every ESC-50 and US8K file (`cache_augmented_embeddings.py` lines 34–40), and the same clips are Normal-class samples in the val/test folds | Code |

### 5.3 Was augmented data ever used?

- **Custom augmented data:** never. No code references it. CONFIRMED.
- **Public E3** (`cache_augmented_embeddings.py` and `run_e3_augmented.py`):
  1. It trains **only** on augmented embeddings and has no clean originals (lines 61–62).
  2. Noise clips come from the Normal class itself, including validation and test clips. That is leakage and label noise.
  3. Its scaling differs from clean preprocessing: augmented audio is only re-normalised if its peak goes above 1.0 (line 70), while clean audio is always peak-normalised.
  4. It augmented every fold. Only training folds were used for training, so augmented copies of val/test clips did not enter training.
  - Verdict: E3's 48.46% says nothing about properly designed augmentation.

### 5.4 Gap vs what your supervisor asked for

| Supervisor asked | Exists? |
|---|---|
| Noise augmentation, originals kept | Partly: white noise only, originals kept |
| Clipping augmentation | **No** |
| Missing-audio (dropout/gaps) augmentation | **No** |
| Levels 20/30/50% | **No** (fixed copies per clip) |
| Held-out test set | Public: no true test for the shipped model (CV only plus 76 OOD clips). Custom: probably 16 speakers, unconfirmed and unused |
| Live-recording check | **No** measurement anywhere |

---

## 6. Real-time readiness

### 6.1 Is preprocessing the same everywhere?

| Step | Training cache | Ridge TFLite parity test | Python cascade / simulator | Android Kotlin |
|---|---|---|---|---|
| Resample to 16 kHz mono | Yes | Yes | Assumed | Assumed (`AudioRecord`) |
| Peak normalisation | **Whole clip, before crop** (`cache_embeddings.py` lines 87–90) | Whole clip | **None before the classifier** (`cascade_engine.py` lines 105–109) | **Per 3 s window** (`SheAlertAudioClassifier.kt` lines 77–88) |
| Window | Centre 3 s; **pad with zeros if short** (70% of Distress, 81% of Aggression and 68% of Normal clips are under 3 s) | Same | 3 s | 3 s live, never padded |
| Noise reduction | None | None | **Spectral subtraction on** (`cascade_engine.py` lines 112–118; simulator `enable_noise_reduction=True`) | **None** |
| Model | Ridge | Ridge | **Legacy e2e head** (`simulate_pipeline.py` line 69) | Defaults to the ridge file name, but the handover folder ships the legacy models |
| Temperature / thresholds | T = 0.559, val-fitted | – | `probs[0] + probs[1]` | 0.20–0.45 Distress or D+A ≥ 0.50, **uncalibrated** |
| k-of-n smoothing | Utility only (`calibration_and_smoothing.py`) | – | **Not wired in** | **Not wired in** |

**Verdict: not identical. CONFIRMED.** The three biggest mismatches:

1. Padded digital silence in training that never occurs live.
2. Noise reduction applied only in the Python cascade.
3. Thresholds that do not match the shipped model.

### 6.2 Background and no-speech handling

- **Tier 1** (`tier1_vad.py`): WebRTC VAD, 30 ms frames, ≥ 15% voiced frames and RMS ≥ 0.005.
- **Tier 2** (`tier2_rules.py` line 40, `AudioCascadeManager.kt` line 12): RMS ≥ 1,500 int16, pitch ≥ 300 Hz, ZCR ≥ 0.30; 2 of 3 must pass.
- **Microphone watchdog** (`mic_monitor.py`): 5 s outage flag.
- **There is no "background/other" class.** Everything that passes the gates is forced into D/A/N.
- **Risks (my judgement, not measured):**
  - Traffic, crowd or TV noise can pass ZCR + RMS and reach the classifier.
  - A frightened whisper or a phone in a bag can fail the RMS gate.
  - Screams with little periodic voicing can fail VAD.
- The Tier 2 thresholds were set from **dataset** RMS. Phone microphone gain was never measured.

### 6.3 What was measured on real or OOD audio

| Measurement | Result | Status |
|---|---|---|
| Ridge on RealWorld-Urdu (76 phone clips) | Accuracy 43.42%. Aggression flagged as threat (D or A) **10/37 = 27%**; Normal raised as threat **10/39 = 26%** | CONFIRMED (`ood_evaluation.txt`) |
| Ridge per-source Distress recall (CV) | UrduSER 34.8%, UrduSpeech 42.8% vs AudioSet 77.0%, CREMA-D 78.6% | CONFIRMED (`results_table.csv`). **The Urdu sources are the weakest.** |
| Ridge FP32/FP16 parity | 100%/100% on 100 Fold 2 clips | CONFIRMED (clips seen in training, but parity is still valid) |
| Host latency 13.73 ms | Laptop CPU only | Not re-measured; Android latency UNMEASURED |
| Per-hour false alarms, continuous streams | Never measured | Confirmed absent |
| Live microphone test | Never done | Confirmed absent |

### 6.4 What is most likely to fail live (ranked by my judgement)

1. **Too many false alarms on normal Urdu speech.**
   - Kotlin's 0.25 Distress threshold plus the D+A ≥ 0.50 rule, applied to uncalibrated ridge softmax.
   - For comparison: even the calibrated 0.33 threshold already gives **20% Normal FAR per window**.
   - At 20 windows a minute, a 5% per-window FAR is roughly one false alarm every minute of loud speech, unless k-of-n smoothing and the cascade cut it down. Neither has been measured together.
2. **Missed real Urdu aggression and distress.** OOD Aggression is flagged only 27% of the time, and UrduSER/UrduSpeech Distress recall is 35–43%.
3. **Domain shift from studio corpora to the phone microphone.** 47.7% of training is scripted SEMOUR+, and 93.9% of the custom set is quiet-room audio.
4. **The legacy model is shipped by accident.** It is the default file in the handover folder.

### 6.5 TFLite parity audit files

- `stage1_verification/verified_ridge/real_audio_parity.json`: valid. **CONFIRMED.**
- `stage1_metrics/tflite_real_parity_audit.json` (68%): **misattributed** (Issue 4). It does not show that FP16 conversion breaks fine-tuned models.
- `models/e2e_benchmark_summary.json` (100%, 0.2305 max difference): refers to the legacy head.

---

## 7. Verified re-evaluation

**Not run. Blocked by your permission settings.**

- The shipped model can only be re-evaluated on held-out data using `output/cached_embeddings/center_3s/fold_ood.npz` or the RealWorld-Urdu audio. Both are read-blocked: the Bash attempt to list `cached_embeddings` was refused.
- Fold data is not held out for the shipped ridge, because it was trained on all folds.

**What I did instead (all read-only):**

- **Recomputed** macro-F1, accuracy and recall from the stored confusion matrices of 6 experiment JSONs. All match their stored values to 0.01 pp.
  - Verified MLP baseline: 71.64 / 72.01.
  - E3: 48.46.
  - E1: 72.74.
- **Recomputed** the Kaggle 5-fold means and standard deviations. They match the docs exactly.
- **Recomputed** OOD accuracy from the confusion matrix: (4 + 29) / 76 = 43.42%. It matches.
- **Hash-checked** the official ridge TFLite against the export folder. It matches.

**Which claims hold:**

| Claim | Status |
|---|---|
| Ridge 73.30% macro-F1 (CV estimate) | CONFIRMED from saved results; not independently re-run |
| E2 75.05% | CONFIRMED from saved results |
| 5% FAR → 42.87% Distress recall | CONFIRMED from saved results |
| OOD 43.42% | CONFIRMED |
| FP16 100% parity | CONFIRMED from saved results |
| "Fine-tuned FP16 parity 68%" | **NOT CONFIRMED.** Wrong file compared |
| "No custom recordings exist" | **NOT CONFIRMED.** 1,238 exist |
| "Held-out test score for the shipped model" | Does not exist |

**To run it yourself** (read-only, from the repo root):

```
py -3.12 shealert_audio_pipeline/evaluate_ood.py   # check its --help for the model/embedding args first
```

Or allow `Read(./shealert_audio_pipeline/output/cached_embeddings/**)` for an audit session, and I will re-score `verified_ridge_head.keras` on `center_3s/fold_ood.npz`, plus the FP16 TFLite on the same audio.

---

## 8. Hardware and tools (CONFIRMED)

- **Machine:** Intel Core i3-10110U, 7.8 GB RAM, Intel UHD graphics. **No CUDA GPU**: `nvidia-smi` is absent and TensorFlow lists 0 GPUs.
- **Python on PATH:** `python` = **3.15.2 with no packages** (no pytest, numpy, sklearn or TensorFlow). `py -3.13` is registered but its executable is missing.
- **Working environment:** `py -3.12` = 3.12.4 with TensorFlow 2.20.0, scikit-learn 1.7.1, numpy 2.2.6, pandas 2.3.3, librosa 0.11.0, soundfile 0.13.1, webrtcvad 2.0.10, pytest 8.4.1. `tensorflow_hub` is **not installed**; YAMNet loads from the local `models/yamnet_savedmodel`.
- **Tests:** `py -3.12 -m pytest -q -p no:cacheprovider` gives **82 passed, 0 failed, 12 warnings, 46.58 s**.
- **Warnings worth knowing:**
  - `tf.lite.Interpreter` is deprecated and "scheduled for deletion in TF 2.20". It still works in 2.20.0; the replacement is `ai_edge_litert`.
  - `pkg_resources` is deprecated (webrtcvad).
  - `aifc`/`audioop` are removed in Python 3.13+, so librosa's audioread fallback breaks on newer Python.
- **Failing tests:** none. Note that the tests check that the TFLite files exist and run; **no test checks that the handover folder contains the ridge model**, or that Kotlin thresholds match the calibration.

---

## 9. Ranked issues (most serious first)

| # | Issue | Evidence | Risk | Confidence |
|---|---|---|---|---|
| 1 | **Poor real-world performance, never measured live.** On real phone Urdu, Aggression is flagged as a threat only 27% of the time and Normal raises a threat 26% of the time; there is no live or continuous test | `verified_ridge/ood/ood_evaluation.txt` (A: [6,4,27], N: [9,1,29]); no stream data anywhere | The supervisor's main requirement fails; the demo may false-alarm or miss | High |
| 2 | **Handover ships the legacy, all-folds-trained model, and Kotlin thresholds are uncalibrated for ridge** | Handover hashes `127e33bf…`/`5d1b771d…` = legacy; ridge not in folder; `SheAlertAudioClassifier.kt` lines 35–38 and 105 vs `ridge_matched_far.json` thresholds 0.65/0.51/0.33 with T = 0.559 not baked into the TFLite (`export_verified_ridge_head.py` lines 68–75) | Wrong model or very high false-alarm rate on device | High |
| 3 | **No true held-out test for the shipped model** | `export_verified_ridge_head.py` lines 51–56 fit on all 21,889 | The supervisor asked for a held-out test; the current claim is CV only | High |
| 4 | **Train/deploy preprocessing mismatch** (whole-clip vs per-window normalisation; zero-padding of 70–81% of clips; noise reduction only in the Python cascade) | `cache_embeddings.py` lines 87–90 and 131–137; `cascade_engine.py` lines 112–118; Kotlin lines 77–88; durations from `training_manifest.csv` | Live scores differ from CV; padding may be a learned shortcut | High that the mismatch exists; medium on its size |
| 5 | **Custom dataset not in the pipeline; augmentation lacks clipping, dropout and levels; white noise only** | Grep finds no references; listing ops = wnoise/pitch/stretch/gain | Supervisor requirements unmet | High |
| 6 | **E3 is invalid as evidence against noise augmentation** (no clean originals; noise pool leaks val/test Normal clips), and a project rule now forbids retrying it | `run_e3_augmented.py` lines 61–62; `cache_augmented_embeddings.py` lines 34–40; `.claude/rules/audio-ml-protocol.md` | The right fix is blocked by a wrong conclusion | High |
| 7 | **Custom data: environment = speaker, 93.9% E01, many incomplete speakers** | Section 2.3 | Any custom test would mostly measure speaker/room, not threat | High |
| 8 | **Mislabelled parity claim (68%)** and an overwritten file name | `export_shealert_e2e.py` line 104; `verify_tflite_parity.py` lines 31–33; 7.20 vs 8.46 MB | Wrong statement in the viva | High |
| 9 | **Source imbalance**: SEMOUR+ is 47.7% with 24 actors; UrduSER has 1 actor in folds 2 and 3; URDU-master fold 0 has 4 clips | `verified_splits.csv` crosstab | CV numbers lean on scripted foreign-style acting; Urdu per-source numbers are unstable | High |
| 10 | **Inconsistent experiment logs** (E0 repeated with different results; E2 = E4) | `stage1_improvement_results.csv` | Negative-result claims are unreliable | Medium-high |
| 11 | **Stale docs** still cite superseded numbers (viva slides, master context, SRS) | Section 3.3 | Panel credibility | High |
| 12 | **Environment trap**: the default `python` has no packages, so `pytest` fails | Section 8 | Reproducibility | High |
| 13 | **k-of-n smoothing, per-hour FAR and Android latency/battery** never integrated or measured | grep; docs | Cannot claim real-time readiness | High |
| 14 | **Stage 2 trainer** builds on rejected fine-tuned weights, has no val/test split, and has never run on real data | `train_stage2_urdu.py` lines 54, 60 and 213–300 | If used as is, it would report training accuracy | High |
| 15 | **UrduSpeech speaker IDs** may be per-episode | Unverified | Possible hidden speaker leakage | Low-medium (unknown) |

---

## 10. Recommendation

### Fix first (before any new training)

1. **Freeze a real test set.** For the custom data, confirm (or create) a speaker-disjoint test split of about 15–20% of speakers, stratified by gender. Check whether the 16 un-augmented speakers already are it. Never augment it, and never use it for any decision. Report results on it once.
2. **Fix the handover.** Copy `shealert_verified_ridge_fp16.tflite` into `android_handover/models/` and mark the two legacy files as legacy. Then either bake the temperature (T = 0.559) and a validation-chosen threshold into the app, or ship the threshold table from `ridge_matched_far.json`. Remove the D+A ≥ 0.50 rule until it is calibrated.
3. **Match training to live preprocessing.** Normalise per 3 s window after cropping. For short clips, use real recorded room tone or loop padding rather than digital zeros (or drop clips shorter than about 1.5 s). Decide on noise reduction once, applied both in training and on the device, or in neither.

### Then (the right order)

4. **Write a custom-dataset loader** that feeds the existing pipeline. Group by speaker ID. Treat Distress, Aggression and Normal like the other sources. Cache embeddings for originals only.
5. **Build the supervisor's augmentation properly**, applied to training speakers only and keeping the originals:
   - real background noise from a pool split by recording, with separate train and test noise files;
   - clipping at several gain levels;
   - dropouts and gaps (missing audio);
   - an augmentation ratio parameter of 20%, 30% and 50%.
   Re-run ridge (and E2) on the frozen protocol for each level. This replaces the flawed E3, so update the rule in `audio-ml-protocol.md`.
6. **Run a live-recording check.** Record 30–60 minutes of continuous normal Urdu life (conversation, traffic, TV) plus scripted alarm phrases, on the target phone. Run the full cascade + ridge + k-of-n chain. Report Distress recall and **false alarms per hour**.
7. **Measure Android latency** on one physical phone.

### Can wait

- Multicrop E1 on the verified split.
- An E2 ensemble export.
- Doc clean-up beyond the viva slides.
- Motion fusion.
- Deleting the `scratch_*` and `output_backup_*` folders (archive them, do not delete them, until after submission).

### Decisions you need to make

1. **Access for audit and re-evaluation.** Do you want to temporarily allow reads of `audio data set fyp/custom dataset/dataset_fyp/*.csv`, `*.py`, `*.txt` and `output/cached_embeddings/center_3s/`? That would let me finish Sections 4.3, 5 and 7 exactly.
2. **The test set.** Is the custom held-out test set the 16 speakers without augmentation, or something else in `dataset_splits.csv`?
3. **Model for the demo.** Use ridge (deployable now) or E2 (+1.75 pp, but it needs an MLP head exported alongside).
4. **Operating point.** Which Normal false-alarm budget per hour is acceptable for the demo? This sets the threshold and the k-of-n window.
5. **Thin or incomplete speakers.** Exclude speakers with fewer than about 5 clips from the test set (for example M028's Normal class and the 14 Distress-only female speakers), or keep them in training only?
6. **Collection.** Should the next recording sessions target non-E01 environments, so that environment stops being the same as speaker?
