# SheAlert — Read-Only Code Review

**Date:** 2026-12-05
**Scope:** all code that produces or affects a reported result (groups A–G in the request).
**Method:** line-by-line reading, plus a few read-only pandas checks on the split CSVs and the experiment log. Nothing was modified, trained or regenerated. This file is the only file created.
**Relation to `AUDIT_REPORT.md`:** that report's findings are not repeated here. Section 2 lists **new** bugs. Section 2b confirms, corrects or challenges the audit's earlier claims with line evidence.

---

## Summary

**What the code gets right.**
- The current headline path (`head_experiments.py` and `evaluate_ridge_operating_points.py`) is leak-free:
  - the scaler is fitted on the training folds only;
  - alpha/C, early stopping, temperature and thresholds are all chosen on the validation fold;
  - the test fold is touched once.
- **73.30% (Ridge), 75.05% (E2) and 42.87% (recall at 5% FAR) are computed correctly from the code that produced them.**

**What is wrong.**
1. **The Android app will most likely crash on its first prediction.** The exported TFLite graph outputs shape `[3]`, but the Kotlin code reads the output into a `[1][3]` array.
2. **The Android Tier 2 gate is a different algorithm from the Python one.** Every simulator and test result for Tier 2 says nothing about the phone.
3. **Two older "negative" results are artefacts of bugs.**
   - **E5:** the sample weights average 0.006, so the network barely trained. The 46.23% does not show that source balancing hurts.
   - **E3:** the noise files were never resampled to 16 kHz.
4. **Step 1B was evaluated on differently scaled audio from what it was trained on**, and was given a short training budget. The 66.96% likely understates fine-tuning, although the decision to keep ridge is still reasonable.
5. **The legacy (Oct 2 / Oct 7) pipeline picked its checkpoints on the same fold it reported.** The 75.79–78.61% numbers and the legacy handover head are optimistic.
6. **E2's lead over Ridge at 5% FAR is overstated.** The comparison mixes two code paths: E2's 48.16% vs Ridge's 42.87% looks like +5.29, but the same code gives Ridge 43.54%, so the real gap is **+4.62**.

**Corrections to the audit.**
- **"E2 and E4 have identical numbers" is wrong.** Only their shared `baseline` variant matches, which is expected.
- **The contradictory E0 log rows are explained by the logger**, which never records which split or cache was used. They are not evidence of an unstable model.
- **YAMNet is loaded from the `kagglehub` cache, not from a local folder.**
- **The re-run command I suggested in the audit (§7) was wrong:** with default arguments it would evaluate the legacy model.

**Not reviewed.** The custom-data scripts (group F) are read-blocked by your `.claude/settings.json`; see Section 5.

---

## 1. Verdict per group

| Group | Verdict | One-line reason |
|---|---|---|
| A. Data and splits | **MINOR ISSUES** | No leakage. Issues: the quarantine also cleans the test folds (disclosure), one source's speaker grouping can't be verified, and read failures are silently skipped during de-duplication |
| B. Embeddings | **SERIOUS ISSUES** (E3 cache only) | `cache_augmented_embeddings.py` adds noise at the wrong sample rate and silently drops failures. The main `cache_embeddings.py` has only minor issues (cache key never checked, skipped clips not logged) |
| C. Heads and evaluation | **MINOR ISSUES** (current path) / **SERIOUS ISSUES** (legacy E-series) | Current path: two different 5%-FAR implementations, head choice made on test folds, "3 seeds" are no-ops for deterministic heads. Legacy: E5 weight bug, logger records no data identity, E3/E2–E5 use a weaker recipe than the E0 they are compared to |
| D. Fine-tuning | **SERIOUS ISSUES** | Legacy: checkpoint chosen on the reported fold. Kaggle Step 1B: train/eval normalisation mismatch, single seed, short budget |
| E. Export and deployment | **SERIOUS ISSUES** | Kotlin output shape mismatch (likely crash), and Kotlin Tier 2 ≠ Python Tier 2 |
| F. Custom data scripts | **NOT REVIEWED** | Read-blocked (Section 5) |
| G. Tests | **MINOR ISSUES** | All pass, but the behaviours that matter on the phone are untested (Section 2, issue 15) |

---

## 2. Ranked bugs and risks (new findings)

The confidence column means: **High** = seen directly in the code or data; **Medium** = strong inference; **Low** = plausible, not checkable here.

| # | Bug / risk | File:line | Why it matters | Reported numbers it could change | Confidence |
|---|---|---|---|---|---|
| 1 | **The Android classifier reads a `[1,3]` output from a model that outputs `[3]`** | `android_handover/kotlin/SheAlertAudioClassifier.kt:97-98` (`Array(1){FloatArray(3)}`) vs `export_end_to_end_tflite.py:45,56` (input signature `[48000]`, output `probs[0]` → shape `[3]`); `analysis/verify_verified_ridge_parity.py:28` uses the same `[48000]` signature; `tests/test_end_to_end_handover.py:20-21` asserts input `[48000]` and output `[3]` | The TFLite Java `Interpreter` refuses to copy a `[3]` tensor into a `[1,3]` array (`IllegalArgumentException`), so the first inference throws. The class's own docstring (lines 14–16) claims `[1,48000]` → `[1,3]`, which does not match the exported graph | No metric; it blocks every on-device result and any live check | **High** for the legacy handover model (a test asserts the shapes). **Medium-high** for the ridge `.tflite`: same export wrapper, but the file itself is read-blocked |
| 2 | **Kotlin Tier 2 is not the Python Tier 2** | Pitch: `AudioCascadeManager.kt:99-121` (50–600 Hz, raw unnormalised autocorrelation, maximum taken with no voicing check) vs `cascade/tier2_rules.py:126-151` (80–1200 Hz, normalised autocorrelation, local peak > 0.30 voicing). Comparison operators: Kotlin uses `>=` (lines 55–57), Python uses `>` (lines 167–169) | Raw autocorrelation summed over `windowLen - lag` terms is largest at the shortest lag. On broadband noise Kotlin therefore reports about 600 Hz, which passes the 300 Hz rule. Noise then needs only RMS or ZCR to reach the classifier. Every Python cascade test and simulator scenario describes a gate the phone does not run | Every cascade, simulator and false-alarm claim for Android | **High** that they differ; **medium** on how much more noise gets through |
| 3 | **E5 sample weights are not normalised (mean ≈ 0.006)** | `run_stage1_experiments_e2e5.py:107-110` (`len(sources) / count`, no rescale) | Keras multiplies the per-sample loss by the weight. With a mean weight of 0.00607 (I computed it on the fold-2/3/4 rotation: min 0.0014, max 0.0865), gradients shrink about 165×, while the L2 penalty is not weighted. In 12 epochs the network mostly learns the regulariser. `head_experiments.py:120` normalises correctly, which shows the authors knew to | **E5 46.23 / 46.25 / 42.99%** do not show that source balancing fails. The properly weighted R1/M1 (70.18 / 68.57) are the valid evidence | **High** |
| 4 | **E3 noise is never resampled to 16 kHz, and failures are silently skipped** | `cache_augmented_embeddings.py:57` (`sr` is read and ignored), `:70-71` (`except Exception: pass`) | ESC-50 is 44.1 kHz. Treated as 16 kHz, it plays about 2.8× slower and lower in pitch, so the "noise" is not real-world noise. Any file that fails to read is added with no noise and no log. This comes on top of the audit's E3 issues (no clean originals, val/test noise pool) | E3 48.46% | **High** |
| 5 | **The E2/E3/E4/E5 recipe is weaker than the E0 it is compared to** | `run_stage1_experiments_e2e5.py:47-55,112` and `run_e3_augmented.py:34-45,66-67` (LayerNorm, 12 epochs, patience 3) vs `run_stage1_improvement.py:60-68,115-123` (BatchNorm, 40 epochs, patience 8) | The baseline inside E2/E4 scores 65.45%, while E0 scores 71.60%. So "E2/E4 did not beat baseline" holds only against 65.45%, and E3's 48.46% should be compared with 65.45%, not 71.60%. Also, the `distress_weight` variant (lines 103–106) sets every weight to 1.0, so it is a no-op | E2/E4/E5/E3 conclusions in `WORK_LOG.md` and the status docs | **High** |
| 6 | **The experiment logger never records which data it used** | `run_stage1_improvement.py:212` logs only `window_mode`, `epochs`, `nested_cv` and `distress_weight`. Splits file, audit CSV and cache directory are not logged. Every run appends to the same CSV (`experiment_logging.py:23-35`), while the JSON is overwritten (`run_stage1_improvement.py:210`) | Runs on the old 22,291 split, the de-duplicated split and the verified split look like the same configuration. That is why the CSV shows 71.60 / 64.41 / 64.41 / 71.60 for "the same" E0. Nothing can be traced back from the log | Any claim built from `stage1_improvement_results.csv` | **High** that data identity is missing; **medium** that this explains the specific rows |
| 7 | **Two different 5%-FAR implementations give different numbers for Ridge** | `evaluate_ridge_operating_points.py:192-205,251` (alpha fixed at 1.0; threshold scanned over unique values) gives **42.87%**. `head_experiments.py:82-100,460-467,495-499` (alpha chosen on validation; cumulative-sum threshold) gives **43.54%** (`results_table.csv`, R0) | The docs quote Ridge 42.87% next to E2 48.16%, which comes from `head_experiments.py`. Like-for-like, E2's gain is **+4.62**, not +5.29. Also, `head_experiments.threshold_at_far` cuts inside tied scores, so the validation FAR can slightly exceed the target | Ridge 5%-FAR figure; the E2 vs Ridge gap | **High** |
| 8 | **The head was chosen on the test folds (winner's curse)** | `head_experiments.py` compares R0, R1, L1, M0, M1, E1, E2 and E3 on the same 5 outer test folds; E2 was then named the "best offline head" | Picking the best of 8 on the folds you report adds an optimistic bias. There is no inner validation step for the choice of head | E2 75.05% and its +1.75 lead over Ridge (likely a little smaller in truth) | **Medium** |
| 9 | **The "15 runs" for Ridge, L1 and LDA are 5 distinct runs repeated 3×** | `head_experiments.py:438-467` (RidgeClassifier ignores the seed; L1 uses lbfgs, which is deterministic); `run_verified_head_variants.py:79-105` | The ± std and "15 fold-seed runs" overstate how much evidence there is. Inside E2, only the MLP half varies with the seed. The pooled F1 is unchanged, because each prediction appears three times | Reported std for R0/L1/LDA | **High** (wording issue, not a metric error) |
| 10 | **Kaggle Step 1B trains on per-window normalised audio but is evaluated on whole-clip normalised audio** | `kaggle_step1b_retry/build_notebook.py:507-510` (train: peak normalisation after crop, gain and noise) vs `:452-463` (val/test/OOD: centre crop, no re-normalisation) | Every training window has a peak of exactly 1.0, while evaluation windows have a peak of 1.0 or less, often much less for long clips. Early stopping (`:857-866`), temperature and the reported 66.96% all use the distribution it never trained on. Ridge has no such mismatch. Also: a single seed (`:53`), 4 head epochs plus at most 10 fine-tune epochs (`:645-648`), and the frozen-MLP baseline uses class weights 1.0 (`:423`) vs 1.2 for M0 (`head_experiments.py:732`) | 66.96 ± 2.56%: likely understated. The 6.3-point gap to Ridge probably still holds, but "fine-tuning does not help" is not shown | **High** that the mismatch exists; **medium** on its size |
| 11 | **The legacy pipeline reports the same fold it used for early stopping and checkpoint choice** | `train_stage1.py:166-192` (early stopping and LR schedule on `val_fold`), `:195-198` (metrics on the same fold), `:338-339` (saves the best-scoring fold's model as `stage1_head_best.keras`). `train_stage1_e2e.py:607-633` chooses and evaluates on the same fold; `:434` starts from that head | Two-way CV with no separate test fold: every Oct 2 / Oct 7 number is optimistic, and the legacy handover head was chosen on its evaluation fold. This adds to the audit's "trained on all folds" finding | 75.79–78.61% (Oct 2), 44.67 / 46.72% (Oct 7) | **High** |
| 12 | **The quarantine also cleans the test folds** | `audit_label_assignments.py:65-74` (340 UrduSpeech rows excluded); applied to test as well as train at `head_experiments.py:224` and `run_verified_head_variants.py:28` | 252 of the 340 are Distress clips whose labels are ambiguous, which are probably hard cases. Removing them from the test set flatters Distress recall. It is legitimate if labelled "verified subset", but 73.30% is not comparable with the earlier 22,229-row numbers | 73.30% and all `stage1_verified` numbers (direction: optimistic) | **Medium** |
| 13 | **The OOD 43.42% can't be traced to an input file, and the defaults point to the legacy model** | `evaluate_ood.py:26,32` (defaults: `stage1_head_best.keras` and the full-clip `cached_embeddings/fold_ood.npz`); the report (`ood_evaluation.txt`) does not record which `.npz` was used | If the ridge was scored on full-clip embeddings, the result is for the wrong features. The same 43.42% also appears in `results_table.csv`, but there it is the average of 15 fold models (`head_experiments.py:513`), not the shipped model. With only 76 clips, the 95% interval is about **±11 points** | 43.42% | **Medium** |
| 14 | **The embedding cache is never checked for freshness, and failures are invisible** | `cache_embeddings.py:195-203` writes a `cache_config` hash that no script reads; `:218-220` silently reuses an existing `.npz`; `:161-164` swallows errors and skips the clip, logging to the console only. Only `head_experiments.py:217-222,242-243` checks that the `.npz` matches the split; `export_verified_ridge_head.py`, `run_verified_head_variants.py` and `evaluate_ridge_operating_points.py` do not | A stale or partial cache would go unnoticed by the export and FAR scripts. Today it is consistent, because R0 reproduced 0.73298 under `head_experiments`' asserts | Future reruns, not current numbers | **High** that the risk exists; **low** that it affects current numbers |
| 15 | **The important behaviours are not tested** | `tests/` | Nothing tests: the Kotlin output shape or Kotlin Tier 2; the ridge-to-Dense folding (`export_verified_ridge_head.py:61-66`) against `decision_function`; that training and live preprocessing match; that sample weights are normalised; that noise is resampled; that the two FAR implementations agree. `test_threshold_uses_validation_probs_only` (`test_stage1_improvement.py:34-38`) only checks 0 ≤ t ≤ 1. `test_handover_e2e_model_exists_and_runs` asserts that the **legacy** model exists. `test_no_custom_dataset_path_is_used_in_stage1_code` (`:73-88`) forbids Stage 2 terms in Stage 1 files and will need changing once the custom data is connected | Risk of silent regressions | **High** |
| 16 | **E1 multicrop uses 5-crop aggregation at test time, and short clips get 5 identical crops** | `run_e1_multicrop.py:75-85`; `cache_multicrop_embeddings.py:33-35` (clips ≤ 3 s give 5 copies of the same window) | E1 aggregates 5 random windows per test clip, which the phone (one centre window) never does. Its 72.74% is not comparable with the centre-crop numbers. It also ran on the old split and with no quarantine filter | E1 72.74% | **High** |
| 17 | **The false-alarm rate used to choose the threshold is not the one reported** | `experiment_protocol.py:71-73` (FAR over all non-Distress, Aggression included) vs `:100-105` (Normal-only FAR reported) | E0's alert threshold was tuned for one FAR definition and reported with another | E0 "88.1% Distress recall at 43.4% Normal FAR" | **High** (small effect) |
| 18 | **URDU-Dataset-master speaker grouping can't be verified** | `utils.py:122-127` treats `SM5`/`SF9` as the speaker; `verified_splits.csv` shows 9 groups, with SM5 holding 72 of the 200 clips | If `SM#` is a session code rather than a person, the same speaker could sit in two folds | URDU-master per-source numbers only (200 clips) | **Low** |
| 19 | **Read failures during de-duplication are silently kept** | `consolidate.py:115-118` and `:146-150` (`except Exception`) | A file that fails to hash is never de-duplicated, and no count is reported | None at present (integrity audit found 0 content duplicates) | **Low** |

### 2b. The audit's earlier claims, re-checked against the code

| Audit claim | Verdict | Line evidence |
|---|---|---|
| The shipped ridge is fitted on all 21,889 clips | **CONFIRMED** | `export_verified_ridge_head.py:54-58` |
| No temperature in the TFLite | **CONFIRMED** | `export_verified_ridge_head.py:68-76` (plain softmax; T is never used). Note for the fix: because the output is `softmax(scores)`, the app can apply T itself as `softmax(log(p)/T)`, which is exactly `softmax(scores/T)`, with no re-export needed |
| Whole-clip peak normalisation before the centre crop | **CONFIRMED**, with corrected lines | `cache_embeddings.py:84-93` (pad to 1 s, then normalise) and `:134-140` (crop or zero-pad to 3 s). The audit cited 87–90 and 131–137 |
| E3: no clean originals; val/test noise pool | **CONFIRMED** | `run_e3_augmented.py:61-62`; `cache_augmented_embeddings.py:34-40`. Plus the new issues 4 and 5 |
| Kotlin thresholds 0.20–0.45 and the D+A ≥ 0.50 rule | **CONFIRMED** | `SheAlertAudioClassifier.kt:35-38,104-105` |
| Scaler, alpha, temperature and thresholds fitted on train/val only | **CONFIRMED** | `head_experiments.py:452-456,460-467,483-505`; `evaluate_ridge_operating_points.py:246-263,287` |
| The 68% "fine-tuned parity" compared the wrong file | **CONFIRMED** (not re-derived further) | As in the audit |
| "E2 and E4 log identical F1 values (likely a logging bug)" | **NOT CONFIRMED — the audit was wrong** | The log has E2 baseline / drop / relabel = [65.45, 67.32, 67.30] / [66.51, 67.26, 65.64] / [66.74, 66.81, 66.30] and E4 baseline / focal / weight-decay = [65.45, 67.32, 67.30] / [64.80, 65.54, 64.53] / [63.82, 65.61, 65.70]. Only the `baseline` variant repeats, because it is the same configuration with the same seeds (`run_stage1_experiments_e2e5.py:147,154`). Expected, not a bug |
| "E0 logged three different results for the same config" | **EXPLAINED** | Issue 6: the logger does not record data identity. This is not evidence that the model is unstable |
| "YAMNet loads from local `models/yamnet_savedmodel`" | **NOT CONFIRMED** | Every caller uses `load_yamnet_backbone()` with no path (`cache_embeddings.py:209`, `export_end_to_end_tflite.py:153`, …), so `models/yamnet_classifier.py:31` loads `kagglehub.model_download("google/yamnet/tensorFlow2/yamnet")` with no version pin. The risk is low (YAMNet has one version), but a fresh machine needs network access |
| Audit §7 suggested re-running `py -3.12 shealert_audio_pipeline/evaluate_ood.py` | **CORRECTION** | With default arguments this scores the legacy head on full-clip embeddings (`evaluate_ood.py:26,32`). The correct form is `--model-path stage1_verification/verified_ridge/verified_ridge_head.keras --ood-file output/cached_embeddings/center_3s/fold_ood.npz --output-dir <new folder>` |

---

## 3. Headline numbers: which code produced them, and does the code support them?

| Number we quote | Code path | Supported? | Caveats a panel could raise |
|---|---|---|---|
| **73.30% Ridge macro-F1** | `head_experiments.py:438-531` (R0; the run halts if the result is not 0.73298, line 526) and `run_verified_head_variants.py:78-135` | **Yes, as computed** | A cross-validation estimate of the method, not a score for the shipped file (audit). Measured on the quarantine-cleaned test folds (issue 12). The "3 seeds" are identical runs (issue 9) |
| **75.05% E2 macro-F1** | `head_experiments.py:1036-1103` (argmax of the averaged temperature-scaled R0 and M0 probabilities) | **Yes, as computed** | Chosen as best among 8 heads on the same test folds (issue 8). Not deployable as a single TFLite today |
| **66.96% Step 1B (Kaggle)** | `kaggle_step1b_retry/build_notebook.py` `run_fold` (`:686-924`); means recomputed from `result_kaggle/comparison_summary.csv` | **Computed correctly; the comparison is not clean** | Train/eval normalisation mismatch, a single seed and a short budget (issue 10). I reviewed the generator, not the `.ipynb` that actually ran (Section 5). "KEEP RIDGE" is still a sound decision; "fine-tuning cannot help" is not established |
| **43.42% OOD accuracy** | Shipped model: `evaluate_ood.py` run with non-default arguments (not recorded). Fold-model average: `head_experiments.py:513` | **Partly**: the arithmetic is correct ((4 + 29) / 76) | Which `.npz` was used is unknown (issue 13). Two different models both give 43.42% (with different Aggression recall: 10.81% vs 5.41%). 76 clips, ±11-point interval, no Distress clips |
| **42.87% Distress recall at 5% FAR** | `evaluate_ridge_operating_points.py:235-325` (mean of 15 per-fold recalls; temperature and threshold fitted on validation) | **Yes, as computed** | It is a mean of fold recalls, not pooled. Alpha is fixed at 1.0. The same model scores 43.54% in `head_experiments.py`, so compare E2's 48.16% with 43.54% (issue 7) |

---

## 4. Reruns needed, and what to change first

### Change first (no training needed)

1. **Fix the Android inference contract (issue 1).**
   - Read the output as `FloatArray(3)`, or re-export with `[1,48000]` → `[1,3]`.
   - Add a Kotlin or instrumented test that loads the actual asset.
   - Do this together with the audit's handover fix: ship the ridge, apply T = 0.559 as `softmax(log p / T)`, and use the validation-fitted threshold.
2. **Make Kotlin Tier 2 identical to `cascade/tier2_rules.py` (issue 2).** Then check both on the same WAVs with a parity script.
3. **Record data identity in every result file (issues 6 and 13).**
   - Add the splits-file SHA, the audit-CSV SHA, the cache directory and the `cache_config` hash to the logger config, `ood_evaluation.txt` and `verified_ridge_summary.json`.
   - Make the cache readers refuse a `.npz` whose `cache_config` hash doesn't match (issue 14).
4. **Use one `threshold_at_far` and one `fit_temperature` (issue 7).** Move them into `experiment_protocol.py`, import them everywhere, and report Ridge and E2 at 5% FAR from the same run.

### Reruns

| Rerun | Needed? | What to change | Cost |
|---|---|---|---|
| R0 / E2 / matched FAR | **No**: the numbers are correct as computed | Optionally re-report the 5%-FAR row for both from `head_experiments.py` after fix 4 | Minutes (CPU) |
| OOD for the shipped ridge | **Yes, cheap** | Explicit `--model-path` / `--ood-file center_3s` (see 2b), and record the arguments in the output | Seconds |
| E5 source balancing | **Rerun or withdraw the claim** | Normalise the weights to mean 1 (as `head_experiments.py:120` does), or just cite R1/M1 instead | Minutes |
| E3 noise augmentation | **Yes, redesigned** (as the audit recommends) | Resample the noise to 16 kHz, keep clean originals, use a training-fold-only noise pool, use the same recipe as the baseline, and log failures | CPU hours (embedding re-cache) |
| E2/E4 label cleaning and loss variants | Only if cited | Re-run with the E0/M0 recipe so the baseline is 71.6%, not 65.45% | CPU, about 1 h |
| Step 1B | **Only if you want to claim fine-tuning does not help** | Normalise eval windows the same way as training (or drop the final peak normalisation in training); use ≥ 2 seeds | Kaggle GPU |
| E1 multicrop | Optional | Evaluate on a single centre window to match deployment; use the verified split | CPU hours |

**Recommended order:** fixes 1 and 2 (the device) → fix 3 (traceability) → OOD rerun → fix 4 → then the augmentation work from the audit's Section 10.

---

## 5. Files I could not read, or reviewed only lightly

**Blocked by `.claude/settings.json` deny rules. I did not work around them.**
- `audio data set fyp/custom dataset/dataset_fyp/augment_audio.py`, `verify_augmentation.py` and the CSVs (group F): deny rule `audio data set fyp/**`. **To review group F, allow `Read(./audio data set fyp/custom dataset/dataset_fyp/*.py)` for one session.**
- Every `*.tflite`, `*.npz` and `*.keras` file, so the TFLite tensor shapes in issue 1 are inferred from the export code and the test rather than read from the file.
- `result_kaggle/checkpoint_fold*/` (weights).

**Read only partly:**
- `kaggle_step1b_retry/step1b_retry.ipynb`: I reviewed `build_notebook.py`, which generates it. If the notebook was edited after generation, what actually ran on Kaggle could differ.
- `result_kaggle/run.log`: not read.

**Lightly reviewed** (skimmed, or checked only for the questions in the request; no full line-by-line pass):
- `train_stage2_urdu.py`, `stage2_ingest_and_qc.py`: covered by the audit; not re-read.
- `cascade/cascade_engine.py`, `tier1_vad.py`, `noise_reduction.py`, `mic_monitor.py`, `fusion/late_fusion.py`, `simulate_pipeline.py`, `evaluate_ood_e2e.py`.
- `export_tflite.py`, `export_shealert_e2e.py`, `analysis/verify_stage1.py`, `verify_tflite.py`, `verify_variants_fixed.py`.
- `audit_dataset_integrity.py`; `loaders/*.py` (class mappings checked through `config.py` and `audit_label_assignments.py` instead).
- `kaggle_step1b_retry/export_dataset.py` (preprocessing only: it matches `cache_embeddings.py` apart from 16-bit PCM rounding), `verify_export.py`, `dry_run_cpu.py`.
- `EmergencyConfirmationManager.kt`, `SosPayloadBuilder.kt`, and the internals of `LateFusionEngine.kt`.
