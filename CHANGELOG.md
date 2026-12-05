# CHANGELOG

Every change lists why (evidence) and its before/after numbers. Reported public CV numbers
(73.30 % Ridge, 75.05 % E2, 42.87 % recall at 5 % FAR) are unchanged by everything below.

## 2026-12-05: Phases 0–3 and code for 4–5 (custom Urdu data, review fixes)

### Fixes that change no reported number

| # | Change | Why (evidence) | Before → after |
|---|---|---|---|
| 1 | `experiment_protocol.py` now holds the only `softmax`, `fit_temperature`, `apply_temperature`, `threshold_at_far`, `alert_metrics_at_threshold`. `head_experiments.py` and `evaluate_ridge_operating_points.py` import them. `calibration_and_smoothing.fit_temperature` delegates to them. | CODE_REVIEW issue 7: three copies existed. The sort-based copy could exceed the FAR target when scores tie. The shared one evaluates the real `>=` rule at every candidate, vectorised. | Re-reported from the saved calibrated probabilities with ONE code path (`analysis/rereport_matched_far.py`). At 5 % FAR: **R0 43.54 %, E2 48.16 %, E2 − R0 = +4.62 points**, positive in 5/5 folds (+2.28 to +6.46). Identical to the published table, so the old sort-based function gave no different result on these continuous scores. **Correction to CODE_REVIEW issue 7:** the 42.87 vs 43.54 gap comes from two different Ridge models (alpha fixed at 1.0 vs alpha chosen from a grid), not from the threshold code. |
| 2 | `provenance.py` (new). Every new result file gets `run_identity`: split SHA, audit SHA, cache dir, cache_config hash, seeds, versions. `load_cached_npz` refuses an `.npz` whose embedded hash differs, or whose SHA-256 differs from `output/cache_registry.json` (the official `center_3s` caches are pinned, not modified). Wired into `head_experiments`, `evaluate_ridge_operating_points`, `train_stage1.load_fold_data` and `evaluate_ood`. | CODE_REVIEW issues 6 and 14. | Official caches verified against the pinned SHA-256 at every load. |
| 3 | `evaluate_ood.py` defaults now point to the shipped Ridge head and the `center_3s` OOD cache. It writes `ood_evaluation.json` with all arguments, the model and data SHA-256, and the confusion matrix. | CODE_REVIEW issue 13: the defaults pointed at the legacy model. | **43.42 %** reproduced exactly (`output/phase0_ood_rescore/`). New detail: 15 of 76 OOD clips (none of them Distress) are predicted Distress, including 9 of 39 Normal clips. |
| 4 | Android `SheAlertAudioClassifier.kt`: the output is read through a flat buffer sized from `getOutputTensor(0)`. | CODE_REVIEW issue 1, confirmed on the real file: `shealert_verified_ridge_fp16.tflite` has input `[48000]` and output `[3]`. The old `Array(1){FloatArray(3)}` ([1,3]) would throw. | Untested on a phone (no device or JVM here). |
| 5 | Android `AudioCascadeManager.kt`: Tier 2 is a line-for-line port of `cascade/tier2_rules.py`:<br>• 80–1200 Hz;<br>• highest-energy 1024-sample frame with Hann window and normalised autocorrelation;<br>• voicing peak above 0.30;<br>• ZCR / (2(N−1));<br>• strict `>`. | CODE_REVIEW issue 2. | Parity on 360 real windows (`analysis/tier2_kotlin_parity.py`): **new Kotlin 100 % decision agreement, 0.0 feature difference**; old Kotlin 92.78 %. Old Kotlin passed 18.3 % of noise windows vs 10.0 % in Python. The transcription is checked; the compiled app is not. |
| 6 | `run_stage1_experiments_e2e5.py`: `source_balanced_weights` rescales to mean 1. | CODE_REVIEW issue 3: the old mean weight was 0.006. | Old E5 (46.2 %) stays **invalid**; not rerun. |
| 7 | `cache_augmented_embeddings.py`: noise is loaded at 16 kHz through the shared loader. Failures are logged to `<fold>_noise_failures.txt` instead of `except: pass`. | CODE_REVIEW issue 4. | Old E3 (48.46 %) stays **invalid**; not rerun. Augmentation v2 replaces it. |
| 8 | `export_verified_ridge_head.py`: folding factored into `fold_scaler_ridge()`. | Needed for the folding test; behaviour unchanged. | The test shows folded logits equal `decision_function` (< 1e-3 in float32). |

### New: custom-data pipeline (`shealert_audio_pipeline/custom/`)

- **`custom_data.py`.** Loader with speaker groups. The frozen test fold 0 is pinned by:
  - `dataset_splits.csv` SHA `cd7d12c8…`;
  - manifest SHA `42a34864…`;
  - an audio-set digest `e617808e…`;
  - the 14 test speakers.

  It has 4 speaker-disjoint rotations over folds 1–4 and `assert_no_test_leak`.
- **`preprocessing.py`.** The ONE shared contract: centre 3 s, a pad policy, then per-window peak normalisation (the phone rule).
  - Phase 0, measured on folds 1–4: per-window vs whole-clip normalisation changes 0.6 % of predictions (mean cosine 0.998). The phone rule therefore costs nothing.
  - Padding changes embeddings a lot (cosine 0.74–0.76), so the pad policy is chosen on validation.
- **`noise_pool.py`.** ESC-50 and UrbanSound8K noise, resampled to 16 kHz and split by file into train 470, val 94 and test 94 files across 47 categories, with 0 load failures.
  - Vocal and threat sounds are excluded.
  - Val and test noise never appears in public training data.
- **`augment_v2.py`.** Real noise at 0–20 dB SNR against active speech, reverb, 300–3400 Hz band-limit, clipping and dropped segments. Pitch and stretch are optional.
  - Gain is excluded because it is a no-op under per-window normalisation.
  - Levels 0/20/30/50/100 % are nested, with one copy per dev clip.
  - Noisy moderate and hard sets are built for validation (val noise) and test (test noise).
- **`extract.py`.** Resumable chunked YAMNet extraction into a NEW folder. Every file has an embedded cache_config hash, and skipped items are logged. Local timing: 20.8 ms median per 3 s window (host CPU, not phone).
- **`heads.py`.**
  - `FastRidgePath`: equals sklearn `RidgeClassifier` to 1e-15. It reproduces public R0 at **73.31 %** vs the official 73.30 %, and is **7.4× faster** than sklearn per rotation (4.5 s vs 33.3 s for 3 alphas).
  - Logistic regression.
  - The M0 MLP recipe.
- **`experiments.py`.** The Phase 4 grid, selected on validation only.
  - The selection score is declared up front, with a simplicity rule (speaker-bootstrap CI).
  - The frozen test is scored once per final candidate: clean, noisy moderate, noisy hard, and RealWorld-Urdu.
  - Results come with speaker-bootstrap CIs and paired differences against the public-only model.
- **`stream_sim.py`.** Phase 5.1 simulated streams.
  - Same Tier 1/2 logic as the phone, with k-of-n smoothing.
  - The operating point is fitted on validation streams with a model that never saw those speakers, against a budget of at most 1 FA per hour.
  - Results report FA/hour with a Poisson CI. YAMNet runs once per window (gates and hops are derived by masking).
- **`rerecord_score.py`.** Phase 5.2 playlist plus scoring of the "re-recorded test". **`background_class.py`**: the Phase 5.4 4-class experiment.
- **`verify_augmentation_v2.py`.** Checks speaker leakage, per-level counts, class balance, noise separation and the absence of test speakers. The original `verify_augmentation.py` sits inside `audio data set fyp/`, which CLAUDE.md forbids altering, so it is left untouched.

### Tests

`tests/test_custom_pipeline.py` adds 28 tests:
- frozen-test identity and leak guards;
- nested levels;
- noise resampled to 16 kHz (new and legacy E3 loader);
- noise-pool separation;
- E5 weights at mean 1;
- fast Ridge equal to sklearn;
- Ridge-to-Dense folding;
- exactness of `threshold_at_far` under ties;
- the preprocessing contract and Kotlin-rule parity;
- real TFLite asset I/O shapes;
- Kotlin flat output buffer;
- Kotlin Tier 2 parity;
- the cache hash refusal and the pinned registry;
- stream k-of-n alerting, refractory, event scoring and the Poisson CI;
- the Kaggle package lists every module of the `cascade`, `custom` and `models` folders;
- hard negatives: window level and determinism, Normal label with real-sample weights unchanged, window content labelling.

No existing test was weakened or deleted.

### Local dry-run fixes (2 dry-run speakers per fold; no reported number)

End-to-end CPU dry runs of `experiments.py --quick`, `stream_sim.py`, `background_class.py` and `rerecord_score.py --make-playlist` found and fixed:

- `final_test` now keeps only fold 0 from the clean bank. Before, the leak guard (correctly) stopped the run, because the clean bank holds every fold.
- Best-config selection reads `grid["head"]` (the column), not `grid.head` (the pandas method). Selection uses only the rows of the chosen pad.
- RealWorld-Urdu bootstrap CIs cluster on filename (that set has no speaker ids).
- Logistic regression: one warm-started fit per rotation along the C grid, about 1.9× faster.
- The public+custom MLP runs only at level 0 and at the best Ridge level; the custom-only MLP runs at every level. This keeps notebook 02 inside a Kaggle session.
- Saved MLP and logistic-regression heads now include their scaler, so the re-record scorer can load any head type.
- New `--heads` option for quick checks (default: all three heads).
- The stream simulator runs YAMNet once per window; hop and Tier 2 variants are derived by masking.

Dry-run numbers come from a 2-speaker-per-fold subset and 1–2 minute streams. They only prove the code runs; they are **not results**.

### Kaggle notebook 03 failed on first run: missing package files (fixed)

- Notebook 03 stopped with `No module named 'cascade.noise_reduction'`. `cascade/__init__.py` imports five modules, but `build_package.py` shipped only two. The local dry run passed because the full repo was on the path.
- Fix: `noise_reduction.py`, `mic_monitor.py` and `cascade_engine.py` were added to the package; all 23 package modules now import from the package alone, and `stream_sim.py` runs from the package copy. A test now fails if any module in `cascade/`, `custom/` or `models/` is not shipped.
- Notebooks 01 and 02 ran on the earlier package. They do not import the added files, and their code is unchanged, so their results stand.

## 2026-12-05: Kaggle results (notebooks 01-03) and the hard-negative experiment

Environment: Kaggle, Python 3.13.16, TensorFlow 2.21.0, numpy 2.1.3, scikit-learn 1.6.1. Splits SHA `cd7d12c8…`, cache hash `fd02244f15ca`. Reference: public Ridge R0 = **73.31 %** (official 73.30).

### Phase 4 (notebook 02): frozen custom test, scored once; Macro-F1 with 95 % speaker-bootstrap CI

| Model | Clean | Noisy moderate | Noisy hard | RealWorld-Urdu |
|---|---|---|---|---|
| Public only (Ridge) | 43.4 [39.8, 47.3] | 36.0 [28.6, 43.0] | 33.4 [27.9, 37.5] | 25.6 [19.2, 32.6] |
| Custom only (Ridge, alpha 1000, balanced, 100 % aug) | 63.1 [55.9, 69.8] | 58.6 [50.8, 65.5] | 50.2 [43.4, 56.2] | 37.5 [29.4, 44.9] |
| Public + custom (3-seed MLP, 50 % aug, weight 20) | 60.4 [52.0, 68.3] | 50.8 [43.6, 57.2] | 44.4 [38.6, 48.9] | 34.6 [26.4, 41.5] |

- Custom only vs public + custom: **no clear difference** (CIs overlap). Custom only is chosen by the simplicity rule: 6,147 parameters and 12 KB FP16, vs 542,467 and 1,060 KB.
- Augmentation v2 raises validation noisy-set scores by about 2-5 points (CI above 0 from 20 % up). Clean validation is unchanged.
- Pad selection on validation: zero 52.4, native 51.7, noise 49.3. The zero-vs-native gap is within noise.

### Phase 5 (notebook 03): simulated streams, a failure

- Distress event recall was **0 %** in every Tier-2-off setting. The fitted validation threshold was about 0.998 with 0 % validation recall, so the "0 false alarms per hour" values are a model that never fires. They are **not** a false-alarm result.
- Cause, diagnosed locally on validation-style streams: noise-only windows get a **higher** p(Distress) than real Distress windows (median about 0.75 vs 0.6). A stream window is peak-normalised, and the head never saw a noise-only window in training.
- Tier 2 passes 0.4-2.5 % of windows and does not fix it: at best 4.8 % recall, with 4-12 FA/h.
- The 4th Background class did not fix it either (validation recall 0). The shipped label set is unchanged.
- Gap fixed: `stream_results.json` now carries an identity block (it had none in the notebook 03 run).

### New: `custom/hard_negatives.py` (notebook 04)

- Noise-only windows from the **train** noise pool are labelled Normal (the 3-class set is unchanged) and added at amounts 0/250/750/1500/3000.
- The amount is chosen on validation streams, with a clip-F1 guard. The frozen test streams are identical to notebook 03's, and are scored once for amount 0 and for the chosen amount.
- Reports the window-level separation AUC between Distress and noise-only windows.
- Local dry run (2 speakers, 40 negatives, a plumbing check, **not a result**): AUC 0.21 -> 0.74.

### Notebook 04, first run: hard negatives fix the noise confusion but not stream recall

Kaggle run: splits SHA `cd7d12c8…`, cache `fd02244f15ca`, webrtcvad Tier 1, Tier 2 off, temperature 1.0. Validation streams: 2 h. Test streams: identical to notebook 03.

| Noise-only windows added (label Normal) | 0 | 250 | 750 | 1500 | 3000 |
|---|---|---|---|---|---|
| Val clip macro-F1, clean | 65.5 | 61.9 | 61.7 | 60.2 | 60.5 |
| Val clip macro-F1, hard noise | 51.5 | 43.7 | 40.7 | 39.6 | 35.3 |
| Median p(Distress): noise-only windows | 0.58 | 0.18 | 0.14 | 0.13 | 0.12 |
| Median p(Distress): real Distress windows | 0.46 | 0.29 | 0.26 | 0.25 | 0.23 |
| AUC, Distress vs noise windows (0.5 = chance) | **0.36** | 0.70 | 0.76 | 0.79 | **0.81** |
| Val Distress event recall at <= 1 FA/h (hop 0.5) | 0.0 | 2.4 | 3.5 | 3.5 | 2.4 |

- The noise confusion is fixed: AUC 0.36 -> 0.81.
- Clip accuracy drops (clean -3.6 to -5.3 points; hard noise -8 to -16). Stream recall at <= 1 FA/h stays at about 3 %.
- The clip-F1 guard (max drop 1.5) left only amount 0 eligible, so the test streams were scored for amount 0 only: 0 % recall, as in notebook 03.
- Conclusion: hard negatives are **not** shipped.

### Notebook 04 v2: instrumented rerun

- Per-window probabilities and window content are saved for every amount (`window_scores_{val,test}_n*.csv.gz`) together with the stream events, so any alert rule can be re-scored offline without Kaggle.
- The full recall-vs-false-alarm curve is reported at budgets 0.5 / 1 / 2 / 5 / 10 / 30 FA per hour (declared in advance; all reported).
- Every amount is scored on test and all are reported; nothing is picked from test.
- Streams are longer for tighter CIs: validation 4 h, test 2.7 h. Amount 0 is re-scored in the same run as the paired reference.

### Notebook 04 v2 results (`kaggle_custom/results_hardneg_latest`)

Same identity as above. Validation streams: 4 h. Test streams: 2.7 h, 72 Distress events. The test was scored for every amount and all are reported; nothing was chosen from test. Chosen on validation: 0 negatives (the clip-F1 guard).

Test, Distress event recall at the validation-fitted operating point (test FA/hour with 95 % CI):

| Budget (FA/h) | 0 negatives | 250 | 750 | 1500 | 3000 |
|---|---|---|---|---|---|
| 1 | 0.0 % (0.0) | 2.8 % (1.1) | 0.0 % (0.0) | 1.4 % (0.4) | 1.4 % (0.4) |
| 5 | 0.0 % (0.0) | 6.9 % (5.3) | 8.3 % (1.5 [0.4, 3.8]) | 2.8 % (0.8) | 1.4 % (0.4) |
| 10 | 0.0 % (0.0) | 15.3 % (9.8) | 15.3 % (3.0 [1.3, 5.9]) | 11.1 % (4.1) | 11.1 % (3.4) |
| 30 | 4.2 % (24.0) | 38.9 % (25.9) | 36.1 % (22.9) | 37.5 % (18.4) | 31.9 % (28.1) |

Offline diagnosis from the saved window scores (validation, Tier-1 windows):

- Without negatives, 194 of the 200 highest-scoring non-Distress windows are noise-only. With 750 negatives they are mostly Normal speech (102) and noise (68), plus Aggression (30). The noise confusion is fixed; speech-vs-speech confusion remains.
- Distress windows in streams score low (median p(D) 0.27 with 750 negatives). Only 20.5 % of Distress events have a window above the 99th percentile of non-Distress windows. Tier 1 is not the cause: it passes 97-98 % of Distress windows and blocks 1 of 156 events entirely.
- This is not mainly a low-SNR effect: at the quiet -45 dBFS bed, events beating that percentile reach 22.5 %, against 13.2 % at -30 dBFS.
- Conclusion: a 3 s centred-clip classifier at about 63 % clip macro-F1 cannot reach the per-window false-positive rate (about 1 in 10,000 windows) that <= 1 FA/h requires. Nothing is shipped from this experiment.

### New: experiment 2, stream-style training (`custom/stream_training.py`, notebook 05)

- **Training data:** 3 s windows (hop 1 s) cut from simulated TRAINING streams. Built per dev fold (1-4) with the same builder as the evaluation streams, using TRAIN noise only and a random bed of -50 to -25 dBFS, 120 min per fold.
- **Labels:**
  - Only Tier-1-passing windows are used.
  - Event class if the window covers >= 1.5 s or >= 80 % of the phrase.
  - Background only -> Normal.
  - Partial overlap -> dropped, so a Distress phrase is never taught as Normal.
  - A guard refuses test-fold clips.
- **Candidates:** `clips` (the reference = notebook 02's model), `stream` and `clips+stream`, with Ridge alpha 100 / 1000 / 10000.
- **Selection** on validation streams, declared in advance: mean Distress event recall at 1/2/5/10 FA/h. Within 1 point, the simpler candidate wins.
- **Test:** every candidate's test streams are reported. The frozen test clips are scored only for the chosen model and the reference.
- Same evaluation streams as notebook 04 v2. Tests: +3 (window labelling, selection tie rule, test-fold refusal).
- Local dry run (2 speakers per fold, 2-minute streams): a plumbing check only, **not a result**.

### Offline alert-rule study (`analysis/alert_rules_offline.py`, output `output/alert_rules_offline/`): no clear gain

The study re-scores the saved notebook-04 v2 window scores; no YAMNet and no Kaggle are needed. Rules (all causal; only past windows are used):

- raw p;
- mean of 3 windows;
- **contrast**: p minus the median of the previous 20 s;
- contrast of the 3-window mean.

They were combined with all 5 hard-negative amounts. Selection score: mean validation recall at 1/2/5/10 FA/h.

- **Chosen on validation:** 250 negatives + contrast, score 6.4. The best raw rule (750 negatives) scored 6.1, which is within noise.
- **Test (chosen):** 1.4 % recall at 1.5 FA/h and 11.1 % at 10.5 FA/h. The raw rule with 250 negatives gave 15.3 % at 9.8 FA/h.
- **Conclusion:** no clear difference. **The alert rule is not the bottleneck**; the window classifier is. Nothing changes in the app.
- Test added for causality and Tier-1 masking. The suite has 114 passing tests.

### Notebook 05 results: stream-style training (`kaggle_custom/results_stream_training`)

Identity check: splits `cd7d12c8…` and cache `fd02244f15ca`, both matching. Tier 1 was webrtcvad. Every training stream came from folds 1–4 (120 min per fold), giving 630–735 Distress training windows per fold.

- **Chosen on validation:** `stream|a1000` (score 8.0). The top score was clips+stream α100 at 9.0, and the declared simplicity rule picked the simpler candidate within 1 point. The reference `clips|a1000` scored 1.2.
- **Window separation on test** (AUC, Distress vs noise-only windows): 0.33 for the reference, against 0.79 for the chosen model.
- **Test streams** (72 Distress events, 2.67 h; 95 % CIs are Clopper-Pearson):

| Budget (FA/h) | Reference: recall at FA/h | Chosen: recall at FA/h |
|---|---|---|
| 5 | 0.0 % [0, 5.0] at 0.0 | **6.9 %** [2.3, 15.5] at 0.0 |
| 10 | 0.0 % at 0.0 | **9.7 %** [4.0, 19.0] at 1.1 |
| 30 | 4.2 % [0.9, 11.7] at 24.0 | **38.9 %** [27.6, 51.1] at 16.1 |

  For comparison, the best earlier model (notebook 04 v2) reached 15.3 % at 9.8 FA/h.
- **Cost on clips:** the chosen model is unusable as a clip classifier.
  - Clean test Macro-F1 was 33.4 % [28.6, 37.9], against 63.1 % for the reference.
  - Normal recall was 2.9 %: it labels almost every voice "Aggression". In effect it has become a **"voice event vs background" detector**.
- **Decision:** not adopted on its own. This is the first change that clearly improves stream recall at low false-alarm rates; the CIs at the 30 FA/h budget do not overlap. It is a candidate **first stage** in front of the 63.1 % clip classifier, which is the proposed experiment 3. It is not shipped, and the label set is unchanged.
- Housekeeping: `train_stream_windows_fold*.npz` (about 100 MB) is now git-ignored.
