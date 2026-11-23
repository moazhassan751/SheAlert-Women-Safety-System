# SHEALERT_PROGRESS

**Status:** autonomous continuation complete to a genuine stopping point; no further stable improvement was validated

**Public-data guardrail:** Only public corpora are in scope. Assault-specific Urdu phrases are not covered.

## Previous investigation findings

- The 22,368-row manifest and prior splits contained exact-content duplicates across folds.
- Consolidation previously deduplicated resolved paths only.
- 63 additional exact-content duplicate rows were removed by the continuation predecessor.
- Corrected manifest: 30,201 unified retained rows and 22,305 training/OOD rows.
- Five-fold public CV: 22,229 rows; RealWorld-Urdu OOD: 76 rows.
- Rebuilt split has zero group overlap and zero CV/OOD path overlap.
- Corrected deployment-matched 3-second center-crop baseline: 70.61% pooled macro-F1.
- End-to-end fine-tuning remains rejected due to lower distress performance, increased false alarms, and FP16 Keras/TFLite agreement of 68%.

## Current integrity position

- Raw-file existence: 0 missing in the corrected manifests.
- Raw-file readability: 0 unreadable in the full-manifest probe.
- Silent files: 0.
- Exact content duplicates: 0 remaining.
- Cross-fold exact duplicates: 0.
- Class mapping consistency: source loaders use one of two documented mechanisms: filename/metadata-derived mappings or immediate emotion-folder mappings.
- Semantic label correctness is not automatically proven by metadata or duplicate checks.
- UrduSpeech is the principal unverified source because labels include machine-generated emotion descriptions and known anxious-only/multi-match conflicts.

## Code changes already inherited

- `shealert_audio_pipeline/consolidate.py`: exact-content deduplication added.
- `shealert_audio_pipeline/audit_dataset_integrity.py`: full raw-file, duplicate, and split audit.
- `shealert_audio_pipeline/tests/test_stage1_improvement.py`: split, threshold, custom-data, and integrity assertions.

## Next milestone

Build a source-level label verification manifest that preserves original labels and explicitly marks verified, uncertain, and excluded rows. Do not destructively rewrite original annotations.

## Continuation milestone: label quarantine and verified rerun

- Added `audit_label_assignments.py`.
- Generated `output/label_assignment_audit.csv` and `output/label_assignment_audit.json`.
- Generated `output/verified_splits.csv`.
- 22,305 manifest rows classified: 21,089 metadata-verified, 800 mapping-verified ambient/environment, 76 OOD metadata-verified, and 340 ambiguous UrduSpeech rows quarantined.
- No original labels were rewritten.
- 340 ambiguous UrduSpeech rows are excluded from verified CV/evaluation only.
- Verified CV rows: 21,889; OOD rows: 76.
- Rebuilt center-3-second verified frozen-baseline:
  - Pooled macro-F1: 71.6431%.
  - Pooled weighted-F1: 71.7820%.
  - Accuracy: 72.0103%.
  - Distress P/R/F1: 69.1365% / 60.2972% / 64.4150%.
  - Aggression P/R/F1: 71.6548% / 76.6723% / 74.0787%.
  - Normal P/R/F1: 74.3794% / 78.6089% / 76.4357%.
- Validation-selected pooled alert estimate: 88.0804% distress recall, 43.4330% Normal false-alarm rate.
- Rebuilt 76-clip RealWorld-Urdu OOD accuracy: 40.79%; it has 37 Aggression and 39 Normal, but zero Distress.
- Added bounded linear-head runner at `run_verified_head_variants.py`.
- Linear-head sweep was stopped because logistic convergence was unstable/slow on this CPU; no candidate model was promoted.
- Test suite: 82/82 passing.

## Honest verification limitation

Source metadata/folder verification establishes mapping and annotation traceability but does not prove semantic correctness of every recording. Full 100% sample-by-sample audio listening would require human audit. The project can claim 340 ambiguous records were quarantined and all included rows had traceable source evidence, not that every included recording was human-verified.

## Exact fine-tuning root cause

- Primary training defect: the fine-tuning loop forwards each clip individually with `head(..., training=True)`, while the head contains two BatchNormalization layers. A batch of one produces unstable BN statistics and model drift.
- The checkpoint became highly saturated: mean probability entropy was `0.0081` versus `0.8150` for frozen YAMNet; `98.49%` of predictions had maximum probability above `0.95`.
- The checkpoint-selection objective was `0.6*macro-F1 + 0.4*distress-recall`, not matched Normal-speech FAR.
- Distress weight `1.3` and changes to YAMNet upper layers/head amplified the probability shift.
- Fold 2 was actor-limited for UrduSER, and the large UrduSER gain was not cross-fold/generalized evidence.
- The old split had 46 exact-content duplicate groups across folds and 16 involving Fold 2.
- FP32 export/Keras agreement was 100%; FP16 agreement was 68%, so export quantization behavior is a separate deployment failure.

## Corrections and smoke validation

- Patched fine-tuning to use batch size 32, `training=False` for the head, and distress weight 1.0.
- Patched YAMNet per-clip `map_fn` extraction so the SavedModel 1-D signature remains valid.
- Added name-based YAMNet weight save/restore/export for all 8 target tensors.
- Ran a 64/63 clip, one-epoch smoke: unchanged 71.73% macro-F1 and 66.67% distress recall, with no Normal-FAR change.
- Exported the smoke checkpoint: 8.46 MB FP16, 21.30 ms host mean, and zero random-input FP32/FP16 parity delta.
- Full fine-tuning was not rerun across all corrected folds/seeds and is not promoted.
- Full test suite: 82/82 passing.

## Ridge candidate promotion

- Three-seed verified nested-CV ridge macro-F1: **73.2984%**.
- Three-seed verified nested-CV shrinkage-LDA macro-F1: **73.3617%**.
- Ridge pooled distress/aggression/normal P/R/F1:
  - Distress: 70.4808% / 62.6996% / 66.3629%.
  - Aggression: 75.3998% / 77.6991% / 76.5322%.
  - Normal: 74.3858% / 79.8048% / 77.0001%.
- Verified ridge improves over the verified frozen MLP baseline:
  - Baseline three-way verified macro-F1: **71.6431%**.
  - Ridge: **73.2984%**; absolute improvement **+1.6553 percentage points**.
- RealWorld-Urdu OOD accuracy improved from **40.79%** to **43.42%**.
- 100 real Fold 2 clips:
  - FP32 class agreement: **100%**.
  - FP16 class agreement: **100%**.
  - FP32 max probability difference: **0.00000623**.
  - FP16 max probability difference: **0.01005989**.
- Final FP16 deployment file: `shealert_verified_ridge_fp16.tflite`.
- Final FP16 size: **6.18 MB**.
- Host mean FP16 latency: **13.73 ms**.
- Final Keras head: `shealert_verified_ridge_head.keras`.
- Ridge is now the current validated experimental head, but physical mobile latency and continuous false-alarm/hour streams remain unmeasured.

## Matched-FAR and calibration milestone

- Validation-fitted temperature mean: **0.5592 ±0.0174**.
- Distress ROC-AUC: **0.8356 ±0.0121**.
- Distress PR-AUC: **0.7398 ±0.0183**.
- Fixed Normal FAR 1%: distress recall **19.14 ±4.50%**, precision **90.95%**.
- Fixed Normal FAR 5%: distress recall **42.87 ±4.52%**, precision **82.37%**.
- Fixed Normal FAR 10%: distress recall **55.65 ±4.20%**, precision **74.28%**.
- Fixed Normal FAR 20%: distress recall **70.53 ±3.25%**, precision **63.99%**.
- Thresholds and metrics are validation-selected and test-measured across seeds 11/29/43.
- Clip-only cache cannot support honest k-of-n or false-alarms-per-monitoring-hour claims.
