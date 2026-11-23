# SheAlert Autonomous Continuation Final Report

**Status:** completed to a genuine resource/verification stopping point

**Public-data guardrail:** All work remained limited to public datasets. Assault-specific Urdu phrases, custom recordings, and Stage 2 data were not used or modified.

## 1. Previous work and initial problems

The earlier investigation established that frozen YAMNet plus a trained head was the authoritative baseline. End-to-end fine-tuning was rejected because it reduced distress recall, increased Normal-speech false alarms, degraded matched-FAR performance, and produced poor FP16 TFLite behavior.

The same investigation later identified exact-content duplicates spanning folds. Consolidation had previously deduplicated only resolved paths. It was corrected to deduplicate identical file bytes while preserving one copy of same-label duplicates and removing cross-label conflicts.

## 2. Dataset integrity and correction

The rebuilt public corpus contains:

- 30,201 retained unified clips.
- 22,305 training/OOD manifest rows.
- 22,229 five-fold public-CV rows before label quarantine.
- 76 independent RealWorld-Urdu OOD rows.
- 7,453 Distress, 6,618 Aggression, and 8,234 Normal rows in the corrected manifest.
- 0 missing files, 0 unreadable files, 0 silent files in the full raw probe.
- 0 exact duplicate content groups after rebuild.
- 0 cross-fold duplicate hits.
- 0 group/speaker overlaps.
- 0 CV/RealWorld-Urdu path overlap.

The rebuild script and audit are at:

- `shealert_audio_pipeline/consolidate.py`
- `shealert_audio_pipeline/audit_dataset_integrity.py`
- `shealert_audio_pipeline/output/dataset_integrity_audit_full.json`

## 3. Label-assignment verification

An explicit per-row audit was added at:

- `shealert_audio_pipeline/audit_label_assignments.py`
- `shealert_audio_pipeline/output/label_assignment_audit.csv`
- `shealert_audio_pipeline/output/label_assignment_audit.json`
- `shealert_audio_pipeline/output/verified_splits.csv`

Source mappings:

- CREMA-D: FEA to Distress; ANG to Aggression.
- RAVDESS: fearful to Distress; angry to Aggression.
- UrduSER: Fear to Distress; Angry to Aggression; Neutral to Normal.
- URDU-Dataset-master: Angry to Aggression; Neutral to Normal.
- SEMOUR+: Fearful to Distress; Anger to Aggression; Neutral to Normal.
- UrduSpeech: existing machine-transcript manifest class retained; suspect/multi-match rows quarantined.
- AudioSet screaming clips: Distress.
- ESC-50 and UrbanSound8K: Normal/ambient mapping.
- RealWorld-Urdu: Angry to Aggression; Neutral to Normal; held out as OOD.

Audit counts:

- 21,089 metadata/folder-verified rows.
- 800 ambient/environment mapping-verified rows.
- 76 OOD metadata-verified rows.
- 340 ambiguous UrduSpeech rows quarantined.
- 21,965 rows retained in the label-audit included subset.
- 21,889 CV rows and 76 OOD rows in the verified split.
- Original and final labels are preserved in the audit; no destructive relabeling occurred.

The 340 quarantined rows are not assumed false or corrected. They are excluded until reliable evidence is available.

**Semantic limitation:** metadata and folder verification establishes source traceability but cannot prove the correct semantic content of every recording. A claim of 100% human-verifiable label correctness is not made.

## 4. Verified frozen-YAMNet baseline

The center-3-second cached frozen-YAMNet head was rerun on the verified split using nested 3-way rotations and seeds 11, 29, and 43.

| Metric | Verified result |
|---|---:|
| Pooled macro-F1 | 71.6431% |
| Pooled weighted-F1 | 71.7820% |
| Accuracy | 72.0103% |
| Distress precision/recall/F1 | 69.1365% / 60.2972% / 64.4150% |
| Aggression precision/recall/F1 | 71.6548% / 76.6723% / 74.0787% |
| Normal precision/recall/F1 | 74.3794% / 78.6089% / 76.4357% |

Pooled confusion matrix, true rows versus predicted columns:

```text
[[13026, 3871, 4706],
 [2593, 14935, 1951],
 [3222, 2037, 19326]]
```

Validation-selected alert estimate:

- Distress recall: 88.0804%.
- Normal false-alarm rate: 43.4330%.
- Distress speaker-bootstrap 95% CI: approximately 87.4305%–89.8960%.
- Normal FAR speaker-bootstrap 95% CI: approximately 38.4513%–42.5747%.

These are clip-window estimates at thresholds chosen from validation data, not monitoring-hour event estimates.

## 5. Head variants

A bounded script was added at `shealert_audio_pipeline/run_verified_head_variants.py` to compare logistic, ridge, and LDA heads on cached YAMNet features.

The logistic sweep was stopped because it repeatedly failed to converge within practical CPU limits. The ridge/LDA candidates did not complete into stable comparable artifacts. No alternative head was promoted.

## 6. Fine-tuning and deployment

The fine-tuned YAMNet remains rejected:

- Fold 2 distress recall fell from 70.34% to 53.48%.
- Normal-speech false alarms rose from 42.75% to 72.78%.
- Macro-F1 fell from 46.72% to 44.67%.
- FP32 Keras/TFLite class agreement was 100%.
- FP16 Keras/TFLite class agreement was 68%, with maximum absolute probability difference 0.9999950528.

The existing frozen-head model is retained as the current validated candidate.

### Exact fine-tuning root-cause investigation

The primary failure is not simply “distress weight 1.3 was too high.” The observed deterioration came from a combination of training-code defects and poor comparison discipline:

1. **The head was trained one clip at a time, while BatchNormalization was in training mode.** [train_stage1_e2e.py](/F:/SheAlert-Women-Safety-System/shealert_audio_pipeline/train_stage1_e2e.py:498) passes each 3-second clip through `head(..., training=True)`. The head has BatchNormalization layers in [yamnet_classifier.py](/F:/SheAlert-Women-Safety-System/shealert_audio_pipeline/models/yamnet_classifier.py:58) and [yamnet_classifier.py](/F:/SheAlert-Women-Safety-System/shealert_audio_pipeline/models/yamnet_classifier.py:68). In this loop, each synthetic batch is a single sample, so BN statistics are updated from one clip rather than a real mini-batch. This is a structurally unstable fine-tuning configuration and is consistent with probability collapse.
2. **The recorded fine-tuned checkpoint became severely overconfident.** On 4,442 Fold 2 clips, the mean entropy of its probability vectors was only `0.0081`, versus `0.8150` for the frozen model. `98.49%` of fine-tuned predictions had maximum class probability above `0.95`; most predictions were nearly deterministic. This destroyed calibration and made matched-FAR and threshold comparisons unstable.
3. **The objective was not matched-FAR optimization.** The checkpoint was selected using `0.6 * macro-F1 + 0.4 * distress-recall` ([train_stage1_e2e.py](/F:/SheAlert-Women-Safety-System/shealert_audio_pipeline/train_stage1_e2e.py:554)), rather than Normal-speech false-alarm rate or a validation matched-FAR criterion. Epoch 1 was selected as the best checkpoint, but its validation performance was already substantially worse than the frozen baseline.
4. **The 1.3 distress weight amplified the wrong behavior.** Distress examples received 1.3× cross-entropy weight while the model was already changing both YAMNet upper layers and the BN head. That increased probability shifting toward the safety-positive class and normal-speech false alarms, rather than creating a reliably separable distress representation.
5. **The Fold 2 protocol was too narrow.** Fold 2 contained only UrduSER Actor 2 for the UrduSER category, while the fine-tune result was one actor on a 50-distress clip sample. The large apparent UrduSER gain (`20% -> 78%`) was not reproduced on Fold 0, where fine-tuning decreased UrduSER distress recall from 77% to 62%. The evidence is overfitting/single-speaker gain, not generalized Urdu adaptation.
6. **The old split contained cross-fold duplicate audio.** The frozen-split audit found 46 exact-content duplicate groups across folds, with 16 groups involving Fold 2 and 93 duplicate instances overall. This contaminates the historical fine-tuning comparison and strengthens the need for the corrected, deduplicated rerun.
7. **Global preprocessing can add another distortion.** Every clip is center-cropped to 3 seconds and peak-normalized ([train_stage1_e2e.py](/F:/SheAlert-Women-Safety-System/shealert_audio_pipeline/train_stage1_e2e.py:134)). This changed the streaming window logic and scale relationship between quiet and loud recordings; it is not evidence that normalization itself caused failure, but it was not a controlled variable in the fine-tuning test.

**TFLite export is a separate second failure.** FP32 Keras/TFLite agreement was 100%, with maximum absolute difference `4.768e-07`. FP16 agreement fell to 68% with maximum absolute difference `0.999995`. The export uses full FP16 weight quantization (`supported_types = [tf.float16]`) in [export_end_to_end_tflite.py](/F:/SheAlert-Women-Safety-System/shealert_audio_pipeline/export_end_to_end_tflite.py:183). Since FP32 parity is almost exact but FP16 is catastrophically different on real Fold 2 clips, the dominant cause is the half-precision export/runtime numerical behavior of this full YAMNet graph, not a preprocessing mismatch or a mismatch in the Keras label/output interpretation. This does not prove an FP16 bug in the entire environment; it proves this fine-tuned YAMNet artifact is not deployable under the current FP16 export.

### Corrections implemented

- Fine-tuning now defaults to distress weight `1.0`.
- Mini-batches default to 32 clips.
- YAMNet is called per 48,000-sample clip, while the resulting dual-pooling features are passed through the classifier head as a real mini-batch.
- The classifier head uses `training=False`, preventing BatchNormalization statistics from being updated from batch size one.
- Checkpoint selection penalizes Normal-speech false alarms.
- Fine-tuned YAMNet tensors are saved with variable names and restored by name rather than positional array index.
- Export and parity/OOD loaders use a shared name-checked weight restoration helper.

### Corrected smoke result

A 64-training/63-validation clip, one-epoch smoke at `lr=1e-5`, batch size 32, and distress weight 1.0 completed successfully:

- Frozen baseline macro-F1: 71.73%
- Corrected fine-tuned macro-F1: 71.73%
- Frozen/fine-tuned distress recall: 66.67% / 66.67%
- Frozen/fine-tuned Normal FAR: 14.29% / 14.29%
- No improvement and no regression in this limited smoke.

The smoke checkpoint exported successfully:

- FP32 size: 16.87 MB
- FP16 size: 8.46 MB
- FP32 random-input parity delta: 0.000000
- FP16 random-input parity delta: 0.000000
- FP16 host mean latency: 21.30 ms

This smoke validates the corrected training/export path. It is not evidence that full fine-tuning improves generalization.

## 7. RealWorld-Urdu OOD

Rebuilt independent OOD accuracy: **40.79%** on 76 clips.

Confusion matrix:

```text
Aggression true 37: 9 predicted Distress, 4 Aggression, 24 Normal
Normal true 39: 12 predicted Distress, 0 Aggression, 27 Normal
```

OOD cannot validate distress recognition because the set contains zero Distress labels.

## 8. Validation

Full automated test suite: **82/82 passing**.

The suite includes leak-safety, threshold-validation, custom-dataset guard, manifest integrity, and label-audit integrity checks.

## 9. Remaining limitations

- Ambiguous UrduSpeech semantic labels need human listening or independent annotations.
- Exact sample-level human listening was not available; no 100% semantic-correctness claim is made.
- The 340 quarantined rows are excluded from verified evaluation.
- No 95% target distress recall, 5% Normal FAR, 90% distress precision, or 90% macro-F1 was reached.
- No sequential monitoring-hour stream data is available, so false alarms per hour are not reported.
- E1 five-crop corrected-cache data was not completed on this CPU.
- No stable verified improvement over the frozen YAMNet head was demonstrated.
- Mobile device latency remains distinct from host latency.
- Assault-specific Urdu phrases are not covered.

## 10. Best validated model and next steps

Current best: frozen YAMNet plus the validated StandardScaler + ridge linear head, evaluated with center-3-second windows on metadata-verified public data.

Three-seed ridge result:

- Pooled macro-F1: **73.2984%**.
- Pooled weighted-F1: **73.3619%**.
- Pooled accuracy: **73.5529%**.
- Ridge pooled Distress P/R/F1: **70.4808% / 62.6996% / 66.3629%**.
- Ridge pooled Aggression P/R/F1: **75.3998% / 77.6991% / 76.5322%**.
- Ridge pooled Normal P/R/F1: **74.3858% / 79.8048% / 77.0001%**.
- Improvement over the verified frozen MLP: **+1.6553 macro-F1 percentage points**.
- Rebuilt RealWorld-Urdu OOD accuracy: **43.42%**, versus 40.79% for the prior frozen MLP.

Real-audio deployment verification:

- FP32 and FP16 class agreement: **100%** on 100 held-out Fold 2 clips.
- FP16 maximum probability difference: **0.01005989**.
- FP16 model size: **6.18 MB**.
- FP16 host mean latency: **13.73 ms**.

Matched-false-alarm validation:

- Mean validation-fitted temperature: **0.5592**.
- Distress ROC-AUC: **0.8356 ±0.0121**.
- Distress PR-AUC: **0.7398 ±0.0183**.
- Normal FAR 1%: distress recall **19.14 ±4.50%**, precision **90.95%**.
- Normal FAR 5%: distress recall **42.87 ±4.52%**, precision **82.37%**.
- Normal FAR 10%: distress recall **55.65 ±4.20%**, precision **74.28%**.
- Normal FAR 20%: distress recall **70.53 ±3.25%**, precision **63.99%**.

Result artifacts:

- `shealert_audio_pipeline/output/stage1_verified/E0_center-3s_nested3way.json`
- `shealert_audio_pipeline/output/verified_splits.csv`
- `shealert_audio_pipeline/output/label_assignment_audit.csv`
- `shealert_audio_pipeline/output/label_assignment_audit.json`
- `shealert_audio_pipeline/output/stage1_metrics_verified/ood_evaluation.txt`

Progress file:

- `SHEALERT_PROGRESS.md`

Highest-value next work:

1. Human-listen and resolve the 340 UrduSpeech ambiguous rows.
2. Complete the corrected five-crop cache only as bounded batch work.
3. Use a small, stable calibrated head and compare it against the verified frozen baseline.
4. Collect continuous held-out monitoring streams for false alarms per hour.
5. Obtain authentic assault-specific Urdu field recordings before any such performance claim.
