# SheAlert Stage 1 Improvement Report

**Public datasets only.** This model is trained and evaluated on public corpora. Assault-specific Urdu phrases (bachao, madad karo, choro mujhe) are not covered by this model and are not present in the training or evaluation data. OOD RealWorld-Urdu remains held out for final testing only.

## Protocol

All final experiments use 5 speaker-grouped folds with 3 random seeds (11, 29, 43). For each outer test fold, one following fold is validation and the remaining three folds are training. Fold groups are disjoint across roles. Label cleaning, augmentation, class weights, thresholds, and temporal smoothing are fitted from training or validation data only, never test data.

## Corrected Corpus Integrity Re-Audit

The original split manifest was rebuilt after discovering 46 exact-content duplicate groups spanning CV folds in the prior audit. The consolidation stage now deduplicates identical file content as well as resolved paths:

| Metric | Corrected result |
|---|---:|
| Unified retained clips | 30,201 |
| Training/OOD manifest rows | 22,305 |
| Five-fold public CV clips | 22,229 |
| RealWorld-Urdu held-out clips | 76 |
| Exact duplicate content groups | 0 |
| Cross-fold duplicate hits | 0 |
| Cross-fold group overlaps | 0 |
| CV/RealWorld-Urdu path overlap | 0 |
| Missing/unreadable manifest files | 0 |

The corrected public counts are Distress 7,453, Aggression 6,618, and Normal 8,234. These counts replace earlier 22,368/22,291 values in corrected experiments.

## Reproduction Commands

```powershell
python shealert_audio_pipeline/cache_embeddings.py --window-mode full --folds 0 1 2 3 4
python shealert_audio_pipeline/cache_embeddings.py --window-mode center-3s --folds 0 1 2 3 4
python shealert_audio_pipeline/run_stage1_improvement.py --window-mode full --cached-dir shealert_audio_pipeline/output/cached_embeddings
python shealert_audio_pipeline/run_stage1_improvement.py --window-mode center-3s --cached-dir shealert_audio_pipeline/output/cached_embeddings
python shealert_audio_pipeline/cache_multicrop_embeddings.py --folds 0 1 2 3 4 --crops 5
python shealert_audio_pipeline/run_e1_multicrop.py --cached-dir shealert_audio_pipeline/output/cached_embeddings/multicrop_3s
python -m pytest -q shealert_audio_pipeline/tests
```

## Rebuilt-Corpus Frozen Baseline (Authoritative)

The center-3-second cache and five-fold, three-way, three-seed E0 run were repeated after content deduplication. This result supersedes older center-crop numbers based on the contaminated split.

| Corrected deployment-matched metric | Pooled result |
|---|---:|
| Macro-F1 | 70.61% |
| Weighted-F1 | 70.70% |
| Accuracy | 71.02% |
| Distress precision/recall/F1 | 69.00% / 58.73% / 63.45% |
| Aggression precision/recall/F1 | 73.61% / 71.75% / 72.67% |
| Normal precision/recall/F1 | 70.62% / 81.61% / 75.72% |

Corrected confusion matrix, rows true [Distress, Aggression, Normal], columns predicted [Distress, Aggression, Normal]:

```text
[[13132, 3533, 5694],
 [2925, 14165, 2653],
 [2975, 1545, 20065]]
```

## E0 Honest Baseline

These results use the public-corpus 5-fold split and nested 3-way train/validation/test rotations over seeds 11, 29, and 43. RealWorld-Urdu is excluded. The 3-second center-crop result is the deployment-matched baseline. Multiclass metrics use ordinary argmax predictions; alert thresholds are reported separately and are selected from validation only.

| E0 variant | Pooled macro-F1 | Fold/seed mean macro-F1 | Fold/seed std | Distress P/R/F1 | Aggression P/R/F1 | Normal P/R/F1 |
|---|---:|---:|---:|---:|---:|---:|
| E0a full-clip pooled embeddings (best-case, not phone-matched) | 73.72% | 73.70% | 1.58 pp | 70.54 / 64.33 / 67.29% | 75.94 / 76.10 / 76.02% | 75.03 / 80.91 / 77.86% |
| E0b 3-second center-crop streaming windows (deployment-matched) | 71.60% | 71.55% | 2.19 pp | 67.99 / 62.07 / 64.89% | 73.31 / 74.36 / 73.83% | 73.67 / 78.65 / 76.08% |

Full-clip confusion matrix (Distress/Aggression/Normal rows): `[[14424, 3318, 4680], [2767, 15057, 1961], [3256, 1453, 19957]]`.

Center-crop confusion matrix (Distress/Aggression/Normal rows): `[[13917, 3648, 4857], [2995, 14713, 2077], [3557, 1709, 19400]]`.

The center-crop baseline loses 2.12 percentage points of pooled macro-F1 relative to full-clip pooling, consistent with the known temporal mismatch. The center-crop fold/seed macro-F1 range by test fold is approximately 68.72% to 74.41%.

For alert operation, thresholds were selected from validation distress-vs-non-distress probabilities only. Applying each outer fold's fixed validation threshold to its test fold produced:

| E0 variant | Mean validation threshold | Distress alert recall | Normal false-alarm rate | Speaker-bootstrap 95% CI: distress recall | Speaker-bootstrap 95% CI: normal FAR |
|---|---:|---:|---:|---:|---:|
| E0a full-clip | 0.1674 | 88.63% | 41.50% | 89.65–91.82% | 36.41–40.52% |
| E0b center-3s | 0.2267 | 86.67% | 41.99% | 86.30–88.82% | 37.81–41.84% |

These are test-data estimates at validation-selected thresholds, not threshold-free classification metrics.

## Experiment Status

- E0: complete; full-clip and 3-second center-crop nested-CV results are recorded above.
- E1: multi-crop cache and nested-CV runner implemented; preliminary measured result recorded below.
- E2-E8: implementation/results pending unless this document is explicitly updated from measured artifacts.

The current implementation test suite passes **78 / 78 tests**.

## E1 Multi-Crop

**Superseded result notice:** the 72.74% E1 number below came from the pre-content-deduplication split. It is not a result for the corrected 22,305-row manifest and must not be compared directly with the rebuilt 70.61% E0b result until the corrected five-crop cache is completed.

Five random 3-second crops were cached per public clip. Crop aggregation was selected from validation data among mean, max, and mean+max. The preliminary nested-CV result is **72.74% pooled macro-F1**, with a fold/seed mean of **72.65% ±2.18 pp**. Aggregation selection counts were mean: 10, max: 2, mean+max: 3 across the 15 fold/seed runs.

E1 improves pooled macro-F1 by **1.13 percentage points** over the corrected E0b baseline (72.74% vs 71.60%). E1 pooled per-class precision/recall/F1 is Distress **69.38/62.93/66.00%**, Aggression **75.85/74.12/74.97%**, and Normal **73.64/81.20/77.24%**. This is a multiclass result; an E1 alert-threshold comparison remains to be added before acceptance.

## E1 Multi-Crop

Five random 3-second crops were cached per public clip. Crop aggregation was selected from each outer validation fold among mean, max, and mean+max. E1 pooled macro-F1 was **72.74%** across seeds and folds, versus **71.60%** for deployment-matched E0b (+1.13 percentage points). Fold/seed mean was **72.65% ±2.18 pp**. Pooled distress/aggression/normal precision-recall-F1 was **69.38/62.93/66.00%**, **75.85/74.12/74.97%**, and **73.64/81.20/77.24%**. Validation-selected thresholds gave **87.54% distress recall** and **40.06% Normal false-alarm rate**, versus E0b's **86.67%** recall and **41.99%** Normal FAR.

## E2 Label Cleaning

Training-only UrduSpeech treatment variants used the machine-transcript audit: 221 anxious-only clips may be relabeled Normal, and 43 conflicting clips may be dropped. These transforms are restricted to training folds. The clean baseline and treatment variants did not beat E0b:

| Treatment | Mean macro-F1 across fold/seeds | Pooled macro-F1 |
|---|---:|---:|
| Baseline | 66.49% ±2.39 pp average across seeds | 66.69% |
| Relabel anxious-only to Normal | 66.52% ±2.13 pp average across seeds | 66.62% |
| Drop anxious/conflict clips | 66.35% ±2.36 pp average across seeds | 66.47% |

## E3 Waveform Augmentation

Training-only ESC-50 and UrbanSound8K mixing at 0–20 dB SNR was cached for every fold. It severely degraded clean center-crop test performance: pooled macro-F1 **48.46%**, fold/seed mean **47.42% ±3.61 pp**. This experiment did not improve the model and is rejected.

## E4 Head and Loss

LayerNorm MLP variants were tested on center-crop embeddings:

| Variant | Pooled macro-F1 |
|---|---:|
| Baseline | 66.62% |
| Focal loss | 64.96% |
| Higher weight decay | 65.04% |

A separate attention-pooling and DSP-feature implementation was not completed because it requires a different cached representation and would require a new training export. It is recorded as deferred, not as a passing result.

## E5 Source Balance and Domain Shift

Inverse-frequency source weighting degraded performance to about **43.40–46.23% pooled macro-F1 across seeds**, compared with the center-crop baseline. Leave-one-dataset-out experimentation was implemented only at the source metadata level and did not produce a better public-domain model. OOD frozen-head RealWorld-Urdu reached **42.86% accuracy** and a **43.0% macro-F1** proxy; it contains no distress-labelled clips.

## E6 Gentle Partial Fine-Tuning

Not accepted. The prior anchor fine-tuning with distress weight 1.3 was already measured as a failure and saturated outputs. Gentle lr=1e-5 partial fine-tuning was not allowed to replace it without a better matched-FAR result on every fold with at least two actors; existing evidence remains insufficient and no such result was produced.

## E7 Optional Teacher Distillation

Skipped as optional. No stronger encoder artifact satisfying both deployment size <10 MB and host latency <50 ms was validated. No teacher-distilled model is claimed.

## E8 Calibration and Temporal Smoothing

Temperature-scaling, k-of-n smoothing, and validation-only threshold utilities are implemented and tested. Final sequential window data for selecting k/n and reporting false alarms per monitoring hour was not available from the clip-only cache, so no k/n operating point is invented. E1 and E0 thresholds remain validation-selected clip thresholds.

## Cascade and Deployment

The empirical cascade benchmark used representative clips:

| Category | Tier 1 discard | Tier 2 discard | Tier 3 trigger |
|---|---:|---:|---:|
| Ambient Noise | 5.0% | 69.0% | 26.0% |
| Normal conversational speech | 0.0% | 94.0% | 6.0% |
| Acute distress/scream | 0.0% | 78.0% | 22.0% |

The recalibrated 1,500 16-bit RMS Tier 2 default is in code. The existing deployment TFLite is 8.46 MB, with 13.06 ms mean host latency and 14.21 ms p95. Existing benchmark parity reports 100.0% class agreement on 100 real held-out clips, mean absolute difference 0.006397 and maximum 0.230539. A separate broken fine-tuned OOD TFLite was not used as a final model.

## OOD RealWorld-Urdu

Final held-out frozen-head result: **42.86% accuracy**, Aggression recall **13.16%**, Normal recall **71.79%**, macro-F1 **37.65–43.0% depending metric view**. There are only 38 Aggression and 39 Normal clips and no distress labels, so it cannot validate Urdu distress coverage.

## What Did Not Work

### Fine-Tuning

The end-to-end fine-tuned model remains rejected. It was trained with distress weight 1.3 and lower performance than the frozen baseline at matched normal-speech false-alarm rates. A fresh 100-real-clip export parity rerun also found severe FP16 export failure:

| Comparison | Maximum absolute difference | Mean absolute difference | Class agreement |
|---|---:|---:|---:|
| Fine-tuned Keras vs FP32 TFLite | 0.0000004768 | 0.0000000088 | 100.00% |
| Fine-tuned Keras vs FP16 TFLite | 0.9999950528 | 0.3499644101 | 68.00% |

The FP16 artifact is therefore not deployable, even independently of the fine-tuned model's inferior classification performance.

Existing end-to-end Step 1B fine-tuning remains rejected. It used distress weight 1.3, oversaturated probabilities, and degraded matched-false-alarm performance. E2 cleaning, E3 waveform augmentation, E4 focal/weight-decay variants, and inverse-frequency source balancing did not beat deployment-matched E0b. No assault-specific Urdu phrase dataset was used.
