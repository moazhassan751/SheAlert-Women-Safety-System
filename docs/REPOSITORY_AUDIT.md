# SheAlert Repository Audit and Organization Report

**Audit date:** 2026-11-23

## 1. Scope

The repository was inventoried recursively. The project contains 337 project files outside the raw/public dataset directory. The raw `audio data set fyp/` tree contains the large corpus and upstream dataset metadata; it was not modified.

Baseline test result before organization:

- 82 project tests passed.
- 3 ESC-50 upstream dataset tests were collected from `audio data set fyp/ESC-50/tests/` and failed because they use their upstream working-directory-relative `audio/` and `meta/` paths.

Final test result after pytest discovery isolation:

- 82 project tests passed.
- 0 ESC-50 upstream tests were inadvertently collected.

Python source compilation: all `shealert_audio_pipeline/**/*.py` files compile successfully.

## 2. Current top-level architecture

```text
SheAlert-Women-Safety-System/
├── README.md
├── SHEALERT_CONTEXT.md
├── SHEALERT_MASTER_CONTEXT.md
├── SHEALERT_PROGRESS.md
├── FINAL_REPORT.md
├── pytest.ini
├── docs/
├── docs_backup_before_fix/
├── audio data set fyp/
└── shealert_audio_pipeline/
    ├── config.py
    ├── consolidate.py
    ├── utils.py
    ├── loaders/
    ├── models/
    ├── cascade/
    ├── fusion/
    ├── analysis/
    ├── tests/
    ├── android_handover/
    ├── output/
    ├── stage1_verification/
    ├── label_check/
    └── backup/output snapshots
```

This structure already matches the actual architecture. No broad directory moves are necessary.

## 3. Inventory summary

Project files outside the raw dataset:

| Type | Count |
|---|---:|
| Python | 90 |
| CSV | 46 |
| JSON | 32 |
| NPZ/Numpy | 31 |
| Markdown | 30 |
| Python bytecode/cache | 52 |
| Text | 14 |
| TFLite | 14 |
| Keras | 9 |
| Kotlin | 5 |

Major directories:

- `shealert_audio_pipeline/`: 304 project files
- `docs/`: 13 canonical Markdown files
- `docs_backup_before_fix/`: 7 historical backup files
- root: 8 project/status files
- pytest/cache directories: generated caches

## 4. Classifications

### A. Essential

- `shealert_audio_pipeline/config.py`
- `shealert_audio_pipeline/utils.py`
- `shealert_audio_pipeline/consolidate.py`
- `shealert_audio_pipeline/loaders/`
- `shealert_audio_pipeline/models/yamnet_classifier.py`
- `shealert_audio_pipeline/train_stage1.py`
- `shealert_audio_pipeline/train_stage1_e2e.py`
- `shealert_audio_pipeline/cache_embeddings.py`
- `shealert_audio_pipeline/cascade/`
- `shealert_audio_pipeline/fusion/`
- `shealert_audio_pipeline/tests/`
- `shealert_audio_pipeline/output/splits.csv`
- `shealert_audio_pipeline/output/training_manifest.csv`
- `shealert_audio_pipeline/output/unified_manifest.csv`
- `shealert_audio_pipeline/output/rejected_clips.csv`
- `shealert_audio_pipeline/output/models/stage1_head_best.keras`
- `shealert_audio_pipeline/output/models/shealert_verified_ridge_head.keras`
- `shealert_audio_pipeline/output/models/shealert_verified_ridge_fp16.tflite`
- `shealert_audio_pipeline/output/models/shealert_verified_ridge_fp32.tflite`
- `shealert_audio_pipeline/android_handover/`

### B. Useful

- Audit scripts: `audit_dataset_integrity.py`, `audit_label_assignments.py`
- Multi-crop, augmentation, experiment, calibration, ridge, matched-FAR, and OOD scripts
- `analysis/` verification and benchmark scripts
- Canonical `docs/` documentation
- Root status/research reports
- `requirements.txt`
- `pytest.ini`

### C. Historical

- `docs_backup_before_fix/`
- `output_backup_before_balanced_split/`
- `output_backup_before_clip_change/`
- `output_backup_before_split_fix/`
- `output_frozen_split_v1/`
- `stage1_verification/e2e_anchor_fold2/`
- `stage1_verification/e2e_fold0/`
- `stage1_verification/smoke_test/`
- `stage1_verification/smoke_test_fast/`
- Legacy Stage 1 verification CSV/JSON/NPZ artifacts

These are valuable for reproducing or understanding old experiments, especially the rejected fine-tuned results.

### D. Redundant or generated

Exact duplicate groups found:

- `.pytest_cache/` and `shealert_audio_pipeline/.pytest_cache/` cache metadata are duplicate generated caches.
- `docs_backup_before_fix/CONTRIBUTING_AND_WORKFLOW.md` duplicates the canonical copy.
- Rejected-clips CSV is duplicated between current and historical output folders; the copies are intentionally historical, not current duplicates.
- Historical unified/training manifests duplicate their frozen snapshot, and must remain archival.
- Android and output TFLite copies are byte-identical; android handover and canonical output both serve deployment/release purposes.
- Ridge Keras/TFLite outputs are also duplicated into experiment and output directories because experiment checkpoints and final model artifacts have different purposes.
- Fold 0 and Fold 2 fine-tuned weight NPZ files are byte-identical and are likely historical duplicates, but were not moved or deleted.

No file was deleted.

### E. Uncertain

- `scratch_*.py` scripts: potentially reproducible ad-hoc experiments, but some are not referenced by the test suite.
- `stage1_verification/` smoke-test artifacts: useful evidence, but not part of normal test execution.
- `output/stage1_improvement*/` JSON/CSV: valid experiment history but some older split numbers are superseded.
- `stage2_ingest_and_qc.py` and `train_stage2_urdu.py`: intentionally retained in the repository but cannot be validated with real custom data; dry-run only.

## 5. Safe changes completed

1. Added root `pytest.ini` so pytest collects only `shealert_audio_pipeline/tests/`.
2. Updated `.gitignore` for nested `.pytest_cache/` directories.
3. Expanded `shealert_audio_pipeline/requirements.txt` to include runtime dependencies used by the repository.
4. Added no model, threshold, dataset, label, or performance changes.
5. Moved no files.
6. Deleted no files.

## 6. Proposed professional organization

The current structure is workable and no broad move is recommended. If a later approved reorganization occurs, use this target:

```text
shealert/
├── app/                 # Mobile/application integration when source is added
├── audio/
│   ├── pipeline/
│   ├── evaluation/
│   ├── exports/
│   └── datasets/        # External data remains local and git-ignored
├── model/
│   ├── training/
│   ├── experiments/
│   ├── checkpoints/
│   └── exports/
├── tests/
├── docs/
├── reports/
└── archive/
```

This should be implemented gradually only after all existing absolute/relative paths are updated.

## 7. Broken references and dependency findings

- Root pytest discovery incorrectly collected upstream ESC-50 tests. Fixed with `pytest.ini`.
- Python source compilation succeeded.
- `config.py` resolves the local data directory and has automatic environment fallbacks.
- The requirements manifest was incomplete before this audit; it omitted TensorFlow, scikit-learn, SciPy, tqdm, WebRTC VAD, and Kaggle Hub.
- Numerous Markdown files contain file URLs and stale metrics. They remain documentation/history and were not silently rewritten.
- The model deployment scripts currently contain references to the frozen and fine-tuned artifacts, with ridge exports now available as separate candidates.
- No organization-related Python import break was found.

## 8. Future removal candidates

Do not remove these until explicit approval:

- `docs_backup_before_fix/`
- `output_backup_before_balanced_split/`
- `output_backup_before_clip_change/`
- `output_backup_before_split_fix/`
- `output_frozen_split_v1/`
- `.pytest_cache/` and `__pycache__/`
- Legacy rejected fine-tuning checkpoints and smoke-test directories
- `scratch_*.py`
- Stale output variants whose results are superseded

## 9. Remaining risks

- The repository contains 73k+ audio/corpus files, so broad moves can be expensive and can break dataset paths.
- Historical reports contain older and superseded metrics.
- Documentation does not consistently identify current vs. rejected models.
- Android/mobile source is represented only as Kotlin handover classes and no complete app build tree is present.
- Real custom Urdu field data and continuous monitoring streams are absent.
