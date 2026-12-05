# SheAlert motion pipeline (Modules 1-2 data side)

Preprocessing, windowing, leave-one-subject-out splits, augmentation and a baseline check for the
Struggle / Forced Movement recordings collected with phyphox (one phone, right front pocket).

## Layout
```
config.yaml            all parameters (rates, windowing rule, augmentation, balance, baseline)
requirements.txt
src/
  config.py            config loader
  preprocess.py        step 1: xlsx -> 50 Hz (N,6) .npy per recording + QC table
  ingest_normal.py     reads data/raw_normal/<person>/<person>/*.xlsx -> data/normal_manifest.csv (activity/trial parsing, duplicate detection)
  inventory.py         one table of all recordings (Struggle/Forced + usable Normal)
  export_50hz.py       exports every recording that can be put on a clean 50 Hz grid as CSV, lists those that cannot
  windowing.py         step 2: 100-sample windows, stride 50, calm-segment rule, per-recording cap
  splits.py            step 3: paired leave-one-subject-out folds (threat subject + Normal subject held out together)
  augment.py           step 4: jitter, scaling, rotation, time-warp, magnitude-warp, time-shift, window-slice
  balance.py           step 5: per-fold training set + class balancing with a copy cap
  baseline.py          step 6: random forest LOSO, with/without augmentation
  report.py            figures + outputs/report.md
tests/test_pipeline.py leakage, rotation, balance, reproducibility checks
data/raw/              extracted dataset (READ-ONLY, never modified by the code)
data/processed/        generated: recordings/*.npy, windows/
outputs/               generated: qc_table.csv, baseline_results.csv, balance_report.csv, report.md, figures/
```

## Run (from the project root)
```bash
pip install -r requirements.txt
python -m src.ingest_normal  # Normal recordings -> manifest (edit data/normal_subject_map.csv for IDs / placement)
python -m src.export_50hz    # 50 Hz CSVs + outputs/resample_status.csv (which files cannot be resampled)
python -m src.preprocess     # step 1, prints QC table, writes data/processed/recordings/*.npy
python -m src.windowing      # step 2, prints how many windows the calm rule removes
python -m src.baseline       # steps 3-6: LOSO + augmentation + baseline (a few minutes)
python -m src.report         # figures and outputs/report.md
python -m pytest -q tests
```

## Design decisions
- **Resampling.** Accel and gyro are put on a common 50 Hz grid over their overlapping time span (linear interpolation).
  Streams with native rate > 1.5x target (S01 WristGrab ~500 Hz, S05 ~390 / 100 Hz) are first low-passed (4th-order
  Butterworth, 20 Hz, zero-phase) so downsampling does not alias. Switch off with `preprocess.antialias: false`.
  Duplicate / out-of-order timestamps (S05, S06) are sorted and de-duplicated.
- **Calm rule.** A window is kept only if >= 50 % of its samples lie in the nominal event segment
  [2 s, T-2 s]; otherwise dropped (`calm_policy: normal` relabels instead, needs a `Normal` class in config).
  Change `min_event_fraction`; the sweep is printed by `windowing.py`.
- **Normal data.** Only people with Normal recordings can supply Normal test data. Struggle/Forced were recorded by S01-S06;
  Normal by S02 (hand-held, held aside by default via `data.normal_placements`), S05, and two people not in S01-S06
  (S07, S08). S05's four long files are one continuous session exported repeatedly: the longest is kept once
  (class-level only, activity unknown), the three prefixes are dropped, and `max_windows_per_recording` caps it.
- **Splits.** One fold per threat subject (S01-S06). A fold's Normal test subject is the same person when they have
  Normal data (S05), otherwise a Normal-only person (S07/S08, round-robin). Test subjects never appear in training.
  Only 3 Pocket Normal people exist, so Normal training uses 2 people per fold: results are indicative only.
  Fixed hyper-parameters, so no validation data are used to tune on the held-out subjects.
- **Augmentation** (training windows of each fold only, seeded): jitter, scaling, small rotation (<= 15 deg, same
  rotation for accel and gyro), time warping, magnitude warping, time-shift (re-crop from the parent recording, only
  if the shifted window still passes the event rule), optional window slicing. Scaling and magnitude warping act around
  the window mean so the gravity component of the accelerometer is not rescaled.
  Not implemented on purpose: axis flips / mirroring, rotations > 15 deg, time reversal.
- **Balance.** Each class is topped up to `majority_count * target_multiplier` with augmented copies, so a minority
  class gets the most copies. Sources are used round-robin and no window is a source more than
  `max_copies_per_window` times; any shortfall is reported rather than filled with more clones.
- The original dataset is never written to. `data/raw` contains `rename_log.csv` and `PRIVATE_do_not_share/` with
  identifying information: keep them out of any shared repo (see `.gitignore`).
