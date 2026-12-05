# Kaggle runs: custom-data phases

This document covers building the package, uploading it as a Kaggle dataset, running the five notebooks, and downloading and checking the results.

**Status (2026-12-05):** notebooks 01–05 have been run. Results are in `results_phase4/`, `results_phase5/`, `results_hardneg/` (first run of 04), `results_hardneg_latest/` (instrumented second run of 04) and `results_stream_training/` (05). For what they mean, see `docs/CUSTOM_URDU_PROGRESS_REPORT.md`.

## 1. Build the package (local, about 2 min)

```
py -3.12 shealert_audio_pipeline/custom/noise_pool.py --data-root "audio data set fyp" --public-splits shealert_audio_pipeline/output/splits.csv --out-dir kaggle_custom/package/noise_pool
py -3.12 kaggle_custom/build_package.py --with-yamnet
py -3.12 kaggle_custom/make_notebooks.py
```

Result: `kaggle_custom/package/` (about 470 MB, 2,017 files). It contains:

- the code;
- the 1,238 custom WAVs and their split files;
- the 76 RealWorld-Urdu clips;
- the 16 kHz noise pool;
- the frozen public `center_3s` cache;
- YAMNet for offline use;
- `PACKAGE_MANIFEST.json`, which records the SHA-256 of every file.

Then zip the **contents** of `package/` (so `PACKAGE_MANIFEST.json` sits at the top of the zip) as `kaggle_custom/shealert-custom-v1.zip`.

**Privacy:** the package and the zip contain copies of the team's voice recordings. They are git-ignored; never commit or share them publicly.

`tests/test_custom_pipeline.py` fails if a module in `cascade/`, `custom/` or `models/` is missing from the package. The first notebook 03 run failed exactly that way, before this test existed.

## 2. Upload as a Kaggle dataset

1. Go to kaggle.com → Datasets → **New Dataset**.
2. Drag in `shealert-custom-v1.zip`, name it `shealert-custom-v1` and make it **Private**.
3. Wait until Kaggle shows "processed".

**After any code change:** rebuild the package, re-zip it, then open the dataset → **New Version** → replace the file. In every notebook, keep exactly **one** dataset input on the latest version. If two dataset inputs are attached, the notebook may pick the wrong manifest.

## 3. Run the notebooks (in order)

To import: Kaggle → Code → New Notebook → File → Import Notebook → `kaggle_custom/notebooks/<name>.ipynb`.

| Notebook | Inputs to add | Accelerator | Internet | Time (observed or estimated) | Output to download |
|---|---|---|---|---|---|
| 01 extract embeddings | dataset | GPU (T4) | off | 10–20 min | `cache_custom_v1.zip` |
| 02 experiments | dataset + **output of 01** | GPU (T4) | off | about 1–2 h | `results_phase4.zip` |
| 03 stream simulation | dataset + output of 01 + **output of 02** | GPU or None | **on** (`pip install webrtcvad`) | about 7 min | `results_phase5.zip` |
| 04 hard negatives | dataset + output of 01 | GPU or None | **on** | about 30–60 min | `results_hardneg.zip` |
| 05 stream-style training | dataset + output of 01 | GPU (T4) | **on** | about 1–2 h | `results_stream_training.zip` |

How to run each one:

- Start with **Save Version → Save & Run All (Commit)**. It runs in the background, and its output is saved for the next notebook ("Add Input → Your Work → <notebook>").
- **The first cell must print `verified 2017/2017 files`.** If the count differs, or it reports a mismatch, stop and re-upload the dataset.
- **"Waiting for the next available notebook":** you already have sessions running. Stop them from the Active Events panel (bottom left), or switch the accelerator to None. Notebooks 03 and 04 run fine on CPU.
- **Resuming:** if a session stops, Run All again with the same inputs. Finished extraction chunks are skipped.

## 4. Download results

Download each zip from the notebook's **Output** tab. Unzip it into a **new** folder under `kaggle_custom/` (for example `results_hardneg_latest/`), so earlier runs are kept.

Large binaries are git-ignored (MLP `.keras` files, scaler `.npz`, `hard_negatives_train.npz`, `train_stream_windows_fold*.npz`). Re-download them from Kaggle if needed.

## 5. What to check before trusting a run

- `results_phase4/reference_public_r0.json`: `pooled_macro_f1` must be within ±0.1 of 73.30. The 2026-12-05 run gave 73.31.
- Every result JSON carries an `identity` block. `splits_sha256` must be `cd7d12c8…` and `cache_config_hash` must match the 01 output (`fd02244f15ca` for the current cache).
- `verify_augmentation_v2.json` (in the 01 output): `"passed": true`.
- `cache_custom_v1/skipped_items.csv`: should be empty. Any row there must be explained.
- Version warnings at the top of each notebook: Kaggle has Python 3.13, TensorFlow 2.21, numpy 2.1.3 and scikit-learn 1.6.1, against 3.12 / 2.20 / 2.2.6 / 1.7.1 locally. Compare variants only inside one environment, and report numbers to 1 decimal place.
