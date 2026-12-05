# SheAlert motion data: preprocessing, windowing, augmentation report

## 1. Preprocessing / QC

226 recordings resampled to 50 Hz (linear interpolation; streams above 1.5x target first low-passed at 20.0 Hz, zero-phase, to avoid aliasing).

Flagged recordings (native rate off 50 Hz by >10%):

| rec_id                         |   acc_hz_before |   gyr_hz_before |   dur_after |   nan_before |   nan_after |
|:-------------------------------|----------------:|----------------:|------------:|-------------:|------------:|
| S01_Struggle_WristGrab_T01     |           501.4 |           501.4 |       13.94 |            0 |           0 |
| S01_Struggle_WristGrab_T02     |           501.4 |           501.4 |       13.92 |            0 |           0 |
| S01_Struggle_WristGrab_T03     |           501.4 |           501.4 |       13.98 |            0 |           0 |
| S01_Struggle_WristGrab_T04     |           501.3 |           501.3 |       13.94 |            0 |           0 |
| S05_Struggle_WristGrab_T01     |           392.1 |            99.8 |       13.96 |            0 |           0 |
| S05_Struggle_WristGrab_T02     |           391.9 |            99.9 |       13.98 |            0 |           0 |
| S05_Struggle_WristGrab_T03     |           392.2 |            99.9 |       13.98 |            0 |           0 |
| S05_Struggle_WristGrab_T04     |           392   |           100   |       13.96 |            0 |           0 |
| S05_Struggle_WristGrab_T05     |           392.6 |            99.9 |       13.98 |            0 |           0 |
| S05_Forced_DirectionChange_T04 |           392.3 |            99.9 |       13.96 |            0 |           0 |
| S05_Forced_DirectionChange_T05 |           391.9 |           100   |       13.94 |            0 |           0 |
| S07_Normal_Stairs_up_T01       |           392.2 |            99.9 |       18.96 |            0 |           0 |
| S07_Normal_Stairs_up_T02       |           392   |           100   |       18.98 |            0 |           0 |
| S07_Normal_Stairs_up_T03       |           391.9 |           100   |       18.96 |            0 |           0 |
| S07_Normal_Running_T01         |           392.3 |           100   |       23.98 |            0 |           0 |
| S07_Normal_Sitting_T01         |           392.1 |           100   |       33.96 |            0 |           0 |
| S07_Normal_Sitting_T02         |           392.2 |           100   |       33.86 |            0 |           0 |
| S07_Normal_Sitting_T03         |           392.3 |            99.9 |       33.96 |            0 |           0 |
| S07_Normal_Stairs_down_T01     |           392.3 |           100   |       18.96 |            0 |           0 |
| S07_Normal_Stairs_down_T02     |           392.1 |           100   |       18.98 |            0 |           0 |
| S07_Normal_Stairs_down_T03     |           392.1 |           100   |       18.96 |            0 |           0 |
| S07_Normal_Standing_T01        |           392.2 |           100   |       33.96 |            0 |           0 |
| S07_Normal_Standing_T02        |           392.2 |            99.9 |       33.98 |            0 |           0 |
| S07_Normal_Standing_T03        |           392.4 |            99.9 |       33.96 |            0 |           0 |
| S07_Normal_Walking_T01         |           392.3 |           100   |       33.96 |            0 |           0 |
| S07_Normal_Walking_T02         |           392.4 |           100   |       33.96 |            0 |           0 |
| S07_Normal_Running_T02         |           392.2 |           100   |       23.86 |            0 |           0 |
| S07_Normal_Running_T03         |           392.5 |           100   |       23.96 |            0 |           0 |
| S07_Normal_Walking_T03         |           392.5 |           100   |       33.96 |            0 |           0 |
| S05_Normal_Sitting_T01         |           392.4 |           100   |       33.96 |            0 |           0 |
| S05_Normal_Sitting_T02         |           392.5 |           100   |       33.96 |            0 |           0 |
| S05_Normal_Mixed_up_T01        |           391.4 |            99.8 |      293.56 |            0 |           0 |
| S05_Normal_Stairs_up_T01       |           392.6 |           100   |       23.98 |            0 |           0 |
| S05_Normal_Stairs_up_T02       |           392.7 |           100   |       23.96 |            0 |           0 |
| S05_Normal_Standing_T01        |           392.3 |           100   |       33.98 |            0 |           0 |
| S05_Normal_Standing_T02        |           392.4 |            99.9 |       33.96 |            0 |           0 |
| S05_Normal_Walking_T01         |           392.2 |            99.9 |       33.98 |            0 |           0 |
| S05_Normal_Walking_T02         |           392.4 |           100   |       34    |            0 |           0 |
| S05_Normal_Stairs_down_T01     |           391.9 |           100   |       18.98 |            0 |           0 |
| S08_Normal_Sitting_T01         |           392.1 |           100   |       33.96 |            0 |           0 |
| S08_Normal_Sitting_T02         |           392.1 |           100   |       33.96 |            0 |           0 |
| S08_Normal_Sitting_T03         |           391.8 |           100   |       33.98 |            0 |           0 |
| S08_Normal_Standing_T01        |           392   |            99.9 |       33.98 |            0 |           0 |
| S08_Normal_Standing_T02        |           392   |           100   |       33.96 |            0 |           0 |
| S08_Normal_Standing_T03        |           392.1 |            99.9 |       33.98 |            0 |           0 |
| S08_Normal_Walking_T01         |           391.5 |           100   |       33.86 |            0 |           0 |
| S08_Normal_Walking_T02         |           392.1 |           100   |       33.96 |            0 |           0 |
| S08_Normal_Walking_T03         |           392   |            99.9 |       33.98 |            0 |           0 |
| S08_Normal_Stairs_up_T01       |           392.2 |           100   |       18.96 |            0 |           0 |
| S08_Normal_Stairs_up_T02       |           392.5 |           100   |       18.98 |            0 |           0 |
| S08_Normal_Stairs_up_T03       |           392.3 |           100   |       18.98 |            0 |           0 |
| S08_Normal_Running_T01         |           391.8 |           100   |       23.86 |            0 |           0 |
| S08_Normal_Running_T02         |           392.1 |           100   |       23.98 |            0 |           0 |
| S08_Normal_Stairs_down_T01     |           392.2 |            99.9 |       18.96 |            0 |           0 |
| S08_Normal_Stairs_down_T02     |           392.1 |           100   |       18.96 |            0 |           0 |
| S08_Normal_Stairs_down_T03     |           392.2 |           100   |       18.96 |            0 |           0 |
| S08_Normal_Running_T03         |           392.2 |           100   |       23.98 |            0 |           0 |


NaNs before/after: 0/0; duplicate or out-of-order timestamps repaired: 44 (S05/S06 files).

![qc](figures/01_qc_rates.png)

## 2. Windowing and calm-segment rule

Rule: keep a window only if >= 50% of its samples lie in the nominal event segment [2.0 s, T-2.0 s]; others are dropped.

Generated 3663 windows, kept 2924, dropped 739 (20.2%): {'calm': 489, 'cap': 250}. 'cap' = per-recording cap (max_windows_per_recording) that stops the 294 s multi-activity Normal session from dominating.

|   min_event_fraction |   total |   kept |   dropped |   pct_dropped |
|---------------------:|--------:|-------:|----------:|--------------:|
|                 0.25 |    3663 |   3140 |       523 |          14.3 |
|                 0.5  |    3663 |   2924 |       739 |          20.2 |
|                 0.75 |    3663 |   2690 |       973 |          26.6 |
|                 1    |    3663 |   2474 |      1189 |          32.5 |


Kept windows per subject x class:

| subject_id   |   Forced |   Normal |   Struggle |   All |
|:-------------|---------:|---------:|-----------:|------:|
| S01          |      154 |      nan |        151 |   305 |
| S02          |      150 |      nan |        150 |   300 |
| S03          |      153 |      nan |        150 |   303 |
| S04          |      150 |      nan |        150 |   300 |
| S05          |      150 |      276 |        150 |   576 |
| S06          |      150 |      nan |        150 |   300 |
| S07          |      nan |      420 |        nan |   420 |
| S08          |      nan |      420 |        nan |   420 |
| All          |      907 |     1116 |        901 |  2924 |


Normal windows by source (recorded Normal vs relabelled pure-calm windows of Struggle/Forced recordings):

| subject_id   |   recorded |   All |
|:-------------|-----------:|------:|
| S05          |        276 |   276 |
| S07          |        420 |   420 |
| S08          |        420 |   420 |
| All          |       1116 |  1116 |


![timing](figures/02_event_profile.png)

![counts](figures/03_window_counts.png)

## 3. Augmentation examples

![aug](figures/04_aug_examples_per_class.png)

![each](figures/05_aug_each_transform.png)

## 4. Class balance before/after augmentation (training side of each LOSO fold, seed 0)

| condition   | cls      |   before |   added |   after |   shortfall |
|:------------|:---------|---------:|--------:|--------:|------------:|
| aug_x2      | Forced   |    755.8 |   783.5 |  1539.3 |           0 |
| aug_x2      | Normal   |    720   |   819.3 |  1539.3 |           0 |
| aug_x2      | Struggle |    750.8 |   788.5 |  1539.3 |           0 |
| aug_x3      | Forced   |    755.8 |  1553.2 |  2309   |           0 |
| aug_x3      | Normal   |    720   |  1589   |  2309   |           0 |
| aug_x3      | Struggle |    750.8 |  1558.2 |  2309   |           0 |


![balance](figures/06_class_balance.png)

## 5. Baseline: random forest, paired leave-one-subject-out

Each fold holds out one threat subject (S01-S06) and one Normal subject (same person if they have Normal data, else a Normal-only person). Neither is ever in training. `macroF1_3class` = Struggle/Forced/Normal; `binary_macro_f1`, `threat_recall`, `normal_recall` = Normal vs (Struggle or Forced).

| held-out threat subject   | held-out Normal subject   |
|:--------------------------|:--------------------------|
| S01                       | S07                       |
| S02                       | S08                       |
| S03                       | S07                       |
| S04                       | S08                       |
| S05                       | S05                       |
| S06                       | S07                       |


| condition   |   macroF1_3class |   std_over_seeds |   binary_macro_f1 |   threat_recall |   normal_recall |   normal_recall_recorded |   normal_recall_calm |
|:------------|-----------------:|-----------------:|------------------:|----------------:|----------------:|-------------------------:|---------------------:|
| aug_x2      |            0.591 |            0.003 |             0.724 |           0.853 |           0.64  |                    0.64  |                  nan |
| aug_x3      |            0.592 |            0.005 |             0.725 |           0.854 |           0.64  |                    0.64  |                  nan |
| none        |            0.591 |            0.002 |             0.723 |           0.851 |           0.639 |                    0.639 |                  nan |


3-class macro-F1 per fold (mean over seeds):

| test_subject   |   aug_x2 |   aug_x3 |   none |
|:---------------|---------:|---------:|-------:|
| S01            |    0.663 |    0.666 |  0.661 |
| S02            |    0.589 |    0.588 |  0.591 |
| S03            |    0.732 |    0.728 |  0.73  |
| S04            |    0.597 |    0.596 |  0.596 |
| S05            |    0.476 |    0.478 |  0.467 |
| S06            |    0.487 |    0.495 |  0.503 |


![baseline](figures/07_baseline_macroF1.png)
