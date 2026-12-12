# Findings so far (what was tested, what it showed)

## 1. Augmentation does not help the random-forest baseline
Same macro-F1 with and without augmentation in every setup tried (e.g. 3-class 0.546 vs 0.546/0.548; Struggle/Forced
only 0.662 vs 0.661). Differences are inside seed noise.

## 2. Normal vs threat is weak with current data and features
Paired leave-one-subject-out (3-class, recorded Normal from S05/S07/S08 only, pocket placement):
binary Normal-vs-threat macro-F1 ~0.71, threat recall ~0.79, Normal recall ~0.69. Per fold the pattern is extreme:
S01-S04 threat recall ~1.0, S05 0.20, S06 0.46.

## 3. Using the calm start/end of Struggle/Forced recordings as Normal does NOT work (tested, then switched off)
Config option `windowing.calm_policy: normal` (pure-calm windows, <=10 % in event). Test (outputs/phone_check.csv):
- phone-matched control (Normal and threat from the SAME recordings, balanced class weights): threat recall 0.98 but
  calm-Normal recall only 0.35.
- split by recording type: calm windows of Struggle recordings are flagged as threat 82 % of the time (recall 0.18);
  of Forced recordings 47 % (recall 0.53).
- Reason: the first ~2 s are not quiet: energy already rises (phone placement, anticipation, walking starts). These
  windows are label-noisy, so they are not a usable Normal class.

## 4. Phone confound is NOT the only problem
Dropping gravity/orientation/bias features (dynamic-only features) or removing the cross-phone Normal data did not make
the separation better, so the weak result is not just "the model recognises the phone". It remains a risk
(S05/S07/S08 used the ~392/100 Hz phone, most others 50 Hz native).

## Not tested
CNN/LSTM (PyTorch/TensorFlow not installed; PyTorch host blocked), public datasets (download hosts blocked here),
longer windows, other feature sets.

## 5. UCI HAR as extra Normal training data: no gain (outputs/external_har_experiment.csv)
8,355 UCI HAR windows (30 subjects, waist-worn, converted to m/s^2). Adding 0/500/1500/3000 of them to each fold's
training set (test sets are always our own recordings): Normal-vs-threat macro-F1 0.712 / 0.713 / 0.713 / 0.711 (full
features), 0.709 -> 0.721 with dynamic-only features (small trade of threat recall for Normal recall). A forest tells UCI HAR
windows from our recorded Normal with 0.96 balanced accuracy on unseen people: different placement/phone, so it
adds little for our domain.

## 6. CNN / LSTM (TensorFlow, 25 fixed epochs, 1 seed) are not better than the random forest (outputs/nn_results.csv)
Normal-vs-threat macro-F1: RF 0.712; LSTM 0.687 (no aug) / 0.700 (aug x2); CNN 0.641 / 0.646. Augmentation effect on the
LSTM is +0.013 (binary) / +0.037 (3-class) with mixed per-fold sign, single seed: not conclusive.

## 7. Where the errors are
- Recorded Normal windows flagged as threat: walking 57-100 %, stairs (S08) 97 %; running, sitting, standing mostly fine.
- Hypothesis "Forced Movement is the problem" was TESTED AND REJECTED: Struggle-vs-Normal macro-F1 0.69, Forced-vs-Normal
  0.745, combined 0.72. Both threat types are about equally hard against Normal with the current data.
- Folds that use S08 as the Normal test person (S02, S04) are consistently the weakest Normal recall (~0.52);
  S05's own threat windows are mostly missed (threat recall ~0.2). These two people drive the averages down.

## Bottom line
With 6 threat subjects and 3 pocket-Normal people, window-level Normal-vs-threat separation is ~0.7 macro-F1 regardless of model
(RF/CNN/LSTM), augmentation, extra public data, or class framing. The limiting factor is the amount and diversity of
same-phone/same-pocket Normal and threat data, not the model. Report these as preliminary leave-one-subject-out results
with the limitations stated (scope document LM-3 allows narrowing the generalisability claim).

## 8. Phone orientation in the pocket is inconsistent, and it is a shortcut (outputs/figures/08-09, invariant_features_experiment.csv)
Mean accelerometer y (gravity direction in the phone frame), median per subject:
S01 +8.0, S02 +8.3, S03 +7.7, S04 +8.3 (one orientation) vs S05 -9.5, S06 -9.8 and ALL recorded Normal (S05 -8.6,
S07 -10.3, S08 -9.7) (flipped orientation). So "y positive => threat, y negative => Normal" is a near-perfect shortcut
in training, which explains why S05 (flipped) threat windows were mostly missed and why folds with S01-S04 had threat
recall ~1.0.
Fix tested (no re-recording needed): rotation-invariant features (motion along vs across gravity; `baseline.features: invariant`).
Normal-vs-threat macro-F1 0.712 -> 0.723, 3-class 0.544 -> 0.591, S05 threat recall 0.24 -> 0.60 (S05 F1 0.45 -> 0.64).
Other folds ~unchanged: the remaining weakness is walking/stairs (esp. S08) being flagged as threat.
Other motion-energy observations: S05 threat recordings are weaker than the others (Forced accel dynamic RMS 1.28 vs 2.1-3.8;
Struggle 1.90 vs 2.3-4.6); S07's Normal walking is much more energetic (accel dyn RMS 5.9) than S08's (2.5).
Also relevant to the thesis: the guide's orientation rule ("screen toward the leg, top pointing up") was not followed
consistently; say so in the limitations.

## 9. Limitations to state in the thesis
- Phone orientation in the pocket was inconsistent (gravity on y: about +8 for S01-S04, about -9.5 for S05, S06 and all Normal recordings). Rotation-invariant features reduce but do not remove this.
- S05's threat movements are weaker than the other subjects' (threat recall 0.24 with raw features, 0.60 with invariant features).
- Normal comes from 3 people (S05, S07, S08); S02's hand-held Normal is held aside.
- Final RF (invariant features): 3-class macro-F1 0.591, binary Normal-vs-threat 0.723, with or without augmentation (aug_x2 0.591, aug_x3 0.592, none 0.591), so augmentation gives no measurable gain.

---
# Session 2 (2026-12-05, local CLI): Fall class, MobiAct, placement, final model

Setup check first: on the local machine `src.preprocess` reproduced `outputs/qc_table.csv` exactly (226 recordings), and all 10 tests pass.

## 10. MobiAct falls as the 4th class (src/ingest_mobiact.py, outputs/mobiact_falls_qc.csv)
- MobiAct v2.0 "Annotated Data": accel (m/s^2, with gravity) + gyro (rad/s) on one timestamp axis, ~200 Hz, a label on every row, phone in trouser pocket.
- 767 fall recordings (FOL 192, FKL 192, BSC 191, SDL 192) from 64 people (named M01-M67 so they never clash with S01-S08). Every recording is STD -> fall -> LYI; fall segment 1.1-5.3 s (median 2.3 s). No NaNs, no timestamp problems.
- Resampled to 50 Hz with the same filter/interpolation as own data. The impact peak lies inside the labelled fall segment in 767/767 recordings.
- Same window rule (>= 50 % of the window inside the fall): 1,880 Fall windows, every recording gives at least one.
- Orientation: gravity on +y before the fall in 692/767 recordings (opposite to all own Normal, same as S01-S04).

## 11. Fall alone looks perfect but learns "any posture change" (src/fall_experiment.py, outputs/fall_experiment_log.txt)
Folds: the 6 paired LOSO folds over own people + MobiAct people in 6 fixed groups (fold k also holds out group k). RF, invariant features, 3 seeds.
- 4-class macro-F1 0.675, own 3-class 0.577 (was 0.591 without Fall), Fall recall 0.995.
- Orientation is NOT what drives Fall: recall 0.995 (+y phones) vs 0.999 (others); a gravity-only probe separates Fall at 0.88 balanced accuracy, so the shortcut exists, but invariant features do not use it.
- Dataset check on MobiAct everyday activities of held-out people: sitting down 97 %, standing up 98 %, car step-in 81 % / step-out 72 % predicted **Fall**. Cause: own Normal has no posture transitions (only still sitting/standing). Only 15 % of MobiAct walking predicted Normal (64 % Forced): own Normal is too narrow (3 people).

## 12. MobiAct everyday activities as extra Normal training data (outputs/fall_experiment_adl_log.txt)
Windows spread evenly over 11 activities, only from people in the fold's training set.

| added windows | 0 | 1000 | 3000 |
|---|---|---|---|
| sitting down -> Fall | 0.97 | 0.07 | 0.01 |
| MobiAct everyday -> Normal | 0.33 | 0.95 | 0.99 |
| own Normal recall | 0.64 | 0.73 | 0.76 |
| Struggle recall | 0.54 | 0.47 | 0.42 |
| Forced recall | 0.62 | 0.55 | 0.48 |
| Fall recall | 0.995 | 0.96 | 0.93 |
| own 3-class macro-F1 | 0.577 | 0.569 | 0.543 |

Fixes the false Fall alarms on posture changes, but more MobiAct Normal pulls own threat windows towards Normal. 1000 chosen as the compromise.

## 13. Own Normal was recorded in a shalwar-kameez pocket (placement mismatch)
- The user confirmed the Normal recordings were made wearing shalwar kameez (loose side pocket), including S08. Struggle/Forced follow the guide (right front trouser pocket) - assumed, not yet confirmed. S08's stairs/walking are much calmer than S05/S07's despite the same garment (S08 running still spins), so how much the phone moves in a kameez pocket varies by person and pocket.
- Evidence in the data: mean |gyro| on stairs 14.3 (S05), 11.8 (S07) vs 1.7 (S08) and 1.3-1.7 in MobiAct; running 15.5 (S07), 14.5 (S08) vs jogging 2.9 in MobiAct; single readings up to ~30 rad/s. The phone spins/swings in the loose pocket. 262 of 1,116 own Normal windows have mean |gyro| > 5 rad/s.
- Re-recording is not possible. Fixes tested without re-recording (src/placement_experiment.py, outputs/placement_experiment_log.txt; identical test set, std over seeds <= 0.003):

| setup | 4-class F1 | own 3-class F1 | Normal vs threat | Struggle rec | Forced rec |
|---|---|---|---|---|---|
| A current (accel+gyro, +1000 MobiAct) | 0.663 | 0.569 | 0.787 | 0.469 | 0.545 |
| B accelerometer-only features | 0.633 | 0.543 | 0.771 | 0.445 | 0.491 |
| C spinning Normal windows removed from training | 0.627 | 0.519 | 0.721 | 0.480 | 0.541 |

Neither helps: the gyro carries real threat information (B), and without spinning windows in training the kameez running/stairs test windows are called threats (C: their Normal recall 0.87 -> 0.41). The mismatch cannot be fixed in code; it is a data limitation.

## 14. Class weights and the chosen setup "D" (outputs/placement_experiment_classweight_log.txt)

| setup | 4-class F1 | own 3-class F1 | Normal vs threat | Struggle | Forced | Normal | Fall | everyday -> threat | walking -> threat |
|---|---|---|---|---|---|---|---|---|---|
| A (no class weights) | 0.663 | 0.569 | 0.787 | 0.469 | 0.545 | 0.733 | 0.958 | 0.021 | 0.089 |
| **D class_weight=balanced** | **0.678** | **0.587** | **0.792** | **0.528** | **0.593** | 0.688 | 0.961 | 0.041 | 0.168 |
| E balanced_subsample | 0.667 | 0.573 | 0.787 | 0.487 | 0.559 | 0.716 | 0.959 | 0.027 | 0.115 |

D chosen by the user: higher threat recall matters more for a safety app; motion never sends an SOS alone (audio fusion, Module 5, and the confirmation window, Module 6, filter false alarms). D helps the weakest people most (own 3-class F1: S05 0.39 -> 0.47, S06 0.33 -> 0.41).

## 15. Final model (src/train_final.py, config `final_model`, models/motion_rf_v1/)
Random forest (300 trees, min_samples_leaf 2, class_weight balanced) on 68 invariant features of 2 s x 50 Hz x 6-channel windows, trained on ALL data: Struggle 901, Forced 907, Normal 2,116 (1,116 own + 1,000 MobiAct everyday), Fall 1,880 (MobiAct). Saved as model.joblib (6.4 MB) with model_card.json (input spec, classes, training counts, CV scores, limitations). Reload check: identical predictions. Expected performance = the cross-validated numbers of setup D above, not the training accuracy (0.998).
Open issue: the proposal specifies a multiclass LSTM (FR-2.1) deployed with TFLite (FR-2.4); a random forest cannot be converted to TFLite directly. CNN/LSTM under setup D: see section 16.

## 16. CNN / LSTM under setup D (src/nn_final_experiment.py, outputs/nn_final_log.txt)
Same data, folds and test windows as RF setup D; input = 6 rotation-invariant channels (100 x 6), training-fold standardisation,
balanced class weights, 25 fixed epochs, 3 seeds.

| | RF (D) | CNN | LSTM |
|---|---|---|---|
| 4-class macro-F1 | 0.678 | **0.695** | 0.687 |
| own 3-class macro-F1 | 0.587 | **0.623** | 0.615 |
| Normal vs threat | 0.792 | **0.812** | 0.808 |
| Struggle / Forced recall | 0.528 / 0.593 | 0.541 / 0.669 | 0.518 / 0.637 |
| own Normal recall | 0.688 | 0.721 | **0.743** |
| Fall recall | **0.961** | 0.919 | 0.901 |
| S05 / S06 own 3-class F1 | 0.47 / 0.41 | 0.57 / 0.48 | 0.52 / 0.46 |
| MobiAct everyday -> threat | **0.041** | 0.079 | 0.085 |
| MobiAct walking -> threat | **0.168** | 0.304 | 0.230 |
| MobiAct sitting down -> Fall | **0.073** | 0.394 | 0.151 |
| std over seeds (4-class F1) | 0.001 | 0.007 | 0.018 |

With orientation-proof input the networks now beat the RF on own people (the earlier raw-input CNN/LSTM did not), but they
false-alarm about twice as often on MobiAct everyday activities and detect fewer falls. The LSTM varies more between seeds.
TFLite: converting the LSTM with default converter settings FAILED (TensorListReserve needs a static element shape) - a known
issue with Keras LSTMs, normally solved by exporting with a fixed batch size / unrolled LSTM or Select TF ops; not yet verified.

## 17. Additional limitations to state in the thesis
- Placement mismatch: own Normal in a loose shalwar-kameez pocket, threats in a trouser pocket; not fixable without re-recording (section 13).
- Fall and part of Normal come from MobiAct (different phone, people and country); Fall is never recorded with own phones.
- Motion alone flags about 17 % of ordinary MobiAct walking windows as Struggle/Forced (setup D); the system relies on audio fusion and the confirmation window to suppress these.
- Remaining Fall false alarms come mostly from getting into a car (about 20 % of car step-in windows).
- S05 and S06 remain the weakest folds in every setup (own 3-class F1 0.47 / 0.41 with D).

## 18. Deployment model: LSTM exported to TFLite (src/train_final_lstm.py, config `final_lstm`, models/motion_lstm_v1/)
Chosen by the user (2026-12-05): LSTM, matching the proposal (FR-2.1, FR-2.4); the RF (models/motion_rf_v1) stays as backup/comparison.
Trained on ALL setup-D data (same counts as section 15), 25 epochs, seed 0, balanced class weights.
`motion_lstm.tflite` (323 kB): input (1, 100, 6) float32 RAW window [ax, ay, az m/s^2 with gravity, gx, gy, gz rad/s] at 50 Hz;
output (1, 4) probabilities [Struggle, Forced, Normal, Fall]. The invariant-channel transform and standardisation are inside the model.
Built-in TFLite ops only (no Flex). Export needed an unrolled LSTM with batch 1 via from_keras_model; two other routes failed
(run-time READ_VARIABLE error; NaN outputs) - recorded in model_card.json.
Equivalence check on 800 windows: TFLite and the Python pipeline agree on the predicted class 100 %, max probability difference 1.1e-5.
The app still has to deliver evenly spaced 50 Hz windows in these units (and ideally the same ~20 Hz low-pass); see model_card.json "app_must_provide".

## 19. Planned (written, NOT yet run on the real data): stream-level alerting without new recordings (src/motion_stream_experiment.py)
Question: how many real threats/falls raise an alarm, and how many false alarms per hour of everyday motion, when the app sees one
window per second? Window-level F1 does not answer this. Training is identical to setup D (RF) / section 16 (CNN, LSTM).
New evaluation: every held-out recording is replayed as a stream of ALL its windows (own recordings incl. calm edges and capped
windows; MobiAct falls incl. standing before / lying after; MobiAct everyday recordings in full). Settings compared:
model (rf, cnn, lstm, cnn+lstm, rf+cnn+lstm mean), trailing mean over 1 or 3 windows, alarm rule 1-of-1 / 2-of-3 / 3-of-3,
threshold on p(not Normal) (argmax, 0.5-0.9), 10 s refractory. Selection is nested over the 6 folds (chosen on 5, scored on the
6th) under false-alarm budgets of 60, 20 and 6 per hour; the pooled held-out numbers are the ones to quote.
The window-level table must reproduce sections 14/16 (sanity check). Held-out per-window probabilities are saved
(outputs/motion_stream_oof.npz, motion_stream_oof_table.csv.gz) so the analysis can be redone without the data (--from-oof).
Status 2026-12-12: code + 8 tests on synthetic recordings (tests/test_motion_stream.py, incl. an end-to-end RF/CNN/LSTM run)
pass; the laptop that wrote it has no motion data. Run: python -m src.motion_stream_experiment  (about 1-2 h, 3 seeds).
