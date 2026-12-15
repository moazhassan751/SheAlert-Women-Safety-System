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

## 19. Smoothing over consecutive windows (src/smoothing_experiment.py, outputs/smoothing_log.txt)
Question: does averaging the LSTM's probabilities over the last k windows (causal, 1 window = 1 s step; what the app can do) help?
Same setup D, folds, data and LSTM as section 16 (LSTM only, 3 seeds, fixed 25 epochs). k = 1 reproduces section 16 (4-class F1 0.687).
Windows count as consecutive only when their starts differ by the stride (50); a gap or a new recording restarts the average.

| | k=1 | k=2 | k=3 | k=5 | k=8 |
|---|---|---|---|---|---|
| 4-class macro-F1 | 0.687 | 0.701 | 0.707 | 0.709 | 0.709 |
| own 3-class macro-F1 | 0.615 | 0.621 | 0.625 | 0.626 | 0.626 |
| Normal vs threat macro-F1 | 0.808 | 0.820 | 0.823 | 0.821 | 0.819 |
| recall Struggle / Forced | 0.518 / 0.637 | 0.523 / 0.634 | 0.533 / 0.643 | 0.544 / 0.645 | 0.550 / 0.644 |
| recall Normal / Fall | 0.743 / 0.901 | 0.756 / 0.944 | 0.754 / 0.954 | 0.752 / 0.956 | 0.751 / 0.956 |

- Gain is modest (+0.02 macro-F1, about one seed standard deviation of 0.014-0.018) but consistent: 5 of 6 test people improve. S06 gets slightly worse at k >= 3 (0.576 -> 0.554 at k = 8).
- Most of the gain is reached at k = 3; Fall recall improves most (0.90 -> 0.95). Struggle recall stays weak (0.52 -> 0.54).
- Limitation of this run: the MobiAct everyday windows had been thinned to <= 40 per recording, so long activities (walking) were not consecutive and were never smoothed (the unchanged 23.0 % walking figure is an artefact). Section 20 fixes this.

## 20. Continuous everyday activity: false alarms with and without smoothing (src/continuous_check.py, outputs/continuous_log.txt)
Same models, but the held-out people's MobiAct everyday recordings are windowed WITHOUT the 40-window cap (53,294 windows = 14.8 h per seed).
An alert = top class Struggle/Forced (or Fall) for >= 3 windows in a row. Walking, pooled over 3 seeds:

| | k=1 | k=3 | k=5 |
|---|---|---|---|
| walking windows flagged as threat | 23.0 % | 20.6 % | 18.9 % |
| false threat alerts per hour of walking | 69.6 | 48.4 | 28.4 |

- All everyday activity pooled: threat alerts per hour 28.5 / 23.6 / 16.3; windows flagged 10.4 / 8.9 / 8.1 %.
- Walking errors persist for stretches (a person's gait keeps looking like a struggle), so averaging removes only short blips.
- Stairs up ~17-20 threat alerts/h; car step-in/out (CSI, CSO) 80+ threat and 100+ Fall alerts/h (short recordings, so noisy). Standing 0.6 %, sitting 0.1 %, jumping 0.6 % of windows flagged.
- With the "3 in a row" rule on top, smoothing can INCREASE Fall alerts (e.g. sitting down on a chair 6.8 -> 18.8 per hour): it turns one-off blips into longer runs. Alert rule and smoothing must be designed together.
- The probabilities of sections 19 and 20 come from identical models (max difference 1e-6, CSV rounding), so the two result files can be combined.

## 21. Operating point: threat detection against false alerts (src/operating_point.py, outputs/operating_point_log.txt)
Alert = smoothed threat score P(Struggle)+P(Forced) >= theta. Detection = share of own Struggle/Forced recordings (180 per seed) with at least one alert
in the event (lenient: any alert in the ~10 s event). False alerts = alert starts per hour of everyday activity. For each held-out fold, theta was chosen
as the lowest value meeting a false-alert target on the OTHER folds only. Pooled over 6 folds x 3 seeds, k = 3:

| target false alerts/h | actual false alerts/h (everyday) | recordings detected | Struggle | Forced | own Normal (kameez) false/h |
|---|---|---|---|---|---|
| 20 | 23.6 | 81 % | 83 % | 79 % | 80.8 |
| 10 | 11.4 | 69 % | 67 % | 72 % | 49.0 |
| 5 | 7.2 | 62 % | 53 % | 70 % | 35.9 |
| 2 | 4.3 | 57 % | 47 % | 66 % | 24.2 |
| 1 | 2.7 | 56 % | 46 % | 66 % | 22.7 |

- k = 1 cannot go below ~16 false alerts/h even at theta = 0.99 (probabilities saturate near 1; grid stops at 0.99); k = 5 is no better than k = 3.
- Targets are exceeded in practice because thresholds chosen on other people do not transfer exactly. Std over seeds of the detection rate: 0.02-0.07.
- Conclusion: **no good operating point for the motion model alone.** About 7 false alerts/h (one per ~8 min of everyday activity) buys 62 % detection.
  The motion score is a signal for the fusion engine (smoothed score, k = 3, threshold as a parameter), not an alarm.
- Caveats: the 14.8 h of everyday data is mostly walking and standing (a real day has more idle time, so real per-hour rates are probably lower);
  own Normal (kameez pocket) is much worse than MobiAct (trouser pocket), consistent with the placement mismatch in section 13; only 6 threat people, all in trousers.
- Confirmed by the user (2026-12-05): Struggle/Forced recordings S01-S06 were in trousers; own Normal in a kameez pocket.

## 22. Alarm rules, model averages and nested selection on full streams (src/motion_stream_experiment.py, outputs/motion_stream_*)
Run 2026-12-12 on the real data, 3 seeds, RF / CNN / LSTM trained exactly as setup D. Every held-out recording replayed as a stream of
ALL its windows (1 s step): 540 own threat recordings (180 x 3 seeds), 2,301 MobiAct falls incl. standing before / lying after, and
48.5 h of everyday motion (own kameez Normal + full MobiAct everyday recordings). Alarm = p(not Normal) passes the rule; 10 s refractory.
Detection = any alarm in the recording (a little more lenient than section 21, which counts only alarms inside the event).

Sanity check (window level, same test windows as setup D): LSTM 0.686 / 0.611 / 0.808 (section 16: 0.687 / 0.615 / 0.808);
RF 0.669 / 0.576 / 0.790 (section 14: 0.678 / 0.587 / 0.792, about 0.01 lower, not explained).
Window level, averages: RF+CNN+LSTM 4-class 0.708, Normal-vs-threat 0.824, Fall recall 0.952 (LSTM alone 0.686 / 0.808 / 0.915).

Stream level, NESTED (setting chosen on 5 folds, scored on the 6th, pooled):
| setting | threats caught | falls caught | false alarms/h MobiAct everyday | own Normal (kameez) |
|---|---|---|---|---|
| today: LSTM, every non-Normal window | 98.7 % | 100 % | 147 | 225 |
| budget 6/h, any model (chosen: RF averaged over 3 seeds, p >= 0.9, single window) | **69.4 %** | **96.1 %** | **4.6** | 65.5 |
| budget 20/h, any model | 73.9 % | 95.5 % | 18.8 | 98.3 |
| budget 6/h, CNN/LSTM family only (Android TFLite-able) | 66.7 % | 60.9 % | 5.4 | 30.2 |
| budget 20/h, CNN/LSTM family only | 78.9 % | 86.6 % | 16.5 | 69.3 |
| budget 6/h, LSTM alone (today's TFLite model, only the rule tuned) | 71.7 % | 57.8 % | 3.8 | 29.0 |
| budget 20/h, LSTM alone | 81.7 % | 79.3 % | 14.8 | 65.5 |

- The alarm RULE is the big lever: today's every-window rule gives about 150 false alarms/h; a tuned rule gives 5-20.
- At a low false-alarm budget the seed-averaged RF at a high threshold is the best overall: it keeps falls (96 %) because it needs no smoothing.
  The LSTM alone (Android TFLite) is close on threats (72 %) and has fewer own-Normal false alarms (29/h) but catches fewer falls (58 %).
  (Correction 2026-12-12: an earlier version of this table double-weighted the seed-averaged models in the CNN/LSTM and LSTM rows;
  the "any model" rows were not affected.)
- Per held-out person it is uneven: at the 6/h budget S05 and S06 get 10-20 % of their threats (the weak people of sections 8 and 17).
- Own kameez Normal still has many false alarms (24-98/h): the placement mismatch of section 13; not fixable without new recordings.
- Compared with section 21 (62 % at 7.2/h): somewhat higher detection at fewer MobiAct false alarms, plus falls, but more own-Normal false
  alarms; definitions differ slightly (see above), so treat it as "similar or a little better", not a clear win.
- Decision: the motion model stays a FUSION signal, not an alarm. Laptop prototype (Python): RF, 3 seeds averaged (models/motion_rf_v2),
  vote "motion agrees" when p(not Normal) >= 0.9. Android: the existing LSTM TFLite with a tuned rule is a reasonable choice (72 % threats,
  58 % falls at 3.8/h on MobiAct); porting the RF would add falls; decide when the app is built.
- A selection bug was found and fixed during the run (when no setting met the budget, the noisiest was picked instead of the quietest); the
  numbers above are after the fix. Held-out predictions are committed (motion_stream_oof.npz, 4 MB): re-analyse with --from-oof.

## 23. LSTM autoencoder (the originally proposed anomaly detector) against the classifiers - the panel's concern tested
Same folds, data, streams and nested selection as section 22. Autoencoder: LSTM(64) -> Dense(32) -> RepeatVector -> LSTM(64) -> Dense(6),
trained per fold ONLY on that fold's Normal training windows (own Normal + 1000 MobiAct everyday), 25 epochs, 3 seeds. Alarm score = share of
the training Normal windows with a lower reconstruction error (0.99 = rarer than 99 % of normal training windows); thresholds up to 0.99 allowed.

| nested held-out | budget 60/h: threats / falls / FA/h | budget 20/h | budget 6/h |
|---|---|---|---|
| **LSTM autoencoder** | 30.0 % / 6.5 % / 47.3 | 18.5 % / 0.2 % / 19.0 | 1.7 % / 0 % / 4.6 |
| LSTM classifier (today's model) | 89.3 % / 97.5 % / 55.8 | 81.7 % / 79.3 % / 17.3 | 71.7 % / 57.8 % / 5.1 |
| best classifier (any) | 94.6 % / 99.9 % / 57.5 | 73.9 % / 95.5 % / 22.7 | 69.4 % / 96.1 % / 7.6 |
(FA/h = everyday motion, own Normal + MobiAct. Window level, Normal-vs-threat macro-F1: autoencoder 0.353, LSTM classifier 0.808.)

Why it fails here: its "unusual" score is about the same for threats (median 0.54) as for everyday motion (0.55) and own Normal (0.55), and
LOWER for falls (0.23). Our Normal data contains running (0.94) and stairs (0.79), which are more vigorous than most struggles, so the
autoencoder learns "vigorous = normal". It also cannot say WHICH threat it saw (struggle, forced movement or fall).
Conclusion: the panel's concern is confirmed with numbers. At any false-alarm level the multi-class LSTM catches 3-40 times more threats
and almost all falls; the autoencoder is rejected. Adding it to the candidate pool did not change any choice of section 22, and the two
extra thresholds (0.95, 0.99) did not change the section 22 result either.

## 24. Data augmentation for the forest and the LSTM (src/motion_aug_experiment.py, outputs/motion_aug/)
Same folds, data, streams, alarm rules and nested selection as section 22; only the TRAINING side changes. Each training window
gets 2 augmented copies (jitter, scaling, magnitude warp, time warp, time shift re-cropped from the window's own training recording,
window slice; `config.yaml` augment block; `rf_augstrong` = stronger settings). Copies are made only from the fold's training
windows; held-out people and their recordings are never touched. Rotation is not used (the inputs are rotation-invariant).
Checks (`motion_aug_checks.json`): the stream table is identical to section 22, and the plain forest retrained by this script
reproduces the saved section-22 forest (max difference 0.00024, float16 rounding). 3 seeds each; 8 tests (`tests/test_motion_aug.py`).

| nested held-out (setting chosen on the other 5 people) | 6 FA/h budget: threats / falls / everyday FA/h | 20 FA/h budget |
|---|---|---|
| forest, no augmentation (section 22, motion_rf_v2) | 69.4 % / 96.1 % / 7.6 (MobiAct 4.6, own kameez Normal 65.5) | 73.9 % / 95.5 % / 22.7 |
| forest, augmented | 62.8 % / 92.2 % / 5.9 | 81.3 % / 99.1 % / 20.0 |
| LSTM, no augmentation | 71.7 % / 57.8 % / 5.1 | 81.7 % / 79.3 % / 17.3 |
| **LSTM, augmented** | **81.7 % / 94.5 % / 5.2** (MobiAct 3.7, own kameez Normal 34.0) | **90.0 % / 99.1 % / 16.2** |

Paired check on the same held-out recordings (95 % bootstrap over recordings, `motion_aug_paired.json`):
- LSTM, augmented minus plain, 6/h: threats +10.0 points [+4.4, +15.6], falls +36.8 [+33.2, +40.3], everyday FA no change [-2.8, +2.8]; better for 5 of 6 people.
- Best of all models, with minus without augmentation, 6/h: threats +12.2 [+5.6, +18.9], falls -1.6 [-3.4, +0.3], everyday FA -2.4/h [-4.4, -0.5].
- Forest, augmented minus plain, 6/h: threats -6.7 [-10.7, -3.0] (worse); at 20/h +7.4 [+3.3, +11.7].
- The augmented LSTM is chosen in all 6 held-out folds at 6/h, with the same rule (2 of 3 windows over 0.95) in 5 of them.
  Per person at 6/h: S01 96.7 %, S02 100 %, S03 86.7 %, S04 96.7 %, S05 63.3 %, S06 46.7 % of threats.
- Window level, Normal-vs-threat macro-F1: augmented LSTM x3 seeds 0.849 (plain LSTM 0.811, forest 0.791).

**Inside the fusion system** (`shealert_audio_pipeline/fusion/fusion_study.py --motion-model lstm_aug|rf_aug`, settings chosen on
S01-S03, scored once on S04-S06, simulated pairing): the augmented LSTM's tiered system still MISSES its false-alarm budgets on
validation and gives 1.69 false SOS/h on test (forest 0.04/h, plain LSTM 3.90/h); falls in that setting 1.5 % (forest 94.2 %).
The cause is our own kameez-pocket Normal motion (34 alarms/h for the LSTM at its best motion point), which the fusion study
weights by time. The augmented forest in fusion: 76.7 % scream+struggle, 96.2 % falls, 0.04 false SOS/h, but 1.26 "are you safe"
checks/h against 0.77 for the plain forest; the Standard setting is unchanged (68.4 % vs 68.1 %).

Conclusion: augmentation makes the LSTM the best motion model ON ITS OWN (81.7 % of threats and 94.5 % of falls at about 5 everyday
false alarms per hour, held-out people). It does not yet make the whole app better, because the app must keep false SOS near zero
and the LSTM still fires on everyday kameez motion. The app keeps motion_rf_v2. What would change this: more own everyday (Normal)
recordings in kameez, then re-running the fusion study.
