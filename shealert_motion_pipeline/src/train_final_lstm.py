"""Train the final LSTM (setup D data) on ALL data, export it to TFLite, and check the TFLite model.

Training data = the same as src/train_final.py: own Struggle/Forced/Normal + MobiAct falls + 1000 MobiAct
everyday-activity windows as Normal. Input to the LSTM = 6 rotation-invariant channels, standardised.

Export: one TFLite model that takes a RAW window (1, 100, 6) [ax, ay, az, gx, gy, gz] at 50 Hz and returns the 4 class
probabilities. The invariant-channel transform and the standardisation are inside the TFLite graph, so the app does
not have to re-implement them. Only TFLite built-in ops are allowed (no Flex/Select TF ops, which would need an extra
library on the phone).

Check: the TFLite model is compared with the Python pipeline (numpy invariant channels -> standardise -> Keras) on
800 windows of every class: max probability difference and predicted-class agreement (an equivalence check,
not a performance estimate).

Writes <out_dir>/{model.keras, motion_lstm.tflite, model_card.json}.
Run: python -m src.train_final_lstm
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import copy
import json
from datetime import date

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from .baseline import invariant_channels
from .config import ROOT, load_config
from .fall_experiment import load_adl_windows, load_fall_recs, sample_adl
from .nn_baseline import build_model
from .windowing import load_recordings, make_windows


def tf_invariant_channels(tf, W):
    """TensorFlow version of baseline.invariant_channels (same maths, float32). W: (b, T, 6)."""
    a, g = W[:, :, :3], W[:, :, 3:]
    gv = tf.reduce_mean(a, axis=1, keepdims=True)
    gn = tf.sqrt(tf.reduce_sum(gv * gv, axis=2, keepdims=True)) + 1e-9
    u = gv / gn
    a_along = tf.reduce_sum(a * u, axis=2, keepdims=True)
    av = a_along[:, :, 0] - gn[:, :, 0]
    ah_vec = a - a_along * u
    ah = tf.sqrt(tf.reduce_sum(ah_vec * ah_vec, axis=2))
    g_along = tf.reduce_sum(g * u, axis=2, keepdims=True)
    gyv = g_along[:, :, 0]
    gh_vec = g - g_along * u
    gyh = tf.sqrt(tf.reduce_sum(gh_vec * gh_vec, axis=2))
    amag = tf.sqrt(tf.reduce_sum(a * a, axis=2))
    gmag = tf.sqrt(tf.reduce_sum(g * g, axis=2))
    return tf.stack([av, ah, gyv, gyh, amag, gmag], axis=2)


def export_tflite(tf, model, mu, sd, size):
    """Wrap the trained LSTM into one Keras model raw window -> probabilities and convert with from_keras_model.

    Built as: Input (batch 1) -> Lambda(invariant channels, standardise with training mean/std) -> LSTM(unroll=True)
    -> Dropout -> Dense, with the trained weights copied in. Unrolling + fixed batch avoid a dynamic loop.
    Tried and rejected (kept in the model card): from_concrete_functions on the trained model converts, but the TFLite
    model then fails at run time (READ_VARIABLE inside WHILE), and the unrolled variant from concrete functions
    returns NaN (weights left as uninitialised variables)."""
    L = tf.keras.layers
    mu_c, sd_c = np.asarray(mu, np.float32), np.asarray(sd, np.float32)
    inp = L.Input((size, 6), batch_size=1, name="raw_window")
    z = L.Lambda(lambda w: (tf_invariant_channels(tf, w) - mu_c) / sd_c, name="invariant_standardise")(inp)
    lstm = L.LSTM(model.layers[0].units, unroll=True)
    dense = L.Dense(model.layers[-1].units, activation="softmax")
    wrapped = tf.keras.Model(inp, dense(L.Dropout(0.3)(lstm(z))))
    lstm.set_weights(model.layers[0].get_weights()); dense.set_weights(model.layers[-1].get_weights())
    conv = tf.lite.TFLiteConverter.from_keras_model(wrapped)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    failed = {"from_concrete_functions, trained model": "converts, but fails at run time: READ_VARIABLE inside WHILE",
              "from_concrete_functions, unrolled": "runs, but outputs NaN (weights not embedded)"}
    return conv.convert(), "from_keras_model, batch 1, unrolled LSTM, built-in ops only", failed


def main(cfg=None):
    import tensorflow as tf
    cfg = cfg or load_config()
    fl, fm = cfg["final_lstm"], cfg["final_model"]
    out = ROOT / fl["out_dir"]; out.mkdir(parents=True, exist_ok=True)
    cfg4 = copy.deepcopy(cfg); cfg4["classes"] = list(fm["classes"])
    names = cfg4["classes"]; nid = names.index("Normal")
    size = cfg["windowing"]["size"]

    recs = load_recordings(cfg4); frecs, _ = load_fall_recs(cfg4); recs.update(frecs)
    X, meta = make_windows(cfg4, recs); k = meta.kept.to_numpy()
    Xadl, madl = load_adl_windows(cfg4)
    ia = sample_adl(madl, set(madl.subject_id), fm["mobiact_adl_as_normal"], np.random.default_rng(fm["seed"]))
    Xtr = np.concatenate([X[k], Xadl[ia]])
    ytr = np.concatenate([meta.loc[k, "label"].to_numpy(), np.full(len(ia), nid)])
    src = np.concatenate([np.where(meta.loc[k, "subject_id"].str.startswith("M"), "MobiAct falls", "own recordings"),
                          np.full(len(ia), "MobiAct everyday activities")])

    Ctr = invariant_channels(Xtr)
    mu, sd = Ctr.reshape(-1, 6).mean(0), Ctr.reshape(-1, 6).std(0) + 1e-6
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(len(names)), y=ytr)))
    model = build_model("lstm", len(names), fl["seed"])
    model.fit((Ctr - mu) / sd, ytr, epochs=fl["epochs"], batch_size=fl["batch_size"], class_weight=cw, verbose=0)
    model.save(out / "model.keras")

    tfl, how, failed = export_tflite(tf, model, mu.astype(np.float32), sd.astype(np.float32), size)
    (out / "motion_lstm.tflite").write_bytes(tfl)

    # --- equivalence check: TFLite (raw input) vs Python pipeline (numpy channels -> standardise -> Keras), 600 own/fall + 200 unused ADL windows
    rng = np.random.default_rng(1)
    rest = np.setdiff1d(np.arange(len(madl)), ia)
    Xchk = np.concatenate([X[k][rng.choice(int(k.sum()), 600, replace=False)], Xadl[rng.choice(rest, 200, replace=False)]]).astype(np.float32)
    p_ref = model.predict((invariant_channels(Xchk) - mu) / sd, verbose=0)
    interp = tf.lite.Interpreter(model_content=tfl); interp.allocate_tensors()
    inp, outp = interp.get_input_details()[0], interp.get_output_details()[0]
    p_tfl = np.empty_like(p_ref)
    for i, w in enumerate(Xchk):
        interp.set_tensor(inp["index"], w[None]); interp.invoke(); p_tfl[i] = interp.get_tensor(outp["index"])[0]
    finite = bool(np.isfinite(p_tfl).all())
    agree = float((p_ref.argmax(1) == p_tfl.argmax(1)).mean()) if finite else 0.0
    maxdiff = float(np.abs(p_ref - p_tfl).max()) if finite else float("inf")
    assert finite and agree == 1.0 and maxdiff < 1e-4, f"TFLite model does not match: finite={finite} agree={agree} maxdiff={maxdiff}"
    ops = sorted({o["op_name"] for o in interp._get_ops_details()}) if hasattr(interp, "_get_ops_details") else []

    counts = pd.crosstab(pd.Series([names[i] for i in ytr], name="class"), pd.Series(src, name="source"))
    w = cfg["windowing"]; pp = cfg["preprocess"]
    card = {
        "name": out.name, "trained_on": str(date.today()), "model": "Keras LSTM(64) -> Dropout(0.3) -> Dense(4, softmax)",
        "tensorflow_version": tf.__version__, "epochs": fl["epochs"], "batch_size": fl["batch_size"], "seed": fl["seed"],
        "class_weight": "balanced", "classes": names,
        "tflite": {"file": "motion_lstm.tflite", "size_kb": round(len(tfl) / 1e3, 1), "conversion": how, "failed_attempts": failed,
                   "ops": ops, "input": {"name": inp["name"], "shape": [int(s) for s in inp["shape"]], "dtype": str(np.dtype(inp["dtype"]))},
                   "output": {"name": outp["name"], "shape": [int(s) for s in outp["shape"]], "meaning": f"probabilities in the order {names}"},
                   "check": {"windows": len(Xchk), "all_finite": finite, "predicted_class_agreement_with_python": agree, "max_probability_difference": maxdiff}},
        "app_must_provide": {
            "window": f"{w['size']} samples x 6 channels [ax, ay, az, gx, gy, gz], float32, one window per call",
            "rate": f"{pp['target_hz']} Hz, evenly spaced (resample if the phone delivers another rate)",
            "units": "accelerometer m/s^2 INCLUDING gravity (Sensor.TYPE_ACCELEROMETER, not linear acceleration); gyroscope rad/s (Sensor.TYPE_GYROSCOPE)",
            "filtering_used_in_training": f"zero-phase Butterworth low-pass {pp['antialias_cutoff_hz']} Hz order {pp['antialias_order']} before resampling; a causal low-pass is the on-phone approximation",
            "stride": f"{w['stride']} samples (a new window every {w['stride'] / pp['target_hz']} s, 50 % overlap)",
            "inside_the_model": "rotation-invariant channels (gravity estimated as the window mean) and standardisation with training statistics",
        },
        "standardisation": {"mean": mu.round(6).tolist(), "std": sd.round(6).tolist(),
                            "channels": ["acc_vertical", "acc_horizontal", "gyro_about_gravity", "gyro_across_gravity", "acc_magnitude", "gyro_magnitude"]},
        "training_windows": {c: {s: int(counts.loc[c, s]) if c in counts.index and s in counts.columns else 0 for s in counts.columns} for c in names},
        "cross_validated_scores": {"source": "outputs/nn_final_log.txt (LSTM, setup D, LOSO, 3 seeds)",
                                   "macro_f1_4class": 0.687, "macro_f1_own_3class": 0.615, "normal_vs_threat_macro_f1": 0.808,
                                   "std_over_seeds_4class": 0.018,
                                   "recall": {"Struggle": 0.518, "Forced": 0.637, "Normal": 0.743, "Fall": 0.901},
                                   "false_threat_on_mobiact_everyday": 0.085, "false_threat_on_mobiact_walking": 0.23, "false_fall_on_sitting_down": 0.151},
        "known_limitations": [
            "Own Normal recorded in a loose shalwar-kameez pocket; Struggle/Forced in a trouser pocket (placement mismatch).",
            "Struggle/Forced from only 6 people (S01-S06); S05 and S06 are detected worse than the others.",
            "Fall and part of Normal come from MobiAct (different phone and people).",
            "Motion alone flags about 23 % of ordinary MobiAct walking as a threat and 15 % of sitting down as a fall; relies on audio fusion and the confirmation window.",
            "This single trained model is one draw; cross-validated scores vary by about +/-0.018 between training seeds."],
    }
    (out / "model_card.json").write_text(json.dumps(card, indent=2))

    print(f"Saved {out}/model.keras, motion_lstm.tflite ({len(tfl) / 1e3:.0f} kB), model_card.json")
    print("Training windows (class x source):\n", counts.to_string())
    print(f"TFLite conversion: {how}" + (f"  (failed first: {failed})" if failed else ""))
    print(f"TFLite input {list(inp['shape'])} {np.dtype(inp['dtype'])}, output {list(outp['shape'])}; ops: {ops}")
    print(f"Check on {len(Xchk)} windows: predicted class agrees with the Python pipeline {agree:.1%}, max probability difference {maxdiff:.2e}")
    return card


if __name__ == "__main__":
    main()
