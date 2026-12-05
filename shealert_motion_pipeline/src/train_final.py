"""Train the final 4-class motion model (setup "D") on ALL available data and save it.

Training data: own Struggle/Forced/Normal windows (all people), MobiAct fall windows (all 64 people) as Fall, and
`mobiact_adl_as_normal` MobiAct everyday-activity windows (spread evenly over activities) as Normal.
No test set here: the performance estimate comes from the leave-one-subject-out experiments (see config comment).

Writes <out_dir>/model.joblib (the fitted forest) and <out_dir>/model_card.json (what the model expects as input,
classes, training counts, settings, and the cross-validated scores).
Run: python -m src.train_final
"""
import copy
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

from .baseline import window_features
from .config import ROOT, load_config
from .fall_experiment import load_adl_windows, load_fall_recs, sample_adl
from .windowing import load_recordings, make_windows


def main(cfg=None):
    cfg = cfg or load_config()
    fm = cfg["final_model"]
    cfg4 = copy.deepcopy(cfg); cfg4["classes"] = list(fm["classes"])
    names = cfg4["classes"]; nid = names.index("Normal")
    out = ROOT / fm["out_dir"]; out.mkdir(parents=True, exist_ok=True)

    recs = load_recordings(cfg4); frecs, _ = load_fall_recs(cfg4); recs.update(frecs)
    X, meta = make_windows(cfg4, recs)
    k = meta.kept.to_numpy()
    Xadl, madl = load_adl_windows(cfg4)
    ia = sample_adl(madl, set(madl.subject_id), fm["mobiact_adl_as_normal"], np.random.default_rng(fm["seed"]))

    Xtr = np.concatenate([X[k], Xadl[ia]])
    ytr = np.concatenate([meta.loc[k, "label"].to_numpy(), np.full(len(ia), nid)])
    Ftr = window_features(Xtr, kind=fm["features"])
    clf = RandomForestClassifier(random_state=fm["seed"], **fm["rf"]).fit(Ftr, ytr)
    joblib.dump(clf, out / "model.joblib", compress=3)

    src = np.concatenate([np.where(meta.loc[k, "subject_id"].str.startswith("M"), "MobiAct falls", "own recordings"),
                          np.full(len(ia), "MobiAct everyday activities")])
    counts = pd.crosstab(pd.Series([names[i] for i in ytr], name="class"), pd.Series(src, name="source"))
    w = cfg["windowing"]
    card = {
        "name": out.name, "trained_on": str(date.today()), "model": "RandomForestClassifier",
        "sklearn_version": sklearn.__version__, "settings": fm["rf"], "seed": fm["seed"],
        "classes": names, "output": "predict_proba columns follow `classes`",
        "input": {"window_samples": w["size"], "sample_rate_hz": cfg["preprocess"]["target_hz"], "window_seconds": w["size"] / cfg["preprocess"]["target_hz"],
                  "stride_samples": w["stride"], "channels": cfg["channels"], "units": "accelerometer m/s^2 INCLUDING gravity; gyroscope rad/s",
                  "preprocessing": f"zero-phase Butterworth low-pass {cfg['preprocess']['antialias_cutoff_hz']} Hz (order {cfg['preprocess']['antialias_order']}) on the native stream, then linear interpolation to a 50 Hz grid",
                  "features": f"{fm['features']} (src/baseline.py window_features, {Ftr.shape[1]} values per window)"},
        "training_windows": {c: {s: int(counts.loc[c, s]) if c in counts.index and s in counts.columns else 0 for s in counts.columns} for c in names},
        "training_people": {"own": sorted(meta.loc[k & ~meta.subject_id.str.startswith("M"), "subject_id"].unique().tolist()),
                            "mobiact_falls": int(meta.loc[k & meta.subject_id.str.startswith("M"), "subject_id"].nunique()),
                            "mobiact_everyday": int(madl.loc[ia, "subject_id"].nunique())},
        "cross_validated_scores": {"source": "outputs/placement_experiment_classweight_log.txt (setup D_balanced, LOSO, 3 seeds)",
                                   "macro_f1_4class": 0.678, "macro_f1_own_3class": 0.587, "normal_vs_threat_macro_f1": 0.792,
                                   "recall": {"Struggle": 0.528, "Forced": 0.593, "Normal": 0.688, "Fall": 0.961},
                                   "false_threat_on_mobiact_everyday": 0.041, "false_threat_on_mobiact_walking": 0.168, "false_fall_on_mobiact_everyday": 0.035},
        "known_limitations": [
            "Own Normal recorded in a loose shalwar-kameez pocket; Struggle/Forced in a trouser pocket (placement mismatch).",
            "Struggle/Forced from only 6 people (S01-S06); S05 and S06 are detected much worse than the others.",
            "Fall and the extra Normal come from MobiAct (different phone and people).",
            "Motion alone false-alarms on ordinary walking in about 17% of MobiAct walking windows; relies on audio fusion and the confirmation window.",
            "Random forest: TFLite cannot convert it directly; on-device use needs a port (e.g. feature code + tree export) or a neural-network replacement."],
    }
    (out / "model_card.json").write_text(json.dumps(card, indent=2))

    # sanity check: reload and compare
    clf2 = joblib.load(out / "model.joblib")
    same = bool((clf2.predict(Ftr) == clf.predict(Ftr)).all())
    pd.set_option("display.width", 200)
    print(f"Saved {out / 'model.joblib'} ({(out / 'model.joblib').stat().st_size / 1e6:.1f} MB) and model_card.json")
    print("Training windows (class x source):\n", counts.to_string())
    print(f"Features per window: {Ftr.shape[1]}   reloaded model gives identical predictions: {same}")
    print(f"Training accuracy (NOT a performance estimate): {(clf.predict(Ftr) == ytr).mean():.3f}")
    return clf, card


if __name__ == "__main__":
    main()
