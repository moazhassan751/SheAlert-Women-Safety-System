"""Final motion model v2: random forest averaged over 3 seeds + the alarm rule chosen in outputs/findings.md section 22.

Same data and settings as src/train_final.py (setup D, trained on ALL data); one forest per seed, each with its own random
sample of 1000 MobiAct everyday windows (as in the cross-validation), averaged by src/motion_ensemble.SeedAveragedForest.
Alarm rule: motion votes "threat" when p(not Normal) >= 0.9 on a single window (nested held-out estimate in the model card).

Writes models/motion_rf_v2/{forest_seed0,1,2.joblib, model_card.json}. Run: python -m src.train_final_v2
"""
import copy
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

from .baseline import window_features
from .config import ROOT, load_config
from .fall_experiment import load_adl_windows, load_fall_recs, sample_adl
from .motion_ensemble import ALARM_THRESHOLD, CLASSES, SeedAveragedForest, load_v2, motion_alert
from .windowing import load_recordings, make_windows

SEEDS = [0, 1, 2]
OUT = "models/motion_rf_v2"


def main(cfg=None):
    cfg = cfg or load_config()
    fm = cfg["final_model"]
    cfg4 = copy.deepcopy(cfg); cfg4["classes"] = list(fm["classes"])
    names = cfg4["classes"]; nid = names.index("Normal")
    out = ROOT / OUT; out.mkdir(parents=True, exist_ok=True)

    recs = load_recordings(cfg4); frecs, _ = load_fall_recs(cfg4); recs.update(frecs)
    X, meta = make_windows(cfg4, recs)
    k = meta.kept.to_numpy()
    Xadl, madl = load_adl_windows(cfg4)
    forests = []
    for s in SEEDS:
        ia = sample_adl(madl, set(madl.subject_id), fm["mobiact_adl_as_normal"], np.random.default_rng(s))
        Ftr = window_features(np.concatenate([X[k], Xadl[ia]]), kind=fm["features"])
        ytr = np.concatenate([meta.loc[k, "label"].to_numpy(), np.full(len(ia), nid)])
        forests.append(RandomForestClassifier(random_state=s, **fm["rf"]).fit(Ftr, ytr))
        print(f"seed {s}: {len(ytr)} training windows, {Ftr.shape[1]} features", flush=True)
    model = SeedAveragedForest(forests)
    for s, f in zip(SEEDS, forests):
        joblib.dump(f, out / f"forest_seed{s}.joblib", compress=("xz", 6))
    (out / "model.joblib").unlink(missing_ok=True)
    sizes = [(out / f"forest_seed{s}.joblib").stat().st_size / 1e6 for s in SEEDS]
    size_mb = sum(sizes)

    m2 = load_v2(out)
    same = bool(np.allclose(m2.predict_proba(Ftr), model.predict_proba(Ftr)))
    flag, p, _ = motion_alert(m2.predict_proba(Ftr[:2000]))
    ev = json.loads((ROOT / "outputs/motion_stream_recommendation.json").read_text())
    card = {
        "name": "motion_rf_v2", "trained_on": str(date.today()), "model": "mean of 3 RandomForestClassifier (seeds 0, 1, 2)",
        "sklearn_version": sklearn.__version__, "settings": fm["rf"], "seeds": SEEDS, "classes": CLASSES,
        "load": "from src.motion_ensemble import load_v2; model = load_v2('models/motion_rf_v2')  (3 files forest_seed*.joblib, each under 10 MB; run from shealert_motion_pipeline/)",
        "input": {"window_samples": 100, "sample_rate_hz": 50, "stride_samples": 50, "channels": cfg["channels"],
                  "units": "accelerometer m/s^2 INCLUDING gravity; gyroscope rad/s",
                  "features": "invariant (src/baseline.py window_features(kind='invariant'), 68 values per window)"},
        "alarm_rule": {"motion_votes_threat_when": f"1 - P(Normal) >= {ALARM_THRESHOLD} on a single window (no smoothing)",
                       "refractory_seconds": 10, "function": "src/motion_ensemble.motion_alert"},
        "heldout_estimate": {"source": "outputs/motion_stream_recommendation.json + findings.md section 22 (nested over 6 folds, 3 seeds)",
                             "threat_recordings_caught": "69.4 % (6/h budget row)", "falls_caught": "96.1 %",
                             "false_alarms_per_hour_mobiact_everyday": 4.6, "false_alarms_per_hour_own_kameez_normal": 65.5,
                             "everyday_hours_replayed": 48.5},
        "known_limitations": [
            "Motion alone is NOT an alarm: own Normal (kameez pocket) still gives about 65 false alarms/h.",
            "S05 and S06 are detected much worse (10-20 % of threats at this setting).",
            "Struggle/Forced from 6 people in trousers; Fall and part of Normal from MobiAct (different phones and people).",
            "Scikit-learn forest: not TFLite-able; Android needs a port or the CNN/LSTM setting (findings.md 22)."],
        "file_size_mb": {f"forest_seed{s}.joblib": round(z, 1) for s, z in zip(SEEDS, sizes)},
    }
    (out / "model_card.json").write_text(json.dumps(card, indent=2))
    print(f"Saved 3 forests in {out} ({", ".join(f"{z:.1f}" for z in sizes)} MB); reload gives identical probabilities: {same}")
    print(f"Sanity: share of the last-seed training windows flagged at p>={ALARM_THRESHOLD}: {flag.mean():.3f} (NOT a performance estimate)")
    print("heldout numbers in card come from", ev["note"][:40], "...")
    return model, card


if __name__ == "__main__":
    main()
