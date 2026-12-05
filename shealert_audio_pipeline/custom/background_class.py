"""Phase 5.4 (separate experiment): add a 4th "Background / no-speech" class and compare false alarms
per hour against the 3-class head on the SAME simulated streams. Nothing shipped changes.

* Background windows: 3 windows (start / centre / end) per noise file, TRAIN pool for training,
  VAL pool inside validation streams, TEST pool inside test streams (file-disjoint).
* Both heads: Ridge with the alpha / augmentation level / class weighting chosen for the custom-only
  ridge on validation (val_grid.csv); the 4-class head adds the background windows with label 3.
* Operating points (threshold, k-of-n) fitted on validation streams at <= --fa-budget per hour, each
  head separately; scored once on test streams. Distress probability = p[:, 0] for both heads.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from custom import augment_v2 as A  # noqa: E402
from custom.custom_data import load_custom_splits  # noqa: E402
from custom.heads import FastRidgePath  # noqa: E402
from custom.noise_pool import load_pool  # noqa: E402
from custom.preprocessing import make_window  # noqa: E402
from custom.stream_sim import SR, build_stream, evaluate_alerts, alerts_from, fit_operating_point, window_scores  # noqa: E402


def background_features(yamnet, pool) -> np.ndarray:
    import tensorflow as tf

    feats = []
    for y in pool:
        starts = sorted({0, max(0, (len(y) - 48000) // 2), max(0, len(y) - 48000)})
        for s in starts:
            w = make_window(y[s:s + 48000], pad="zero")
            _, e, _ = yamnet(tf.constant(w, tf.float32)); e = e.numpy()
            feats.append(np.concatenate([e.mean(0), e.max(0)]))
    return np.asarray(feats, np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--noise-dir", type=Path, required=True)
    ap.add_argument("--experiments-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--yamnet-path", default=None)
    ap.add_argument("--fa-budget", type=float, default=1.0)
    ap.add_argument("--minutes-mixed", type=float, default=10.0)
    ap.add_argument("--minutes-normal", type=float, default=30.0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from custom.experiments import Data
    from experiment_protocol import fit_temperature
    from models.yamnet_classifier import load_yamnet_backbone

    grid = pd.read_csv(args.experiments_dir / "val_grid.csv")
    sel = json.loads((args.experiments_dir / "selection.json").read_text())
    r = grid[(grid["regime"] == "custom_only") & (grid["head"] == "ridge") & (grid["pad"] == sel["custom_only"]["pad"])].sort_values("val_score").iloc[-1]
    data = Data(args.cache_dir, r["pad"], None)
    yamnet = load_yamnet_backbone(args.yamnet_path)
    pools = {p: load_pool(args.noise_dir, p) for p in ("train", "val", "test")}
    bg_train = background_features(yamnet, pools["train"])
    df = load_custom_splits(args.custom_root)

    def heads(train_folds):
        x, y, w = data.train_set(train_folds, r["level"], "custom_only", r["cw"], 1.0)
        three = FastRidgePath(x, y, w).model(r["hp"])
        bw = np.full(len(bg_train), w.mean() * len(y) / (3 * len(bg_train)))  # background ~ one class worth of weight
        four = FastRidgePath(np.concatenate([x, bg_train]), np.concatenate([y, np.full(len(bg_train), 3)]),
                             np.concatenate([w, bw]), n_classes=4).model(r["hp"])
        return {"3class": three, "4class_background": four}

    val_eval = data.eval_sets([4])["clean"]
    report = {"config_from_val_grid": r.to_dict(), "background_train_windows": int(len(bg_train)),
              "label": "SIMULATED streams; separate experiment, shipped label set unchanged", "results": []}
    fitted = {}
    for split, clips, pool, train_folds in (("val", df[df["fold"] == 4], pools["val"], [1, 2, 3]),
                                            ("test", df[df["fold"] == 0], pools["test"], [1, 2, 3, 4])):
        hs = heads(train_folds)
        streams = []
        for bed in (-45.0, -30.0):
            rng = np.random.default_rng(A.stable_seed(f"bg|{split}|{bed}", "stream"))
            streams.append(("mixed", bed, *build_stream(clips, pool, args.minutes_mixed, rng, bed)))
            streams.append(("normal_only", bed, *build_stream(clips, pool, args.minutes_normal, rng, bed, classes=(2,))))
        for name, model in hs.items():
            if split == "val":
                probs = model.predict_proba(val_eval[0])
                lab = val_eval[1]["label"].to_numpy()
                fitted[name] = {"temperature": fit_temperature(np.log(np.clip(probs, 1e-12, 1)), lab)}
            temp = fitted[name]["temperature"]
            scored = [(window_scores(a, yamnet, model.predict_proba, temp, 1.0, 3.0), ev, len(a) / SR / 3600) for _, _, a, ev in streams]
            if split == "val":
                fitted[name].update(fit_operating_point(scored, args.fa_budget))
                continue
            op = fitted[name]
            for (kind, bed, _, ev), (sc, _, h) in zip(streams, scored):
                res = evaluate_alerts(alerts_from(sc, op["threshold"], op["k"], op["n"]), ev, h)
                report["results"].append({"head": name, "stream": kind, "bed_dbfs": bed, **{k: op[k] for k in ("threshold", "k", "n")}, **res})
    report["fitted_on_validation"] = fitted
    (args.out_dir / "background_class_results.json").write_text(json.dumps(report, indent=2, default=float))
    print(pd.DataFrame(report["results"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
