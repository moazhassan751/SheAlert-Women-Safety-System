"""Phase 5.2: "re-recorded test" - frozen test clips played from a speaker and recorded by the demo phone.

Two modes:
  --make-playlist   choose ~60 frozen test clips (20 per class, spread over the 14 test speakers),
                    copy them to a playlist folder with 2 s of silence before/after, write playlist.csv.
  (default)         score a folder of phone recordings named  <original_stem>__<distance>_<condition>.wav
                    e.g. SHEA_F018_D_BCH_R01_E01__0.5m_quiet.wav, ...__2.5m_fan.wav
Scoring runs the full pipeline on each recording: sliding 3 s windows (hop 0.5 s) -> Tier 1 ->
optional Tier 2 -> shared preprocessing -> YAMNet -> head -> temperature. Over the windows that pass
the gates, the clip CLASS is the argmax of the mean probabilities, and the ALERT fires if any window's
Distress probability is >= the validation threshold (``clip_decision``). Until 2026-12-06 the class was
taken from the most Distress-like window, which pushed Normal/Aggression clips towards Distress (no
re-recorded result had been produced with that rule).
These recordings are LABELLED "re-recorded test": never train or tune on them.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from custom.custom_data import TEST_FOLD, load_custom_splits  # noqa: E402
from custom.preprocessing import TARGET_SR, load_audio  # noqa: E402

NAME = re.compile(r"^(?P<stem>SHEA_[A-Z0-9_]+?)__(?P<distance>[0-9.]+m)_(?P<condition>[A-Za-z0-9-]+)$")


def make_playlist(custom_root: Path, out: Path, per_class: int = 20, seed: int = 2026) -> pd.DataFrame:
    import soundfile as sf

    df = load_custom_splits(custom_root)
    test = df[df["fold"] == TEST_FOLD]
    rng = np.random.default_rng(seed)
    picks = []
    for cls, g in test.groupby("class"):
        # round-robin over speakers so no speaker dominates
        by_spk = {s: list(d.sample(frac=1, random_state=int(rng.integers(1 << 30)))["filename"]) for s, d in g.groupby("speaker_id")}
        order = sorted(by_spk)
        while len([p for p in picks if p[1] == cls]) < min(per_class, len(g)):
            for s in order:
                if by_spk[s] and len([p for p in picks if p[1] == cls]) < per_class:
                    picks.append((by_spk[s].pop(), cls, s))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (fn, cls, spk) in enumerate(picks):
        src = test.loc[test["filename"] == fn, "path"].iloc[0]
        y = load_audio(src)
        pad = np.zeros(2 * TARGET_SR, np.float32)
        name = f"{i + 1:02d}_{Path(fn).stem}.wav"
        sf.write(out / name, np.concatenate([pad, y, pad]), TARGET_SR, subtype="PCM_16")
        rows.append({"order": i + 1, "play_file": name, "original": fn, "class": cls, "speaker_id": spk})
    pl = pd.DataFrame(rows)
    pl.to_csv(out / "playlist.csv", index=False)
    return pl


def clip_decision(window_probs) -> tuple[int, float]:
    """(class, alert score) of one recording from its gated windows' probabilities.

    Class = argmax of the mean probabilities (unbiased across classes); alert score = highest Distress
    probability of any window (an alert fires on any window). No window passed the gates -> (Normal, 0.0).
    """
    if len(window_probs) == 0:
        return 2, 0.0
    p = np.asarray(window_probs, dtype=np.float64)
    return int(np.argmax(p.mean(axis=0))), float(p[:, 0].max())


def load_head(model_dir: Path, candidate: str):
    """Saved final head -> function(features) -> probabilities (ridge dense, logreg or MLP seeds)."""
    from experiment_protocol import softmax

    dense = model_dir / f"{candidate}_ridge_dense.npz"
    if dense.exists():
        d = np.load(dense)
        return lambda f: softmax(f @ d["kernel"] + d["bias"])
    lr = model_dir / f"{candidate}_logreg.npz"
    if lr.exists():
        d = np.load(lr)
        return lambda f: softmax(((f - d["mean"]) / d["scale"]) @ d["coef"].T + d["intercept"])
    import tensorflow as tf

    seeds = sorted(model_dir.glob(f"{candidate}_mlp_seed*.keras"))
    if not seeds:
        raise FileNotFoundError(f"no saved head for {candidate} in {model_dir}")
    models = [(tf.keras.models.load_model(s), np.load(str(s).replace(".keras", "_scaler.npz"))) for s in seeds]
    return lambda f: np.mean([m.predict((f - sc["mean"]) / sc["scale"], verbose=0) for m, sc in models], axis=0)


def score(args) -> dict:
    import tensorflow as tf

    from cascade.tier2_rules import Tier2RuleFilter
    from custom.preprocessing import make_window
    from experiment_protocol import apply_temperature
    from models.yamnet_classifier import load_yamnet_backbone

    df = load_custom_splits(args.custom_root)
    label_of = dict(zip(df["filename"].str.replace(".wav", "", regex=False), df["label"]))
    test_stems = set(df.loc[df["fold"] == TEST_FOLD, "filename"].str.replace(".wav", "", regex=False))
    res = json.loads((args.experiments_dir / "test_results.json").read_text())["results"][args.candidate]
    temperature, threshold = res["temperature"], res["val_threshold_5pct_far"]
    head = load_head(args.experiments_dir / "models", args.candidate)
    yamnet = load_yamnet_backbone(args.yamnet_path)
    tier2 = Tier2RuleFilter()
    try:
        from cascade.tier1_vad import Tier1VAD
        tier1 = Tier1VAD()
    except Exception:
        tier1 = lambda w: float(np.sqrt(np.mean(w ** 2))) >= 0.005  # noqa: E731
    rows = []
    for wav in sorted(args.recordings.glob("*.wav")):
        m = NAME.match(wav.stem)
        if not m or m["stem"] not in test_stems:
            rows.append({"file": wav.name, "error": "name does not match <test_stem>__<distance>_<condition>.wav"}); continue
        y = load_audio(wav)
        kept = {False: [], True: []}  # gated window probabilities, without / with Tier 2
        for start in range(0, max(len(y) - 48000, 0) + 1, 8000):
            raw = y[start:start + 48000]
            if len(raw) < 48000:
                raw = np.pad(raw, (0, 48000 - len(raw)))
            if not tier1(raw):
                continue
            w = make_window(raw)
            _, e, _ = yamnet(tf.constant(w, tf.float32)); e = e.numpy()
            p = apply_temperature(head(np.concatenate([e.mean(0), e.max(0)])[None, :]), temperature)[0]
            for use_t2 in (False, True):
                if use_t2 and not tier2(raw):
                    continue
                kept[use_t2].append(p)
        for use_t2 in (False, True):
            pred, p_max = clip_decision(kept[use_t2])
            rows.append({"file": wav.name, "original": m["stem"], "distance": m["distance"], "condition": m["condition"], "tier2": use_t2,
                         "label": label_of[m["stem"]], "pred": pred, "p_distress": p_max, "n_windows": len(kept[use_t2]),
                         "alert": bool(kept[use_t2]) and p_max >= threshold})
    out = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_dir / "rerecorded_test_per_file.csv", index=False)
    ok = out.dropna(subset=["label"]) if "label" in out else out
    summary = {"label": "RE-RECORDED TEST (played from a speaker, recorded by the demo phone); not a live-device test",
               "candidate": args.candidate, "files": int(out["file"].nunique()), "groups": []}
    from sklearn.metrics import f1_score
    for (dist, cond, t2), g in ok.groupby(["distance", "condition", "tier2"]):
        y, p = g["label"].astype(int), g["pred"].astype(int)
        summary["groups"].append({"distance": dist, "condition": cond, "tier2": bool(t2), "n": len(g),
                                  "accuracy": round(100 * float((y == p).mean()), 1),
                                  "macro_f1": round(100 * f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0), 1),
                                  "distress_alert_recall": round(100 * float(g.loc[y == 0, "alert"].mean()), 1) if (y == 0).any() else None,
                                  "normal_false_alert": round(100 * float(g.loc[y == 2, "alert"].mean()), 1) if (y == 2).any() else None})
    (args.out_dir / "rerecorded_test_summary.json").write_text(json.dumps(summary, indent=2))
    print(pd.DataFrame(summary["groups"]).to_string(index=False))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, required=True)
    ap.add_argument("--make-playlist", type=Path, default=None, help="output folder for the playback playlist")
    ap.add_argument("--recordings", type=Path, default=None)
    ap.add_argument("--experiments-dir", type=Path, default=None)
    ap.add_argument("--candidate", default="custom_only")
    ap.add_argument("--yamnet-path", default=None)
    ap.add_argument("--out-dir", type=Path, default=PIPELINE_ROOT / "output" / "rerecorded_test")
    args = ap.parse_args()
    if args.make_playlist:
        print(make_playlist(args.custom_root, args.make_playlist).groupby("class").size().to_dict())
        return 0
    score(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
