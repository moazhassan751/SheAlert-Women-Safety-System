"""Step 2: sliding windows (100 samples, stride 50) + calm-segment rule.

Rule (simple, config-driven): each recording is nominally  calm_start_s | event | calm_end_s.
A window is KEPT with its class label only if >= min_event_fraction of its samples lie inside the
event segment [calm_start_s, T - calm_end_s] (experiment time). Otherwise it is dropped
(calm_policy: drop) or relabelled "Normal" (calm_policy: normal).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config


def event_interval(t0, n, hz, cfg_w):
    total_end = t0 + (n - 1) / hz
    return cfg_w["calm_start_s"], total_end - cfg_w["calm_end_s"]


def event_fraction(t0, start, size, hz, ev_start, ev_end):
    t = t0 + (start + np.arange(size)) / hz
    return float(np.mean((t >= ev_start) & (t < ev_end)))


def load_recordings(cfg, qc=None):
    """dict rec_id -> {'x': (N,6), 't0', 'ev_start', 'ev_end', meta...}"""
    qc = qc if qc is not None else pd.read_csv(cfg["paths"]["qc_table"])
    hz = cfg["preprocess"]["target_hz"]
    recs = {}
    for r in qc.to_dict("records"):
        x = np.load(Path(cfg["paths"]["processed_dir"]) / f"{r['rec_id']}.npy")
        es, ee = event_interval(r["t0"], len(x), hz, cfg["windowing"])
        recs[r["rec_id"]] = dict(x=x, t0=float(r["t0"]), ev_start=es, ev_end=ee, subject_id=r["subject_id"],
                                 cls=r["class"], scenario=r["scenario"], trial=int(r["trial"]))
    return recs


def make_windows(cfg, recs, min_event_fraction=None, policy=None):
    w = cfg["windowing"]
    hz = cfg["preprocess"]["target_hz"]
    mef = w["min_event_fraction"] if min_event_fraction is None else min_event_fraction
    policy = policy or w["calm_policy"]
    classes = cfg["classes"]
    X, rows = [], []
    for rid, r in recs.items():
        x = r["x"]
        for s in range(0, len(x) - w["size"] + 1, w["stride"]):
            ef = event_fraction(r["t0"], s, w["size"], hz, r["ev_start"], r["ev_end"])
            keep = ef >= mef
            calm_normal = (not keep) and policy == "normal" and r["cls"] != "Normal" and ef <= w.get("calm_normal_max_event_fraction", 0.0)
            label_name = r["cls"] if keep else ("Normal" if calm_normal else None)
            source = "recorded" if r["cls"] == "Normal" else ("calm" if calm_normal else "event")
            X.append(x[s:s + w["size"]])
            rows.append(dict(rec_id=rid, subject_id=r["subject_id"], cls=r["cls"], scenario=r["scenario"], trial=r["trial"],
                             start=s, t_start=r["t0"] + s / hz, event_frac=ef, source=source, kept=label_name is not None,
                             label_name=label_name, label=classes.index(label_name) if label_name in classes else -1))
    X, meta = np.stack(X).astype(np.float32), pd.DataFrame(rows)
    meta["drop_reason"] = np.where(meta.kept, "", "calm")
    cap = w.get("max_windows_per_recording")
    if cap:
        for rid, g in meta[meta.kept].groupby("rec_id"):
            if len(g) > cap:                                   # keep evenly spaced windows
                drop = np.setdiff1d(g.index, g.index[np.linspace(0, len(g) - 1, cap).round().astype(int)])
                meta.loc[drop, ["kept", "label", "drop_reason"]] = [False, -1, "cap"]
    return X, meta


def threshold_sweep(cfg, recs, thresholds=(0.25, 0.5, 0.75, 1.0)):
    out = []
    for th in thresholds:
        _, m = make_windows(cfg, recs, min_event_fraction=th)
        out.append(dict(min_event_fraction=th, total=len(m), kept=int(m.kept.sum()), dropped=int((~m.kept).sum()),
                        pct_dropped=round(100 * (~m.kept).mean(), 1)))
    return pd.DataFrame(out)


def main(cfg=None):
    cfg = cfg or load_config()
    recs = load_recordings(cfg)
    X, meta = make_windows(cfg, recs)
    out = Path(cfg["paths"]["windows_dir"]); out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X_all.npy", X)
    meta.to_csv(out / "windows_meta.csv", index=False)
    pd.set_option("display.width", 200)
    w = cfg["windowing"]
    print(f"Rule: keep window if >= {w['min_event_fraction']:.0%} of its {w['size']} samples lie in the event segment "
          f"[{w['calm_start_s']} s, T-{w['calm_end_s']} s]; policy for the rest = {w['calm_policy']}")
    print(f"\nWindows generated: {len(meta)}   kept: {int(meta.kept.sum())}   dropped: {int((~meta.kept).sum())} "
          f"({100 * (~meta.kept).mean():.1f}%)  -> by reason: {meta[~meta.kept].drop_reason.value_counts().to_dict()}")
    print("\nThreshold sweep (how many windows each rule removes):")
    print(threshold_sweep(cfg, recs).to_string(index=False))
    print("\nKept windows per label x subject (Normal = recorded Normal + relabelled calm windows):")
    print(meta[meta.kept].pivot_table(index="subject_id", columns="label_name", values="rec_id", aggfunc="count", margins=True).to_string())
    print("\nNormal windows by source:\n", meta[meta.kept & (meta.label_name == "Normal")].pivot_table(index="subject_id", columns="source", values="rec_id", aggfunc="count", margins=True).to_string())
    print("\nDropped windows by class and reason:\n", meta[~meta.kept].groupby(["cls", "drop_reason"]).size().to_string())
    return X, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None)
    main(load_config(ap.parse_args().config))
