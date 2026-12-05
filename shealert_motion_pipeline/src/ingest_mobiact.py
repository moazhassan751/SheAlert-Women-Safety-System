"""MobiAct falls -> 50 Hz recordings in the same format as our own data. Read-only on MobiAct.

For each annotated fall CSV (FOL, FKL, BSC, SDL) this:
  1. reads accel (m/s^2, with gravity) + gyro (rad/s); both share one timestamp column (rel_time, s),
  2. cleans and resamples them onto a 50 Hz grid with the SAME anti-alias filter and interpolation as our
     own recordings (functions reused from src/preprocess.py),
  3. finds the fall segment from the per-row label (the rows labelled with the fall code; before it the
     person stands = STD, after it they lie = LYI),
  4. saves one (N, 6) float32 .npy [ax, ay, az, gx, gy, gz] and one QC row with the fall start/end on the
     same time axis as the .npy (row i is at t0 + i / 50 s).

It does NOT add Fall to the model. It only prepares the data and reports how many 2 s windows each
recording would give under the existing window rule (>= min_event_fraction of the window inside the fall).

Run: python -m src.ingest_mobiact
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, load_config
from .preprocess import _clean_stream, _resample_stream
from .windowing import event_fraction


def _paths(cfg):
    m = cfg["mobiact"]
    return ROOT / m["annotated_dir"], ROOT / m["processed_dir"], ROOT / m["qc_table"]


def _segments(labels):
    """Run-length segments of a label column: list of (label, first_row, last_row)."""
    lab = np.asarray(labels)
    cut = np.flatnonzero(lab[1:] != lab[:-1]) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut - 1, len(lab) - 1]
    return [(lab[s], int(s), int(e)) for s, e in zip(starts, ends)]


def parse_name(path, prefix):
    """'FOL_7_2_annotated.csv' -> (code 'FOL', subject_id 'M07', mobiact subject 7, trial 2)."""
    code, subj, trial = path.stem.replace("_annotated", "").split("_")
    return code, f"{prefix}{int(subj):02d}", int(subj), int(trial)


def load_annotated(path, pcfg):
    """Read one annotated MobiAct CSV and resample accel + gyro onto a 50 Hz grid exactly like our own recordings.
    Returns x (N, 6) float32, t0, grid, raw table d (for labels/times), and stats."""
    tgt = pcfg["target_hz"]
    d = pd.read_csv(path)
    t = d["rel_time"].to_numpy(float)
    acc, sa = _clean_stream(np.column_stack([t, d[["acc_x", "acc_y", "acc_z"]].to_numpy(float)]))
    gyr, sg = _clean_stream(np.column_stack([t, d[["gyro_x", "gyro_y", "gyro_z"]].to_numpy(float)]))
    hz_a = (len(acc) - 1) / (acc[-1, 0] - acc[0, 0])
    hz_g = (len(gyr) - 1) / (gyr[-1, 0] - gyr[0, 0])
    t0 = max(acc[0, 0], gyr[0, 0])
    t1 = min(acc[-1, 0], gyr[-1, 0])
    n = int(np.floor((t1 - t0) * tgt + 1e-9)) + 1
    grid = t0 + np.arange(n) / tgt
    a, _ = _resample_stream(acc, grid, hz_a, pcfg)
    g, _ = _resample_stream(gyr, grid, hz_g, pcfg)
    x = np.hstack([a, g]).astype(np.float32)
    return x, float(t0), grid, d, dict(hz_a=hz_a, hz_g=hz_g, nan=sa["nan_values"] + sg["nan_values"], non_monotonic=sa["non_monotonic"])


def label_span(d, code):
    """(start_s, end_s, n_segments) of the rows labelled `code` (first-to-last span), or (nan, nan, 0)."""
    seg = [s for s in _segments(d["label"].astype(str)) if s[0] == code]
    if not seg:
        return np.nan, np.nan, 0
    t = d["rel_time"].to_numpy(float)
    return float(t[seg[0][1]]), float(t[seg[-1][2]]), len(seg)


def process_one(args):
    cfg, path, code = args
    pcfg = cfg["preprocess"]
    tgt = pcfg["target_hz"]
    _, out_dir, _ = _paths(cfg)
    _, subject_id, subj, trial = parse_name(path, cfg["mobiact"]["subject_prefix"])
    rec_id = f"{subject_id}_Fall_{code}_T{trial:02d}"

    x, t0, grid, d, st = load_annotated(path, pcfg)
    hz_a, hz_g, n = st["hz_a"], st["hz_g"], len(x)
    sa = {"nan_values": st["nan"], "non_monotonic": st["non_monotonic"]}; sg = {"nan_values": 0}
    np.save(out_dir / f"{rec_id}.npy", x)

    segs = _segments(d["label"].astype(str))
    fall = [s for s in segs if s[0] == code]
    t = d["rel_time"].to_numpy(float)
    note = ""
    if not fall:
        ev_start = ev_end = np.nan
        note = "no fall-labelled rows"
    else:
        if len(fall) > 1:
            note = f"{len(fall)} separate fall segments; first-to-last span used"
        ev_start = float(t[fall[0][1]])
        ev_end = float(t[fall[-1][2]])
    seq = "-".join(s[0] for s in segs)

    w = cfg["windowing"]
    n_win = n_kept = 0
    if not np.isnan(ev_start):
        for s in range(0, len(x) - w["size"] + 1, w["stride"]):
            n_win += 1
            n_kept += event_fraction(t0, s, w["size"], tgt, ev_start, ev_end) >= w["min_event_fraction"]

    calm = x[grid < (ev_start if not np.isnan(ev_start) else grid[0] + 1.0)]
    calm = calm if len(calm) >= 10 else x[:50]
    gmean = calm[:, :3].mean(0)
    gaxis = "xyz"[int(np.argmax(np.abs(gmean)))]
    gsign = "+" if gmean[np.argmax(np.abs(gmean))] > 0 else "-"

    return dict(rec_id=rec_id, subject_id=subject_id, mobiact_subject=int(subj), fall_type=code, trial=int(trial),
                rows_before=len(d), acc_hz_before=round(hz_a, 1), gyr_hz_before=round(hz_g, 1),
                t0=round(float(t0), 4), dur_after=round((n - 1) / tgt, 3), rows_after=n, hz_after=float(tgt),
                fall_start_s=round(ev_start, 3), fall_end_s=round(ev_end, 3), fall_dur_s=round(ev_end - ev_start, 3),
                label_sequence=seq, nan_before=sa["nan_values"] + sg["nan_values"], nan_after=int(np.isnan(x).sum()),
                non_monotonic_ts=sa["non_monotonic"], gravity_axis=gsign + gaxis,
                g_x=round(float(gmean[0]), 2), g_y=round(float(gmean[1]), 2), g_z=round(float(gmean[2]), 2),
                windows_total=n_win, windows_kept=int(n_kept), note=note)


def main(cfg=None):
    cfg = cfg or load_config()
    src_dir, out_dir, qc_path = _paths(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    jobs = []
    for code in cfg["mobiact"]["fall_codes"]:
        files = sorted((src_dir / code).glob(f"{code}_*_annotated.csv"))
        if not files:
            raise FileNotFoundError(f"no {code} files in {src_dir / code}")
        jobs += [(cfg, f, code) for f in files]
    with ProcessPoolExecutor(max_workers=4) as ex:
        qc = pd.DataFrame(list(ex.map(process_one, jobs, chunksize=8)))
    qc = qc.sort_values(["fall_type", "mobiact_subject", "trial"]).reset_index(drop=True)
    qc.to_csv(qc_path, index=False)

    pd.set_option("display.width", 200)
    print(f"Processed {len(qc)} MobiAct fall recordings from {qc.subject_id.nunique()} people -> {out_dir}")
    print(f"Native rate (Hz): accel median {qc.acc_hz_before.median():.0f} [{qc.acc_hz_before.min():.0f}-{qc.acc_hz_before.max():.0f}], "
          f"gyro median {qc.gyr_hz_before.median():.0f} [{qc.gyr_hz_before.min():.0f}-{qc.gyr_hz_before.max():.0f}]  -> resampled to {cfg['preprocess']['target_hz']} Hz")
    print(f"NaNs before: {int(qc.nan_before.sum())}  after: {int(qc.nan_after.sum())}   non-monotonic timestamps: {int(qc.non_monotonic_ts.sum())}")
    print("\nFall segment length (s):")
    print(qc.groupby("fall_type").fall_dur_s.describe()[["count", "min", "50%", "max"]].round(2).to_string())
    print("\nLabel sequences (how each recording is annotated):")
    print(qc.label_sequence.value_counts().to_string())
    w = cfg["windowing"]
    print(f"\n2 s windows (stride {w['stride']}) kept by the existing rule (>= {w['min_event_fraction']:.0%} inside the fall):")
    print(qc.groupby("fall_type").agg(recordings=("rec_id", "count"), people=("subject_id", "nunique"),
                                      windows_kept=("windows_kept", "sum")).to_string())
    print(f"TOTAL Fall windows: {int(qc.windows_kept.sum())}   recordings giving 0 windows: {int((qc.windows_kept == 0).sum())}")
    print("\nPhone orientation before the fall (axis where gravity sits):")
    print(qc.gravity_axis.value_counts().to_string())
    notes = qc[qc.note != ""]
    print(f"\nRecordings with notes: {len(notes)}")
    if len(notes):
        print(notes[["rec_id", "label_sequence", "note"]].to_string(index=False))
    print(f"\nPer-recording table: {qc_path}")
    return qc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    main(load_config(ap.parse_args().config))
