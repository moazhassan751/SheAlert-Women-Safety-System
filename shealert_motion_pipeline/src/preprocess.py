"""Step 1: load xlsx recordings, resample accel+gyro onto a common 50 Hz grid, QC table.

Read-only on the raw data. Writes one (N, 6) float32 .npy per recording:
columns = ax, ay, az, gx, gy, gz. Row i is at time t0 + i / target_hz (experiment time, s).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from .config import load_config

from .preprocess_paths import CLASS_DIR  # noqa: F401  (re-exported)


def _clean_stream(arr):
    """arr: (n, 4) [t, v1, v2, v3]. Sort, drop duplicate/NaN-time rows. Returns cleaned array + stats."""
    st = {"rows": len(arr), "nan_values": int(np.isnan(arr[:, 1:]).sum())}
    arr = arr[~np.isnan(arr[:, 0])]
    order = np.argsort(arr[:, 0], kind="stable")
    st["non_monotonic"] = int((np.diff(arr[:, 0]) <= 0).sum())
    arr = arr[order]
    _, keep = np.unique(arr[:, 0], return_index=True)
    arr = arr[np.sort(keep)]
    return arr, st


def _resample_stream(arr, grid_t, native_hz, pcfg):
    """Fill NaNs, optional anti-alias low-pass for high-rate streams, linear interpolation to grid."""
    t = arr[:, 0]
    out = np.empty((len(grid_t), 3))
    filtered = False
    for c in range(3):
        v = arr[:, 1 + c].astype(float)
        bad = np.isnan(v)
        if bad.any():
            v[bad] = np.interp(t[bad], t[~bad], v[~bad])
        if pcfg["antialias"] and (pcfg.get("antialias_all", False) or native_hz > pcfg["antialias_ratio"] * pcfg["target_hz"]):
            sos = butter(pcfg["antialias_order"], pcfg["antialias_cutoff_hz"], btype="low", fs=native_hz, output="sos")
            v = sosfiltfilt(sos, v)
            filtered = True
        out[:, c] = np.interp(grid_t, t, v)
    return out, filtered


def process_one(args):
    cfg, row = args
    pcfg = cfg["preprocess"]
    tgt = pcfg["target_hz"]
    path = row["path"]
    sheets = pd.read_excel(path, sheet_name=["Accelerometer", "Gyroscope"], usecols=[0, 1, 2, 3], engine="openpyxl")
    acc, sa = _clean_stream(sheets["Accelerometer"].to_numpy(float))
    gyr, sg = _clean_stream(sheets["Gyroscope"].to_numpy(float))
    hz_a = (len(acc) - 1) / (acc[-1, 0] - acc[0, 0])
    hz_g = (len(gyr) - 1) / (gyr[-1, 0] - gyr[0, 0])
    t0 = max(acc[0, 0], gyr[0, 0])
    t1 = min(acc[-1, 0], gyr[-1, 0])
    n = int(np.floor((t1 - t0) * tgt + 1e-9)) + 1
    grid = t0 + np.arange(n) / tgt
    a, fa = _resample_stream(acc, grid, hz_a, pcfg)
    g, fg = _resample_stream(gyr, grid, hz_g, pcfg)
    x = np.hstack([a, g]).astype(np.float32)
    name = row["rec_id"]
    np.save(Path(cfg["paths"]["processed_dir"]) / f"{name}.npy", x)
    tol = pcfg["flag_rate_tolerance"]
    flagged = abs(hz_a / tgt - 1) > tol or abs(hz_g / tgt - 1) > tol
    return {
        "rec_id": name, "subject_id": row["subject_id"], "class": row["cls"], "scenario": row["scenario"], "trial": int(row["trial"]), "placement": row["placement"],
        "acc_rows": sa["rows"], "gyr_rows": sg["rows"],
        "acc_hz_before": round(hz_a, 1), "gyr_hz_before": round(hz_g, 1),
        "acc_dur_before": round(acc[-1, 0] - acc[0, 0], 3), "gyr_dur_before": round(gyr[-1, 0] - gyr[0, 0], 3),
        "t0": round(float(t0), 4), "dur_after": round((n - 1) / tgt, 3), "rows_after": n,
        "hz_after": float(tgt),
        "nan_before": sa["nan_values"] + sg["nan_values"], "nan_after": int(np.isnan(x).sum()),
        "non_monotonic_ts": sa["non_monotonic"] + sg["non_monotonic"],
        "flagged": bool(flagged), "antialiased": bool(fa or fg),
    }


def expected_flag_set(cfg):
    s = set()
    for e in cfg["preprocess"]["expected_flagged"]:
        for t in e["trials"]:
            s.add((e["subject"], e["scenario"], int(t)))
    return s


def main(cfg=None):
    cfg = cfg or load_config()
    from .inventory import build_inventory
    inv, held_aside = build_inventory(cfg)
    Path(cfg["paths"]["processed_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["qc_table"]).parent.mkdir(parents=True, exist_ok=True)
    missing = [r["rec_id"] for r in inv.to_dict("records") if not Path(r["path"]).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} listed files not found, e.g. {missing[:3]}")
    if held_aside:
        print(f"Held aside (placement not in {cfg['data']['normal_placements']}): {len(held_aside)} Normal files, e.g. {held_aside[:2]}")
    jobs = [(cfg, r) for r in inv.to_dict("records")]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(process_one, jobs, chunksize=4))
    qc = pd.DataFrame(rows)
    qc.to_csv(cfg["paths"]["qc_table"], index=False)

    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 30)
    print(f"Processed {len(qc)} recordings -> {cfg['paths']['processed_dir']}\n")
    print("=== FLAGGED (native rate off 50 Hz by >{:.0%}), resampled to 50 Hz ===".format(cfg["preprocess"]["flag_rate_tolerance"]))
    cols = ["rec_id", "acc_rows", "gyr_rows", "acc_hz_before", "gyr_hz_before", "hz_after", "acc_dur_before", "dur_after", "nan_before", "nan_after", "antialiased"]
    print(qc.loc[qc.flagged, cols].to_string(index=False))
    exp = expected_flag_set(cfg)
    qs = qc[qc["class"] != "Normal"]
    det = {(r.subject_id, r.scenario, r.trial) for r in qs[qs.flagged].itertuples()}
    print(f"\nStruggle/Forced: detected {len(det)} flagged; you listed {len(exp)}.   Normal files flagged: {int(qc[(qc['class'] == 'Normal')].flagged.sum())}/{int((qc['class'] == 'Normal').sum())}")
    print("  listed but NOT detected:", sorted(exp - det) or "none")
    print("  detected but NOT listed:", sorted(det - exp) or "none")
    print("\n=== QC SUMMARY (all recordings) ===")
    print(qc[["acc_hz_before", "gyr_hz_before", "dur_after", "rows_after"]].describe().round(2).to_string())
    print(f"NaNs before: {int(qc.nan_before.sum())}   NaNs after: {int(qc.nan_after.sum())}   non-monotonic timestamps: {int(qc.non_monotonic_ts.sum())}")
    print(f"Full per-recording QC table: {cfg['paths']['qc_table']}")
    return qc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    main(load_config(ap.parse_args().config))
