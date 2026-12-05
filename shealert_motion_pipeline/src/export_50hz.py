"""Export every recording that CAN be put on a clean 50 Hz grid as a 50 Hz CSV, and list those that cannot.

Covers Struggle/Forced (metadata.csv) and Normal (normal_manifest.csv). Raw files are only read.
A recording is NOT resampled if: a stream is below min_native_hz (would need real upsampling), the timestamps
contain a hole longer than max_gap_s (interpolation would invent data), accel/gyro barely overlap, it is too
short, a sensor sheet is missing, or (Normal only) the manifest marks it unusable (nested/duplicate/overlong).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, load_config
from .ingest_normal import OUT as NORMAL_MANIFEST
from .preprocess import CLASS_DIR, _clean_stream, _resample_stream


def jobs(cfg):
    out = []
    meta = pd.read_csv(cfg["paths"]["metadata"])
    for r in meta.to_dict("records"):
        name = f"{r['subject_id']}_{r['class']}_{r['scenario']}_T{int(r['trial']):02d}"
        path = Path(cfg["paths"]["raw_root"]) / CLASS_DIR[r["class"]] / r["subject_id"] / (name + ".xlsx")
        out.append(dict(set=CLASS_DIR[r["class"]], rec_id=name, path=path, subject_id=r["subject_id"], manifest_issue=""))
    if NORMAL_MANIFEST.exists():
        for r in pd.read_csv(NORMAL_MANIFEST).fillna("").to_dict("records"):
            d = f"_{r['direction']}" if r["direction"] else ""
            name = f"{r['subject_id']}_Normal_{r['scenario']}{d}_T{int(r['trial']):02d}"
            out.append(dict(set="normal", rec_id=name, path=ROOT / r["path"], subject_id=r["subject_id"], manifest_issue=r["issue"], raw_file=r["file"]))
    return out


def check_and_export(cfg, j):
    e, pc = cfg["export_50hz"], cfg["preprocess"]
    res = dict(set=j["set"], rec_id=j["rec_id"], raw_file=j.get("raw_file", Path(j["path"]).name), subject_id=j["subject_id"], status="resampled", reason="")
    try:
        sh = pd.read_excel(j["path"], sheet_name=["Accelerometer", "Gyroscope"], usecols=[0, 1, 2, 3], engine="openpyxl")
    except Exception as ex:                                              # missing sheet / unreadable
        return {**res, "status": "CANNOT", "reason": f"unreadable or missing sensor sheet: {str(ex)[:50]}"}
    st = {}
    for k, nme in (("acc", "Accelerometer"), ("gyr", "Gyroscope")):
        arr, _ = _clean_stream(sh[nme].to_numpy(float))
        if len(arr) < 3:
            return {**res, "status": "CANNOT", "reason": f"{nme} has <3 rows"}
        st[k] = arr
        res[f"{k}_hz"] = round((len(arr) - 1) / (arr[-1, 0] - arr[0, 0]), 1)
        res[f"{k}_max_gap_s"] = round(float(np.diff(arr[:, 0]).max()), 3)
    t0, t1 = max(st["acc"][0, 0], st["gyr"][0, 0]), min(st["acc"][-1, 0], st["gyr"][-1, 0])
    short = min(st["acc"][-1, 0] - st["acc"][0, 0], st["gyr"][-1, 0] - st["gyr"][0, 0])
    res["dur_s"] = round(t1 - t0, 2)
    reasons = []
    if j["manifest_issue"]:
        reasons.append(f"not a valid labelled trial ({j['manifest_issue']})")
    for k in ("acc", "gyr"):
        if res[f"{k}_hz"] < e["min_native_hz"]:
            reasons.append(f"{k} rate {res[f'{k}_hz']} Hz < {e['min_native_hz']} (would need true upsampling)")
        if res[f"{k}_max_gap_s"] > e["max_gap_s"]:
            reasons.append(f"{k} timestamp hole {res[f'{k}_max_gap_s']} s > {e['max_gap_s']} s")
    if t1 - t0 < e["min_overlap_frac"] * short:
        reasons.append("accel/gyro time ranges barely overlap")
    if t1 - t0 < e["min_duration_s"]:
        reasons.append(f"shorter than {e['min_duration_s']} s")
    if reasons:
        return {**res, "status": "CANNOT", "reason": "; ".join(reasons)}
    tgt = pc["target_hz"]
    n = int(np.floor((t1 - t0) * tgt + 1e-9)) + 1
    grid = t0 + np.arange(n) / tgt
    a, _ = _resample_stream(st["acc"], grid, res["acc_hz"], pc)
    g, _ = _resample_stream(st["gyr"], grid, res["gyr_hz"], pc)
    out = Path(ROOT / e["out_dir"] / j["set"]); out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(np.hstack([(grid - t0)[:, None], a, g]), columns=["time_s", "ax", "ay", "az", "gx", "gy", "gz"])
    df.to_csv(out / f"{j['rec_id']}.csv", index=False, float_format="%.6f")
    res["rows_50hz"] = n
    note = []
    if min(res["acc_hz"], res["gyr_hz"]) < tgt * 0.99:
        note.append("native rate slightly below 50 Hz (<=2% interpolated)")
    if max(res["acc_hz"], res["gyr_hz"]) > tgt * 1.5:
        note.append("downsampled from high rate")
    res["note"] = "; ".join(note)
    return res


def main(cfg=None):
    cfg = cfg or load_config()
    rows = [check_and_export(cfg, j) for j in jobs(cfg)]
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "outputs" / "resample_status.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_colwidth", 110)
    print(d.groupby(["set", "status"]).size().unstack(fill_value=0).to_string(), "\n")
    bad = d[d.status == "CANNOT"]
    print(f"=== CANNOT be resampled to 50 Hz ({len(bad)}) ===")
    print(bad[["set", "raw_file", "acc_hz", "gyr_hz", "reason"]].to_string(index=False) if len(bad) else "none")
    ok = d[d.status == "resampled"]
    print(f"\n=== Resampled OK ({len(ok)}); with notes ===")
    print(ok.groupby(["set", "note"]).size().to_string())
    print(f"\nCSV files: {ROOT / cfg['export_50hz']['out_dir']}\nStatus table: outputs/resample_status.csv")
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None)
    main(load_config(ap.parse_args().config))
