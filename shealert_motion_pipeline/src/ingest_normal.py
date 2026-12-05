"""Ingest the Normal-class recordings (data/raw_normal/<person>/<person>/*.xlsx) into a reviewable manifest.

Read-only on the raw files. Parses activity / trial from the (messy) file names, detects duplicate or nested
recordings by comparing raw accelerometer values, and writes data/normal_manifest.csv for you to review.
Real names are only used as folder keys; subject IDs come from data/normal_subject_map.csv (edit it).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT

RAW = ROOT / "data" / "raw_normal"
MAP = ROOT / "data" / "normal_subject_map.csv"
OUT = ROOT / "data" / "normal_manifest.csv"


def parse_name(fn):
    s = re.sub(r"\.xlsx$", "", fn.lower())
    act = None
    for key, a in [("run", "Running"), ("walk", "Walking"), ("stand", "Standing"), ("sit", "Sitting"), ("stair", "Stairs"),
                   ("stais", "Stairs"), ("down to top", "Stairs"), ("top to down", "Stairs")]:
        if key in s:
            act = a; break
    direction = "up" if "down to top" in s else ("down" if "top to down" in s else "")
    m = re.findall(r"(\d+)\s*\.*\s*$", s.strip())
    trial = int(m[0]) if m else None
    return act, direction, trial


def load_acc(path):
    return pd.read_excel(path, sheet_name="Accelerometer", usecols=[0, 1, 2, 3]).to_numpy(float)


def main():
    if not MAP.exists():
        people = sorted(p.name for p in RAW.iterdir() if p.is_dir())
        pd.DataFrame({"folder": people, "subject_id": [f"N{i + 1:02d}" for i in range(len(people))],
                      "placement": ["Pocket"] * len(people)}).to_csv(MAP, index=False)
        print(f"Wrote PROVISIONAL subject map {MAP} - edit subject_id / placement if these people match S01-S06 or hold the phone differently.")
    smap = pd.read_csv(MAP).set_index("folder")
    rows, arrays = [], {}
    for p in sorted(RAW.glob("*/*/*.xlsx")):
        folder = p.parts[-3]
        act, direction, trial = parse_name(p.name)
        a = load_acc(p)
        arrays[p] = a
        rows.append(dict(folder=folder, subject_id=smap.loc[folder, "subject_id"], placement=smap.loc[folder, "placement"], file=p.name,
                         scenario=act, direction=direction, trial_in_name=trial, rows=len(a), duration_s=round(a[-1, 0] - a[0, 0], 1),
                         acc_hz=round((len(a) - 1) / (a[-1, 0] - a[0, 0]), 1), path=str(p.relative_to(ROOT))))
    m = pd.DataFrame(rows)
    # nested / duplicate detection: one file's samples are a prefix of (or equal to) another's
    m["issue"] = ""
    m["note"] = ""
    paths = list(arrays)
    for i, pi in enumerate(paths):
        for j, pj in enumerate(paths):
            if i != j and pi.parts[-3] == pj.parts[-3]:
                a, b = arrays[pi], arrays[pj]
                if len(a) < len(b) and np.array_equal(a[:, 1:], b[:len(a), 1:]):
                    m.loc[i, "issue"] = "duplicate: first part of a longer kept file"
                    m.loc[j, "scenario"] = "Mixed"   # one continuous multi-activity session: valid for the Normal CLASS, activity unknown
                    m.loc[j, "note"] = "continuous multi-activity session (Normal class only; activity label unknown)"
                elif len(a) == len(b) and i < j and np.array_equal(a[:, 1:], b[:, 1:]):
                    m.loc[j, "issue"] = "exact duplicate"
    # long recordings (guide: 19-34 s) that are not already explained
    m.loc[(m.duration_s > 60) & (m.issue == "") & (m.note == ""), "issue"] = "much longer than guide (19-34 s)"
    m["use"] = m.issue == ""
    # trial numbers unique within (subject, scenario, direction)
    m["trial"] = m.groupby(["subject_id", "scenario", "direction"]).cumcount() + 1
    m.to_csv(OUT, index=False)
    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 50)
    print(f"{len(m)} files, usable {int(m.use.sum())}, excluded {int((~m.use).sum())}\n")
    print(m[~m.use][["folder", "file", "duration_s", "issue"]].to_string(index=False))
    print("\nUsable recordings per person x activity (guide target: 3 per activity, 5 activities; stairs 3 total):")
    print(m[m.use].pivot_table(index="folder", columns="scenario", values="file", aggfunc="count", fill_value=0, margins=True).to_string())
    print(f"\nManifest: {OUT}")
    return m


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args(); main()
