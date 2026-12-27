"""Scream check on the phone (app v5, record-only mode): what did it hear? (27 Dec 2026)

Reads phone score diaries (files/diary/diary_YYYYMMDD.csv, pulled with
`adb exec-out run-as com.shealert.app cat files/diary/diary_YYYYMMDD.csv`) that have the v5 columns p_scream and scream.
  * replays the scream rule (Config.SCREAM_POINT 0.45, 2 of 4, 30 s quiet time) from p_scream and checks that it
    matches the phone's own 'scream' column (parity);
  * lists every time it fired (wall clock, highest p_scream, the judge's p_raw at that time) so each can be labelled
    (real scream, laugh, children, TV, ...);
  * reports fires per protected hour. Turn "Scream check rings" on only if the everyday fires are rare enough.

Usage: python analysis/scream_diary.py <diary.csv or folder> [...]
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

POINT, REFRACTORY_S = (0.45, 2, 4), 30.0
GAP_S = 5.0   # a longer gap between audio rows = protection was off (new session)


def load(args: list) -> pd.DataFrame:
    paths = []
    for a in map(Path, args):
        paths += sorted(a.rglob("diary_*.csv")) if a.is_dir() else [a]
    frames = [pd.read_csv(p) for p in paths]
    frames = [f for f in frames if "p_scream" in f.columns]
    if not frames:
        raise SystemExit("no v5 diary (with a p_scream column) found")
    d = pd.concat(frames, ignore_index=True)
    return d[d["kind"] == "A"].sort_values("wall_ms").reset_index(drop=True)


def replay(d: pd.DataFrame) -> np.ndarray:
    t, k, n = POINT
    fired = np.zeros(len(d), bool)
    recent: list = []
    last = -np.inf
    prev_t = None
    for i, r in enumerate(d.itertuples()):
        if prev_t is not None and r.t_s - prev_t > GAP_S:   # protection restarted: the phone starts a fresh rule
            recent, last = [], -np.inf
        prev_t = r.t_s
        p = 0.0 if pd.isna(r.p_scream) else float(r.p_scream)
        recent = (recent + [p >= t])[-n:]
        if sum(recent) >= k and r.t_s - last >= REFRACTORY_S:
            fired[i], last = True, r.t_s
    return fired


def main() -> int:
    d = load(sys.argv[1:])
    fired = replay(d)
    logged = d["scream"].fillna(0).astype(int).to_numpy() == 1
    dt = np.diff(d["t_s"].to_numpy())
    hours = float(dt[(dt > 0) & (dt <= GAP_S)].sum()) / 3600
    print(f"audio rows {len(d)}, protected {hours:.2f} h, voice windows {int(d['voice'].sum())}, "
          f"scored by the scream check {int(d['p_scream'].notna().sum())}")
    print(f"scream rule fired: phone {int(logged.sum())}, replay {int(fired.sum())}, mismatches {int((logged != fired).sum())}")
    if hours > 0:
        print(f"fires per protected hour: {logged.sum() / hours:.2f}")
    for i in np.flatnonzero(logged | fired):
        w = d.iloc[max(0, i - 6): i + 1]
        print(f"  {datetime.fromtimestamp(d.at[i, 'wall_ms'] / 1000):%Y-%m-%d %H:%M:%S}  max p_scream {w['p_scream'].max():.2f}  "
              f"judge p_raw {w['p_raw'].max():.2f}  media {int(d.at[i, 'media'] or 0)}  "
              f"{'phone' if logged[i] else ''}{' replay' if fired[i] else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
