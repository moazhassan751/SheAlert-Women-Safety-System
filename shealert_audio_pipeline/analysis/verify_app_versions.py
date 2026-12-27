"""Side-by-side check of the phone app's sound settings on every real phone diary we have.

For each app version (22 Dec v2, 26 Dec v3, 27 Dec v4) it replays the phone's own scores through the app's rules
(replay_score_diary, which reproduces the phone's logged decisions exactly) and reports:
  1. everyday life 21-23 Dec (every alarm = false alarm),
  2. the 26-27 Dec evening (every alarm = false alarm; v4 was chosen after seeing this one),
  3. the 26 Dec shout test: per staged event, caught or not, strong (15 s) or normal (30 s), seconds to the alarm.
Usage: python verify_app_versions.py <dir with the 21-23 Dec diaries, the 26 Dec test diary and events.csv>
                                     <dir with the 26 and 27 Dec diaries of the evening>
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_score_diary as R  # noqa: E402

VERSIONS = [R.STANDARD_22DEC, R.FINAL_27DEC, R.FINAL_27DEC_V4]
SHORT = {R.STANDARD_22DEC.name: "v2 (22 Dec)", R.FINAL_27DEC.name: "v3 (26 Dec)", R.FINAL_27DEC_V4.name: "v4 (27 Dec)"}


def ms(s: str) -> float:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp() * 1000


def main(test_dir: Path, evening_dir: Path) -> int:
    everyday = R.read_diary(sorted(test_dir.glob("diary_2026122[123]*.csv")))
    staged = R.read_diary([test_dir / "diary_20261226.csv"])
    events = R.read_event_table(test_dir / "events.csv")
    evening = R.read_diary([evening_dir / "diary_20261226.csv", evening_dir / "diary_20261227.csv"])
    evening = evening[evening["wall_ms"] >= ms("2026-12-26 16:46:40")].reset_index(drop=True)

    print("parity (replay = what the phone did):",
          "everyday v2", R.parity(everyday, R.STANDARD_22DEC)["mismatches"], "mismatches;",
          "evening v3", R.parity(evening, R.FINAL_27DEC)["mismatches"], "mismatches")

    rows, per_event = [], []
    for c in VERSIONS:
        name = SHORT[c.name]
        for label, d in (("everyday 21-23 Dec", everyday), ("evening 26-27 Dec", evening)):
            al = R.replay(d, c).alarms
            h = R.protected_hours(d)
            rows.append({"version": name, "data": label, "hours": round(h, 2), "alarms": len(al),
                         "per_hour": round(len(al) / h, 2), "strong": sum(k == "SOS" for _, k, _ in al)})
        al = R.replay(staged, c).alarms
        for e in events.itertuples(index=False):
            hits = [(w, k) for w, k, _ in al if e.start_ms <= w <= e.until_ms]
            per_event.append({"version": name, "scene": e.scene, "detail": e.detail,
                              "caught": bool(hits), "strong": any(k == "SOS" for _, k in hits),
                              "seconds_to_alarm": round((hits[0][0] - e.start_ms) / 1000, 1) if hits else None})

    t = pd.DataFrame(rows)
    print("\nFALSE ALARMS (normal life)\n" + t.to_string(index=False))
    pe = pd.DataFrame(per_event)
    summ = pe.groupby(["scene", "version"], sort=False).agg(events=("caught", "size"), caught=("caught", "sum"),
                                                            strong=("strong", "sum")).unstack("version")
    print("\nSHOUT TEST 26 Dec (caught / strong per scene)\n" + summ.to_string())
    live = pe[pe["scene"].isin(["L-hand", "L-table", "L-pocket", "N"])]
    print("\nLIVE EVENTS one by one\n" + live.pivot_table(index=["scene", "detail"], columns="version",
                                                          values=["caught", "strong", "seconds_to_alarm"],
                                                          aggfunc="first", sort=False).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
