"""CPU, memory and battery of the SheAlert app on the real phone (panel point 6, NFR-5), 2026-12-27.

Commands (phone connected over USB, debug build of the app, protection ON):
  sample   every --every seconds for --minutes: the app's CPU % (of one core, from /proc/<pid>/stat) and its memory
           (TOTAL PSS from dumpsys meminfo). --label names the situation (quiet room, talking, pocket walk ...).
  battery  appends one mark (time, level %, plugged or not, note) to battery.csv. Mark when you UNPLUG the phone and
           again as soon as you plug it back in: phone_full_results.py turns unplugged spans into % per hour.
  stats    copies the app's stats.json (judge calls and total judge time since install).

Note: while USB is connected the phone charges, which does not change CPU % or memory.
Usage:
  py -3.12 shealert_audio_pipeline/analysis/phone_resources.py sample --label quiet --minutes 5
  py -3.12 shealert_audio_pipeline/analysis/phone_resources.py battery --note "unplugged for the night"
  py -3.12 shealert_audio_pipeline/analysis/phone_resources.py stats
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

ADB = os.environ.get("ADB", r"F:\android-tools\sdk\platform-tools\adb.exe")
PKG = "com.shealert.app"
DIR = Path("_handoff/phone_tests_2026-12-27")


def sh(*args: str) -> str:
    return subprocess.run([ADB, "shell", *args], capture_output=True, text=True, timeout=30).stdout.replace("\r", "")


def pid() -> str:
    p = sh("pidof", PKG).strip()
    if not p:
        raise SystemExit("the app is not running: open SheAlert and switch protection ON")
    return p.split()[0]


def cpu_ticks(p: str) -> int:
    f = sh("run-as", PKG, "cat", f"/proc/{p}/stat").split(") ", 1)[1].split()
    return int(f[11]) + int(f[12])       # utime + stime (fields 14, 15 of /proc/<pid>/stat)


def pss_mb() -> float:
    m = re.search(r"TOTAL PSS:\s+(\d+)", sh("dumpsys", "meminfo", PKG))
    return round(int(m.group(1)) / 1024, 1) if m else float("nan")


def protecting() -> bool:
    return "MonitorService" in sh("dumpsys", "activity", "services", PKG)


def sample(label: str, minutes: float, every: float, out: Path) -> None:
    hz = int(sh("getconf", "CLK_TCK").strip() or 100)
    if not protecting():
        print("WARNING: protection is OFF, so this measures the idle app")
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "label", "cpu_pct", "pss_mb", "protecting"])
        p = pid(); t0, c0 = time.time(), cpu_ticks(p)
        end = t0 + minutes * 60
        while time.time() < end:
            time.sleep(every)
            p2 = pid()
            if p2 != p:   # the app restarted: start a new interval
                p, t0, c0 = p2, time.time(), cpu_ticks(p2)
                continue
            t1, c1 = time.time(), cpu_ticks(p)
            cpu = 100.0 * (c1 - c0) / hz / (t1 - t0)
            row = [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), label, round(cpu, 1), pss_mb(), int(protecting())]
            w.writerow(row); f.flush()
            print(f"  {row[0]}  {label:12s}  CPU {row[2]:5.1f} %   memory {row[3]:6.1f} MB")
            t0, c0 = t1, c1


def battery(note: str, out: Path) -> None:
    b = sh("dumpsys", "battery")
    level = int(re.search(r"level:\s+(\d+)", b).group(1))
    plugged = int(any(re.search(rf"{k} powered:\s+true", b) for k in ("AC", "USB", "Wireless", "Dock")))
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "level", "plugged", "protecting", "note"])
        row = [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), level, plugged, int(protecting()), note]
        w.writerow(row)
    print(f"battery mark: {row}  -> {out}")
    if plugged:
        print("(the phone is plugged in now: unplug it after this mark to start a battery span)")


def stats(out: Path) -> None:
    s = subprocess.run([ADB, "exec-out", "run-as", PKG, "cat", "files/stats.json"], capture_output=True, timeout=30).stdout
    out.write_bytes(s)
    print(f"{out}: {s.decode(errors='replace')}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("sample"); a1.add_argument("--label", required=True)
    a1.add_argument("--minutes", type=float, default=5); a1.add_argument("--every", type=float, default=10)
    a1.add_argument("--out", default=str(DIR / "resources.csv"))
    a2 = sub.add_parser("battery"); a2.add_argument("--note", default=""); a2.add_argument("--out", default=str(DIR / "battery.csv"))
    a3 = sub.add_parser("stats"); a3.add_argument("--out", default=str(DIR / "stats.json"))
    a = ap.parse_args()
    DIR.mkdir(parents=True, exist_ok=True)
    if a.cmd == "sample":
        sample(a.label, a.minutes, a.every, Path(a.out))
    elif a.cmd == "battery":
        battery(a.note, Path(a.out))
    else:
        stats(Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
