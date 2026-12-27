"""Guided shout test on the phone, for the score-diary replay (2026-12-26).

The phone runs SheAlert with protection on; its score diary records every window. This script tells the person what
to do and when, and writes the exact times of every staged event, so `replay_score_diary.py` can measure how many
staged shouts each candidate rule set catches on the real phone.

Parts
  live      the person shouts (or talks normally, a control) with the phone in the hand, on a table and in a pocket.
  playback  the laptop plays Distress clips of the custom Urdu dataset to the phone (30 cm from the speaker):
              select  clips of folds 1-4 (may be used to choose a rule; the models were trained on these folds)
              test    clips of fold 0 (the frozen test fold: reported once, never used to choose)

Times are written in the phone's clock (the offset is measured over adb), widened by 1 s at the start.
Usage (from the repository root, in a console the person can see):
  py -3.12 shealert_audio_pipeline/analysis/phone_shout_test.py --out _handoff/phone_diary_2026-12-26/events.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

ADB = os.environ.get("ADB", r"F:\android-tools\sdk\platform-tools\adb.exe")
DATASET = Path("audio data set fyp/custom dataset/dataset_fyp")

LIVE_PLACES = [("hand", "Hold the phone in your hand, screen ON, normal arm's length."),
               ("table", "Put the phone on a table or bed, 1 to 2 metres away from you."),
               ("pocket", "Lock the phone and put it in your trouser pocket.")]
LIVE_ACTS = [("Bachao!", "Shout  BACHAO!  loudly, 2-3 times"),
             ("Madad karo!", "Shout  MADAD KARO!  loudly, 2-3 times"),
             ("Choro mujhe!", "Shout  CHORO MUJHE!  loudly, 2-3 times"),
             ("scream", "SCREAM loudly, 2 times")]
NORMAL_TALK = "Talk NORMALLY (not loud), for example say what you did today"
EVENT_S, QUIET_S, GAP_S = 6, 16, 13      # quiet > 10 s refractory + 4-window rule, so events do not merge


def phone_offset_ms() -> int:
    """Phone clock minus laptop clock (median of 5 adb round trips)."""
    vals = []
    for _ in range(5):
        a = time.time() * 1000
        p = subprocess.run([ADB, "shell", "date", "+%s%3N"], capture_output=True, text=True).stdout.strip()
        b = time.time() * 1000
        if p.isdigit():
            vals.append(int(p) - (a + b) / 2)
    if not vals:
        raise SystemExit("Cannot read the phone clock over adb: is the phone connected with USB debugging on?")
    vals.sort()
    return int(vals[len(vals) // 2])


class Log:
    def __init__(self, path: Path, offset_ms: int):
        self.path, self.offset = path, offset_ms
        new = not path.exists()
        self.f = open(path, "a", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(["start", "end", "scene", "part", "detail"])

    def event(self, t0: float, t1: float, scene: str, part: str, detail: str) -> None:
        fmt = lambda ms: datetime.fromtimestamp(ms / 1000).strftime("%Y-%m-%d %H:%M:%S")
        self.w.writerow([fmt(t0 * 1000 + self.offset - 1000), fmt(t1 * 1000 + self.offset + 999), scene, part, detail])
        self.f.flush()


def say(*lines: str) -> None:
    os.system("cls" if os.name == "nt" else "clear")
    print("\n" * 3 + "\n".join("    " + s for s in lines) + "\n")


def countdown(label: str, s: int) -> None:
    for k in range(s, 0, -1):
        print(f"\r    {label} {k:2d} s ", end="", flush=True)
        time.sleep(1)
    print()


def live(log: Log) -> None:
    for place, how in LIVE_PLACES:
        say("PART 1: YOUR VOICE", "", how, "", "Press Enter when the phone is in place.")
        input()
        acts = LIVE_ACTS + ([("normal talk", NORMAL_TALK)] if place != "pocket" else [])
        for name, what in acts:
            say(f"Phone: {place.upper()}", "", f"Next: {what}", "")
            countdown("Get ready...", 3)
            say(f"Phone: {place.upper()}", "", ">>>  NOW  <<<", "", what)
            t0 = time.time(); time.sleep(EVENT_S); t1 = time.time()
            log.event(t0, t1, "N" if name == "normal talk" else f"L-{place}", "live", name)
            say(f"Phone: {place.upper()}", "", "STOP. Stay quiet.", "")
            countdown("Quiet...", QUIET_S)


def clips(fold_set: set, n: int, seed: int) -> list:
    import pandas as pd
    s = pd.read_csv(DATASET / "dataset_splits.csv")
    d = s[(s["class"] == "Distress") & s["fold"].isin(fold_set)].copy()
    d["phrase"] = d["filename"].str.split("_").str[3]
    # balanced over gender, then spread over speakers and phrases
    rng = random.Random(seed)
    picked = []
    for g, part in d.groupby("gender"):
        rows = part.sample(frac=1.0, random_state=seed).drop_duplicates(["speaker_id", "phrase"])
        picked += rows.head(n // 2).to_dict("records")
    rng.shuffle(picked)
    return picked


def playback(log: Log, n: int, seed: int) -> None:
    import winsound
    say("PART 2: LAPTOP PLAYS RECORDED SHOUTS", "",
        "Put the phone next to the laptop speaker (about 30 cm), screen ON.",
        "Turn the laptop volume to MAXIMUM. Keep the room quiet. Do not talk.", "",
        "Press Enter to start (about %d minutes)." % round(2 * n * (GAP_S + 2.5) / 60))
    input()
    for part, folds in [("select", {1, 2, 3, 4}), ("test", {0})]:
        for i, r in enumerate(clips(folds, n, seed)):
            path = DATASET / r["gender"] / "Distress" / r["filename"]
            say(f"PART 2 ({part}): clip {i + 1} of {n}", "", "Laptop is playing a recorded shout. Stay quiet.")
            t0 = time.time()
            winsound.PlaySound(str(path), winsound.SND_FILENAME)
            t1 = time.time()
            log.event(t0, t1, f"P-{part}", "playback", r["filename"])
            time.sleep(GAP_S)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="live,playback")
    ap.add_argument("--n", type=int, default=20, help="clips per playback part")
    ap.add_argument("--seed", type=int, default=26)
    a = ap.parse_args()
    off = phone_offset_ms()
    log = Log(Path(a.out), off)
    say("SheAlert shout test", "", f"Phone clock offset: {off} ms.",
        "Before starting, on the phone: protection ON, Wi-Fi and mobile data OFF, Siren OFF.",
        "If an 'Are you safe?' screen appears, ignore it or enter your PIN, then continue.", "",
        "Press Enter to begin.")
    input()
    if "live" in a.parts:
        live(log)
    if "playback" in a.parts:
        playback(log, a.n, a.seed)
    say("DONE. Thank you!", "", f"Times saved to {a.out}.", "You can close this window.")
    input()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
