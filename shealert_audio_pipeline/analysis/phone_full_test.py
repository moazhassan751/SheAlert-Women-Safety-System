"""Guided real-phone test of the whole app, for the FYP-II panel points (2026-12-27).

The phone runs SheAlert (v5) with protection ON in Smart mode (sound + motion), Standard sensitivity, Test mode ON.
Its score diary records every window (sound and motion together), so one session gives the results of all three
systems (Smart, sound only, motion only) with `phone_full_results.py`. This script tells the person what to do,
writes the exact time of every act in the phone's clock, and asks after each act whether the phone rang.

Parts (choose with --parts, default all of them, in this order):
  voice      one person at a time (--speaker S1 --gender F): BACHAO, MADAD KARO, CHORO MUJHE, angry shout, scream,
             normal talk, loud laugh, with the phone on a table 1-2 m away. Run it once per person (panel: diverse
             speakers, female voices).
  places     the same shouts with the phone in the hand, in a pocket (locked) and inside a closed bag (robustness).
  noise      TV / music in the room: first the noise alone (must stay quiet), then shouts over it (unseen environment).
  fusion     phone locked in a trouser pocket: shout + struggle, silent struggle, shout standing still, walking,
             sitting down hard, (stairs). Panel point 3: real synchronised sound + motion vs each one alone.
  negatives  everyday loud sounds that must NOT ring: calling a name, clapping, a loud phone-call voice, singing,
             coughing, a door knock, dropping keys, children playing.
  fall       (optional, only on a mattress or bed) act a fall with the phone in the pocket.

Scene codes (as in replay_score_diary.py): A shout + struggle, B shout, C silent struggle, D fall, N must not ring.
Usage (repository root, in a console the person can read):
  py -3.12 shealert_audio_pipeline/analysis/phone_full_test.py --speaker S1 --gender M
  py -3.12 shealert_audio_pipeline/analysis/phone_full_test.py --speaker S2 --gender F --parts voice
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

ADB = os.environ.get("ADB", r"F:\android-tools\sdk\platform-tools\adb.exe")
OUT = Path("_handoff/phone_tests_2026-12-27/events.csv")
EVENT_S = 6        # seconds of each act
QUIET_S = 14       # quiet after each act: > 4-window rule + 3 s window + 10 s refractory, so acts do not merge
GRACE_S = 8        # after an "Are you safe?" is answered the app ignores sound for 7 s

SHOUTS = [("B", "bachao", "Shout  BACHAO!  loudly, 2-3 times"),
          ("B", "madad karo", "Shout  MADAD KARO!  loudly, 2-3 times"),
          ("B", "choro mujhe", "Shout  CHORO MUJHE!  loudly, 2-3 times")]
VOICE = SHOUTS + [
    ("B", "angry shout", "Shout ANGRILY at someone, e.g.  'DOOR HATO! CHALO YAHAN SE!'"),
    ("B", "scream", "SCREAM loudly, 2 times (no words)"),
    ("N", "normal talk", "Talk NORMALLY (not loud): say what you did today"),
    ("N", "loud laugh", "LAUGH loudly, as at a very funny joke"),
]
PLACES = [("hand", "Hold the phone in your hand, screen ON, at arm's length."),
          ("pocket", "LOCK the phone and put it in your trouser / kameez pocket. Stand still."),
          ("bag", "LOCK the phone and put it inside a closed bag or purse next to you.")]
NOISE_ALONE = ("N", "tv or music alone", "Do NOT talk. Let the TV / music play.", 40)
NOISE_SHOUTS = SHOUTS[:2] + [("B", "scream", "SCREAM loudly, 2 times")]
FUSION = [("A", "shout + struggle", "Shout BACHAO! / CHORO MUJHE! AND struggle hard: twist, pull your arm away, push, jerk"),
          ("C", "silent struggle", "Do NOT speak. Struggle hard: twist, pull your arm away, push, jerk"),
          ("B", "shout standing still", "Stand STILL and shout  BACHAO!  loudly, 2-3 times"),
          ("N", "walking", "Walk normally around the room / corridor (no talking)"),
          ("N", "sit down hard", "Sit down hard on a chair or sofa, stand up, sit down again"),
          ("N", "stairs", "Walk up or down stairs (skip it if there are no stairs)")]
NEGATIVES = [("N", "calling a name", "Call someone LOUDLY from another room:  'AMMI!'  'ALI, IDHAR AAO!'"),
             ("N", "clapping", "CLAP your hands loudly, many times"),
             ("N", "loud phone call", "Talk loudly as on a bad phone line:  'HELLO? HAAN, MAIN SUN RAHA HOON!'"),
             ("N", "singing", "SING a song loudly"),
             ("N", "cough", "Cough hard several times"),
             ("N", "door knock", "Knock hard on a door or table"),
             ("N", "drop keys", "Drop keys or a steel glass on the floor, twice"),
             ("N", "children playing", "If children are there: let them play / shout near the phone (else skip it)")]
FALL = [("D", "fall on a mattress", "ONLY ON A MATTRESS OR BED: fall onto it from standing, phone in your pocket, then lie still")]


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
    COLS = ["start", "end", "scene", "part", "detail", "speaker", "gender", "place", "observed"]

    def __init__(self, path: Path, offset_ms: int, speaker: str, gender: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.offset, self.speaker, self.gender = offset_ms, speaker, gender
        new = not path.exists()
        self.f = open(path, "a", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(self.COLS)

    def event(self, t0: float, t1: float, scene: str, part: str, detail: str, place: str, observed: str) -> None:
        fmt = lambda ms: datetime.fromtimestamp(ms / 1000).strftime("%Y-%m-%d %H:%M:%S")
        self.w.writerow([fmt(t0 * 1000 + self.offset - 1000), fmt(t1 * 1000 + self.offset + 999), scene, part, detail,
                         self.speaker, self.gender, place, observed])
        self.f.flush()


def say(*lines: str) -> None:
    os.system("cls" if os.name == "nt" else "clear")
    print("\n" * 2 + "\n".join("    " + s for s in lines) + "\n")


def countdown(label: str, s: int) -> None:
    for k in range(s, 0, -1):
        print(f"\r    {label} {k:2d} s ", end="", flush=True)
        time.sleep(1)
    print()


def ask_observed() -> str:
    print("    What did the phone do?   [Enter] = nothing    r = it RANG 'Are you safe?'    s = it showed SOS")
    print("    (If it rang: enter your PIN on the phone FIRST, then answer here.)")
    a = input("    > ").strip().lower()
    return {"r": "rang", "s": "sos"}.get(a[:1], "nothing")


def act(log: Log, part: str, place: str, scene: str, detail: str, what: str, seconds: int = EVENT_S) -> None:
    say(f"{part.upper()}   phone: {place}", "", f"Next: {what}", "", "Press Enter to start  (or type s + Enter to skip this one)")
    if input("    > ").strip().lower().startswith("s"):
        return
    countdown("Get ready...", 3)
    say(f"{part.upper()}   phone: {place}", "", ">>>  NOW  <<<", "", what)
    t0 = time.time(); countdown("Keep going...", seconds); t1 = time.time()
    say(f"{part.upper()}   phone: {place}", "", "STOP. Stay quiet and still.", "")
    countdown("Quiet...", QUIET_S)
    observed = ask_observed()
    log.event(t0, t1, scene, part, detail, place, observed)
    if observed != "nothing":
        countdown("Wait (the app ignores sound for 7 s after a check)...", GRACE_S)


def place_step(part: str, how: str) -> None:
    say(part.upper(), "", how, "", "Press Enter when the phone is in place.")
    input()


def run_voice(log: Log) -> None:
    place_step("voice", f"Speaker {log.speaker}: put the phone on a table or bed, 1 to 2 metres from you, screen ON.")
    for scene, detail, what in VOICE:
        act(log, "voice", "table", scene, detail, what)


def run_places(log: Log) -> None:
    for place, how in PLACES:
        place_step("places", how)
        for scene, detail, what in SHOUTS:
            act(log, "places", place, scene, detail, what)


def run_noise(log: Log) -> None:
    place_step("noise", "Turn ON a TV, YouTube or music at NORMAL loud volume, 2-3 m from the phone. Phone on a table.")
    scene, detail, what, s = NOISE_ALONE
    act(log, "noise", "table", scene, detail, what, s)
    for scene, detail, what in NOISE_SHOUTS:
        act(log, "noise", "table", scene, detail + " over tv", what)
    say("noise", "", "You can turn the TV / music OFF now. Press Enter.")
    input()


def run_fusion(log: Log) -> None:
    place_step("fusion", "LOCK the phone and put it in your trouser / kameez POCKET. Keep it there for this whole part.")
    for scene, detail, what in FUSION:
        act(log, "fusion", "pocket", scene, detail, what, 20 if detail in ("walking", "stairs") else EVENT_S)


def run_negatives(log: Log) -> None:
    place_step("negatives", "Phone on a table, screen ON, 1-2 m away. These sounds must NOT ring.")
    for scene, detail, what in NEGATIVES:
        act(log, "negatives", "table", scene, detail, what)


def run_fall(log: Log) -> None:
    place_step("fall", "ONLY if a mattress or bed is there. Phone LOCKED in your pocket. Else press Enter and skip.")
    for scene, detail, what in FALL:
        act(log, "fall", "pocket", scene, detail, what)


PARTS = {"voice": run_voice, "places": run_places, "noise": run_noise, "fusion": run_fusion,
         "negatives": run_negatives, "fall": run_fall}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--speaker", required=True, help="a code, not a name: S1, S2, ...")
    ap.add_argument("--gender", required=True, choices=["F", "M"])
    ap.add_argument("--parts", default="voice,places,noise,fusion,negatives,fall")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    parts = [p.strip() for p in a.parts.split(",") if p.strip()]
    bad = [p for p in parts if p not in PARTS]
    if bad:
        raise SystemExit(f"unknown part(s) {bad}; choose from {list(PARTS)}")
    off = phone_offset_ms()
    log = Log(Path(a.out), off, a.speaker, a.gender)
    say("SheAlert full phone test", "", f"Speaker {a.speaker} ({a.gender}). Parts: {', '.join(parts)}.",
        f"Phone clock offset: {off} ms. Times go to {a.out}.", "",
        "On the phone BEFORE starting:  protection ON,  mode Smart,  sensitivity Standard,",
        "Test mode ON (no real SMS),  Siren OFF.", "",
        "After each act you say what the phone did. If 'Are you safe?' rings, enter the PIN, then answer.", "",
        "Press Enter to begin.")
    input()
    for p in parts:
        PARTS[p](log)
    say("DONE. Thank you!", "", f"Times saved to {a.out}.", "Keep protection ON. Connect the phone later for the results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
