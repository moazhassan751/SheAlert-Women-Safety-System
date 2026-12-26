"""Replay the phone's alarm rules on its score diary (2026-12-21).

The Android app (shealert_android, ScoreDiary.kt) writes one CSV row per detector window, numbers only:
    wall_ms,t_s,kind,voice,p_raw,p_smooth,p_motion,screen_on,media,call,decision
Copy a day's file from the phone (debug build) with:
    adb exec-out run-as com.shealert.app cat files/diary/diary_YYYYMMDD.csv > diary.csv

What this script does
  1. PARITY: replays the app's current rules (Config.TIERED_STANDARD) and checks that it reproduces the
     decisions the phone logged. If it does not, the replay cannot be trusted and the script says so.
  2. CANDIDATES: replays a fixed list of candidate rule sets (declared below, before looking at any diary)
     and reports, per hour of protection: checks (all "Are you safe?" prompts) and strong checks (the ones
     that used to be direct SOS and now get a 10 s countdown).
  3. RECALL (optional): with --staged DIARY --events CSV (start,end local times of staged shouts or
     struggles, "YYYY-MM-DD HH:MM:SS"), the share of staged events that raised any alarm in
     [start, end + 4.5 s] (the same tolerance as custom/stream_sim.evaluate_alerts).

Decision rule, fixed in advance: among candidates whose staged-event recall is not lower than the current
rules', choose the one with the fewest checks per hour on everyday diaries; ties -> fewer strong checks.
Everyday diaries count every alarm as false (the person carrying the phone notes any real event).

Usage:
  python analysis/replay_score_diary.py --everyday d1.csv [d2.csv ...] [--staged s.csv --events e.csv]
                                         [--out output/score_diary/replay.csv]
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional

import pandas as pd

# the guided test (analysis/phone_shout_test.py) adds L-hand / L-table / L-pocket (own shouts) and P-select (clips of
# training folds); P-test (frozen fold 0) is reported only, never used to choose
SELECTION_SCENES = ["A", "B", "C", "D", "L-hand", "L-table", "L-pocket", "P-select"]
DANGER_SCENES = ["A", "B", "C", "D"]   # staged scene codes: A shout+struggle, B shout, C silent struggle, D fall;
                                      # N = normal talk (a control: an alarm there is a false alarm)
GAP_S = 5.0         # a gap longer than this between rows = protection was stopped: rules restart from empty
TOL_S = 3.0 + 1.5    # an alarm counts for an event until end + 3 s (window length) + 1.5 s


# ---------------------------------------------------------------- the app's rules (mirror of Rules.kt)
class Smoother:
    def __init__(self, m: int):
        self.m, self.recent, self.sum = m, deque(), 0.0

    def push(self, p: Optional[float]) -> Optional[float]:
        v = 0.0 if p is None else p
        self.recent.append(v); self.sum += v
        if len(self.recent) > self.m:
            self.sum -= self.recent.popleft()
        return None if p is None else self.sum / self.m


class KOfN:
    def __init__(self, k: int, n: int):
        self.k, self.n, self.recent, self.count = k, n, deque(), 0

    def push(self, hit: bool) -> bool:
        self.recent.append(hit); self.count += hit
        if len(self.recent) > self.n and self.recent.popleft():
            self.count -= 1
        return self.count >= self.k


class Refractory:
    def __init__(self, seconds: float = 10.0):
        self.seconds, self.last = seconds, float("-inf")

    def fire(self, t: float, active: bool) -> bool:
        if not active or t - self.last < self.seconds:
            return False
        self.last = t
        return True


@dataclass(frozen=True)
class Point:
    threshold: float
    k: int
    n: int


@dataclass(frozen=True)
class Candidate:
    name: str
    strict: Optional[Point]                 # None: no strong audio-only alarm
    medium: Point
    motion_and: Point
    window_s: float = 10.0
    motion_check: Optional[Point] = None
    smooth_m: int = 3
    motion_ignored_when_screen_on: bool = False   # the phone is in someone's hand and in use
    motion_needs_pocket: bool = False             # proximity sensor uncovered (held in a hand): motion ignored
    audio_ignored_when_media_or_call: bool = False  # the phone itself is playing sound or in a call
    refractory_s: float = 10.0
    system: str = "tiered"   # "tiered" (Smart mode), "audio" (sound only: medium point), "motion" (motion only: motion_and)


class TieredFusion:
    """fusion_study.py "tiered" exactly as Rules.kt TieredFusion: returns NONE / CHECK / SOS per window."""

    def __init__(self, c: Candidate):
        self.c = c
        self.strict = KOfN(c.strict.k, c.strict.n) if c.strict else None
        self.medium = KOfN(c.medium.k, c.medium.n)
        self.motion_and = KOfN(c.motion_and.k, c.motion_and.n)
        self.motion_check = KOfN(c.motion_check.k, c.motion_check.n) if c.motion_check else None
        self.last_audio_medium = float("-inf")
        self.last_motion_and = float("-inf")
        self.sos_ref, self.any_ref = Refractory(c.refractory_s), Refractory(c.refractory_s)

    def on_audio(self, t: float, p: Optional[float]) -> str:
        p = float("-inf") if p is None else p
        if self.c.system == "motion":
            return "NONE"
        if self.c.system == "audio":   # Rules.kt AudioOnly: every alarm of the point is an SOS
            return "SOS" if self.sos_ref.fire(t, self.medium.push(p >= self.c.medium.threshold)) else "NONE"
        a_strict = self.strict.push(p >= self.c.strict.threshold) if self.strict else False
        a_med = self.medium.push(p >= self.c.medium.threshold)
        if a_med:
            self.last_audio_medium = t
        return self._decide(t, a_strict or (a_med and t - self.last_motion_and <= self.c.window_s), a_med)

    def on_motion(self, t: float, p: float) -> str:
        if self.c.system == "audio":
            return "NONE"
        if self.c.system == "motion":  # Rules.kt MotionOnly
            return "SOS" if self.sos_ref.fire(t, self.motion_and.push(p >= self.c.motion_and.threshold)) else "NONE"
        m_and = self.motion_and.push(p >= self.c.motion_and.threshold)
        if m_and:
            self.last_motion_and = t
        m_check = self.motion_check.push(p >= self.c.motion_check.threshold) if self.motion_check else False
        return self._decide(t, m_and and t - self.last_audio_medium <= self.c.window_s, m_check)

    def _decide(self, t: float, sos: bool, check: bool) -> str:
        sos_fired = self.sos_ref.fire(t, sos)
        any_fired = self.any_ref.fire(t, sos or check)
        return "SOS" if sos_fired else "CHECK" if any_fired else "NONE"


# The app today (Config.kt TIERED_HIGH, the default since 21 Dec, + MotionGate: motion counts only when the phone is put
# away, screen off and proximity covered, since 21 Dec 2026 ~20:45) and the candidates, declared before any test-week diary was replayed.
CURRENT = Candidate("current (app: High)", strict=Point(0.8377, 1, 4), medium=Point(0.7351, 3, 4), motion_and=Point(0.95, 2, 3),
                    motion_check=Point(0.95, 1, 1), motion_ignored_when_screen_on=True,   # Config.TIERED_HIGH
                    motion_needs_pocket=True)
CANDIDATES: List[Candidate] = [
    CURRENT,
    replace(CURRENT, name="Standard (no motion-only check)", motion_check=None),
    replace(CURRENT, name="motion-only check needs 2 of 3 windows", motion_check=Point(0.95, 2, 3)),
    replace(CURRENT, name="motion also when held with the screen off (no proximity check)", motion_needs_pocket=False),
    replace(CURRENT, name="before 21 Dec: motion used with the screen on", motion_ignored_when_screen_on=False,
            motion_needs_pocket=False),
    replace(CURRENT, name="strict 2 of 4", strict=Point(0.8377, 2, 4)),
    replace(CURRENT, name="strict 3 of 4", strict=Point(0.8377, 3, 4)),
    replace(CURRENT, name="strict 0.90", strict=Point(0.90, 1, 4)),
    replace(CURRENT, name="strict 0.90, 2 of 4", strict=Point(0.90, 2, 4)),
    replace(CURRENT, name="medium 4 of 4", medium=Point(0.7351, 4, 4)),
    replace(CURRENT, name="+ audio ignored during own media/call", audio_ignored_when_media_or_call=True),
    # Added 2026-12-26, before any diary of 21-26 Dec was pulled or replayed: the final app (22 Dec) is Standard,
    # so the stricter sound rules are also tried on top of Standard. Same decision rule as above.
    replace(CURRENT, name="Standard + strict 2 of 4", motion_check=None, strict=Point(0.8377, 2, 4)),
    replace(CURRENT, name="Standard + strict 0.90, 2 of 4", motion_check=None, strict=Point(0.90, 2, 4)),
    replace(CURRENT, name="Standard + strict 0.90, 2 of 4 + medium 4 of 4", motion_check=None,
            strict=Point(0.90, 2, 4), medium=Point(0.7351, 4, 4)),
    replace(CURRENT, name="Standard + audio ignored during own media/call", motion_check=None,
            audio_ignored_when_media_or_call=True),
]

# App versions the phone may have run (for the parity check). FINAL_27DEC = Config.kt since 2026-12-26: Standard with
# the phone-calibrated sound points, chosen with the grid in analysis/ (not one of the candidates declared above:
# no declared candidate cut checks without losing a staged clip, so the trade-off was put to the user).
STANDARD_22DEC = replace(CURRENT, name="22 Dec app: Standard", motion_check=None)
FINAL_27DEC = replace(STANDARD_22DEC, name="final app (27 Dec): Standard, sound 0.88 1/4 + 0.82 4/4",
                      strict=Point(0.88, 1, 4), medium=Point(0.82, 4, 4))
# v4, 27 Dec 00:15: strict line 0.88 -> 0.92 after the 26-27 Dec evening diary (5 checks -> 2 in 5.37 h; same
# shout-test result); chosen after seeing that diary, so later days are its clean test.
FINAL_27DEC_V4 = replace(FINAL_27DEC, name="final app v4 (27 Dec): Standard, sound 0.92 1/4 + 0.82 4/4",
                         strict=Point(0.92, 1, 4))
APP_VERSIONS: List[Candidate] = [CURRENT, STANDARD_22DEC, FINAL_27DEC, FINAL_27DEC_V4]
CANDIDATES += [FINAL_27DEC, FINAL_27DEC_V4]

# Revision point 3: the three systems of the comparison, with the app's own settings
# (Config.kt AUDIO_STANDARD for sound only, MOTION_STANDARD for motion only, TIERED_STANDARD for Smart).
SYSTEMS: List[Candidate] = [
    replace(CURRENT, name="sound only", system="audio"),
    replace(CURRENT, name="motion only", system="motion", motion_and=Point(0.9, 2, 3)),
    replace(CURRENT, name="smart (sound + motion)"),
]


# ---------------------------------------------------------------- reading and replaying a diary
def read_diary(paths: Iterable[str | Path]) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in paths]
    d = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if d.empty:
        return d
    d = d.sort_values(["wall_ms", "t_s"], kind="stable").reset_index(drop=True)
    for col in ("voice", "screen_on", "media", "call"):
        d[col] = pd.to_numeric(d[col], errors="coerce").fillna(0).astype(int)
    d["near"] = pd.to_numeric(d["near"], errors="coerce") if "near" in d else float("nan")   # 1 / 0 / NaN = unknown
    return d


def sessions(d: pd.DataFrame) -> List[pd.DataFrame]:
    """Split where protection was stopped (a gap) or the phone rebooted (t_s jumps back)."""
    if d.empty:
        return []
    t = d["t_s"].to_numpy()
    breaks = [0] + [i for i in range(1, len(t)) if t[i] - t[i - 1] > GAP_S or t[i] < t[i - 1] - 1.0] + [len(t)]
    return [d.iloc[a:b] for a, b in zip(breaks[:-1], breaks[1:]) if b > a]


def protected_hours(d: pd.DataFrame) -> float:
    return sum(float(s["t_s"].iloc[-1] - s["t_s"].iloc[0]) for s in sessions(d)) / 3600.0


@dataclass
class Replay:
    decisions: List[str] = field(default_factory=list)   # one per row (PAUSED rows -> "PAUSED")
    alarms: List[tuple] = field(default_factory=list)    # (wall_ms, "CHECK"|"SOS", kind)


def replay(d: pd.DataFrame, c: Candidate, recompute_smoothing: bool = False) -> Replay:
    out = Replay()
    for s in sessions(d):
        rules, smoother = TieredFusion(c), Smoother(c.smooth_m)
        for r in s.itertuples(index=False):
            if r.decision == "PAUSED":   # the demo simulator was running; the phone skipped these windows
                out.decisions.append("PAUSED")
                continue
            if r.kind == "A":
                voice = bool(r.voice) and not pd.isna(r.p_raw)
                if recompute_smoothing or c.smooth_m != 3:
                    p = smoother.push(float(r.p_raw) if voice else None)
                else:
                    p = None if pd.isna(r.p_smooth) else float(r.p_smooth)
                if c.audio_ignored_when_media_or_call and (r.media or r.call):
                    p = None
                dec = rules.on_audio(float(r.t_s), p)
            else:
                p = float(r.p_motion)
                if c.motion_ignored_when_screen_on and r.screen_on:
                    p = 0.0
                if c.motion_needs_pocket and getattr(r, "near", None) == 0:   # proximity uncovered: held in a hand (unknown -> screen decides)
                    p = 0.0
                dec = rules.on_motion(float(r.t_s), p)
            out.decisions.append(dec)
            if dec != "NONE":
                out.alarms.append((int(r.wall_ms), dec, r.kind))
    return out


def parity(d: pd.DataFrame, config: Optional["Candidate"] = None) -> Dict:
    """Does replaying an app version's rules (default: CURRENT) give the decisions the phone logged?"""
    r = replay(d, CURRENT if config is None else config)
    logged = d["decision"].astype(str).tolist()
    mism = [i for i, (a, b) in enumerate(zip(logged, r.decisions)) if a != b]
    alarms_logged = sum(x in ("CHECK", "SOS") for x in logged)
    return {"rows": len(d), "mismatches": len(mism), "alarms_logged": alarms_logged,
            "alarms_replayed": sum(x in ("CHECK", "SOS") for x in r.decisions),
            "first_mismatch_rows": mism[:5]}


def read_events(path: str | Path, scenes: Optional[List[str]] = None) -> List[tuple]:
    """(start_ms, end_ms + tolerance) per staged event; optional 'scene' column filters (e.g. danger scenes only)."""
    e = read_event_table(path)
    if scenes is not None and "scene" in e:
        e = e[e["scene"].isin(scenes)]
    return list(zip(e["start_ms"], e["until_ms"]))


def read_event_table(path: str | Path) -> pd.DataFrame:
    e = pd.read_csv(path)
    to_ms = lambda s: int(datetime.strptime(str(s).strip(), "%Y-%m-%d %H:%M:%S").timestamp() * 1000)
    e["start_ms"] = [to_ms(s) for s in e["start"]]
    e["until_ms"] = [to_ms(s) + int(TOL_S * 1000) for s in e["end"]]
    if "scene" not in e:
        e["scene"] = "event"
    e["scene"] = e["scene"].astype(str).str.strip()
    return e


def compare_systems(staged: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Revision point 3: per scene, how many staged events each system caught (any alarm inside the event)."""
    rows = []
    for c in SYSTEMS:
        alarms = replay(staged, c).alarms
        for scene, g in events.groupby("scene", sort=False):
            caught = sum(any(a <= w <= b for w, _, _ in alarms) for a, b in zip(g["start_ms"], g["until_ms"]))
            rows.append({"system": c.name, "scene": scene, "caught": f"{caught} / {len(g)}"})
    t = pd.DataFrame(rows)
    return t.pivot(index="system", columns="scene", values="caught").loc[[c.name for c in SYSTEMS], t["scene"].unique()]


def funnel(staged: pd.DataFrame, events: pd.DataFrame, threshold: float = CURRENT.medium.threshold) -> pd.DataFrame:
    """Revision point 4 on the phone: per staged event, did any window pass the voice check (Tier 1), did the
    judge score reach the medium line (Tier 3), and did the app raise an alarm? (Tier 2 is not in the app.)"""
    alarms = replay(staged, CURRENT).alarms
    a = staged[staged["kind"] == "A"]
    rows = []
    for e in events.itertuples(index=False):
        w = a[(a["wall_ms"] >= e.start_ms) & (a["wall_ms"] <= e.until_ms)]
        rows.append({"scene": e.scene, "windows": len(w), "voice": bool((w["voice"] == 1).any()),
                     "judge": bool((pd.to_numeric(w["p_smooth"], errors="coerce") >= threshold).any()),
                     "alarm": any(e.start_ms <= t <= e.until_ms for t, _, _ in alarms)})
    f = pd.DataFrame(rows)
    return f.groupby("scene", sort=False).agg(events=("scene", "size"), passed_voice_check=("voice", "sum"),
                                              judge_said_distress=("judge", "sum"), alarm=("alarm", "sum"))


def event_recall(alarms: List[tuple], events: List[tuple]) -> Optional[float]:
    if not events:
        return None
    hit = sum(any(a <= w <= b for w, _, _ in alarms) for a, b in events)
    return 100.0 * hit / len(events)


def evaluate(everyday: pd.DataFrame, staged: Optional[pd.DataFrame], events: List[tuple]) -> pd.DataFrame:
    hours = protected_hours(everyday)
    rows = []
    for c in CANDIDATES:
        r = replay(everyday, c)
        checks = len(r.alarms)
        strong = sum(k == "SOS" for _, k, _ in r.alarms)
        motion = sum(kind == "M" for _, _, kind in r.alarms)
        rec = event_recall(replay(staged, c).alarms, events) if staged is not None and not staged.empty else None
        rows.append({"candidate": c.name, "everyday_hours": round(hours, 2), "checks": checks,
                     "checks_per_hour": round(checks / hours, 2) if hours else None,
                     "strong_checks_per_hour": round(strong / hours, 2) if hours else None,
                     "motion_started": motion, "staged_event_recall_pct": None if rec is None else round(rec, 1)})
    return pd.DataFrame(rows)


def choose(table: pd.DataFrame) -> str:
    """The rule declared in the module docstring."""
    t = table.copy()
    base = t.loc[t["candidate"] == CURRENT.name, "staged_event_recall_pct"].iloc[0]
    if base is not None and not pd.isna(base):
        t = t[t["staged_event_recall_pct"].fillna(-1) >= base]
    t = t.sort_values(["checks_per_hour", "strong_checks_per_hour"], kind="stable")
    return str(t["candidate"].iloc[0])


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--everyday", nargs="+", required=True, help="diaries of normal life (every alarm counts as false)")
    ap.add_argument("--staged", nargs="*", default=[], help="diaries recorded during staged shouts/struggles")
    ap.add_argument("--events", help="CSV with start,end (YYYY-MM-DD HH:MM:SS, phone local time) of staged events")
    ap.add_argument("--out", default="output/score_diary/replay.csv")
    a = ap.parse_args(argv)

    everyday = read_diary(a.everyday)
    if a.events:   # the staged session is not everyday life: drop it (plus 2 min either side) from the everyday diaries
        ev = read_event_table(a.events)
        lo, hi = ev["start_ms"].min() - 120_000, ev["until_ms"].max() + 120_000
        everyday = everyday[(everyday["wall_ms"] < lo) | (everyday["wall_ms"] > hi)].reset_index(drop=True)
    # the phone may have run any app version: check each, and judge parity by the one that matches best
    checked = {c.name: parity(everyday, c) for c in APP_VERSIONS}
    for name, q in checked.items():
        print(f"  parity if the phone ran {name}: {q['mismatches']} of {q['rows']} decisions differ")
    best = min(checked, key=lambda n: checked[n]["mismatches"])
    p = checked[best]
    print(f"Parity with the phone ({best}): {p['rows']} rows, {p['mismatches']} decisions differ "
          f"(phone logged {p['alarms_logged']} alarms, replay gives {p['alarms_replayed']})")
    if p["mismatches"]:
        print(f"  WARNING: the replay does not match the phone (first rows {p['first_mismatch_rows']}); "
              "treat the comparison below with care.")
    staged = read_diary(a.staged) if a.staged else None
    events = read_events(a.events, SELECTION_SCENES) if a.events else []
    table = evaluate(everyday, staged, events)
    pd.set_option("display.width", 160)
    print(table.to_string(index=False))
    note = "" if events else " (no staged events given: fewest checks only, recall NOT checked)"
    print(f"\nChosen by the declared rule: {choose(table)}{note}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"Saved {out}")
    if staged is not None and not staged.empty and a.events:
        ev = read_event_table(a.events)
        comp, fun = compare_systems(staged, ev), funnel(staged, ev)
        print("\nRevision point 3 - staged events caught (same windows, three systems):\n" + comp.to_string())
        print("\nRevision point 4 - where staged events were lost on the phone:\n" + fun.to_string())
        comp.to_csv(out.with_name(out.stem + "_systems.csv"))
        fun.to_csv(out.with_name(out.stem + "_funnel.csv"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
