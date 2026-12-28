"""Results of the real-phone tests of 27-28 Dec 2026, one report per panel point.

Inputs
  * the phone's score diaries (a folder or files; pulled with
    `adb exec-out run-as com.shealert.app tar cf - files/diary > diary.tar`),
  * the act times written by phone_full_test.py (events.csv; several files may be given),
  * optional: the resource samples of phone_resources.py (resources.csv) and battery marks (battery.csv).

What it reports (Markdown, plus CSV tables next to it)
  0. Parity: replaying the v4/v5 app rules on the diary gives the decisions the phone logged (else the replayed
     sound-only / motion-only numbers cannot be trusted).
  1. Detection on the real phone, per act: what the phone itself did (its logged CHECK/SOS), what the person saw,
     per speaker, gender, place and noise (panel: audio, diverse speakers, unseen environment).
  2. Real synchronised fusion (panel point 3): the same acts replayed through Smart, sound only and motion only.
  3. Funnel per tier (panel point 4): windows -> voice check -> judge >= medium line -> alarm, for acts and for
     everyday life.
  4. Time from the start of an act to the alarm (NFR-4): median and 95th percentile.
  5. Everyday false alarms per protected hour (panel point 7), outside the acts, night and day apart.
  6. Scream check (record only): screams heard per act, and record-only fires per everyday hour.
  7. Resources (panel point 6): CPU %, memory, judge time per call, battery % per hour.

Usage:
  py -3.12 shealert_audio_pipeline/analysis/phone_full_results.py --diary <folder> --events <events.csv>
      [--resources resources.csv] [--battery battery.csv] [--stats stats.json] [--out <folder>]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_score_diary as R  # noqa: E402

V5 = R.FINAL_27DEC_V4          # v5 has the same alarm rules as v4 (the scream check is record-only by default)
SMART = replace(V5, name="Smart (sound + motion), the app")
SOUND_ONLY = replace(V5, name="sound only (0.82, 4 of 4)", system="audio")              # Config.AUDIO_STANDARD
MOTION_ONLY = replace(V5, name="motion only (0.90, 2 of 3)", system="motion",
                      motion_and=R.Point(0.90, 2, 3))                                   # Config.MOTION_STANDARD
SYSTEMS = [SMART, SOUND_ONLY, MOTION_ONLY]
MEDIUM, STRICT = V5.medium.threshold, V5.strict.threshold
EVENT_MARGIN_MS = 60_000       # everyday life = more than 60 s away from any staged act
START_WIDEN_MS = 1000          # phone_full_test.py writes the start 1 s early
# The phone needs more time after the act than the replay tolerance (end + 3 s window + 1.5 s for 4 of 4):
# the app's Smoother(3) adds 1 s and one judge call ~0.2 s. On 28 Dec the shout + struggle alarm came 5.4 s
# after the written end, during the quiet part, so acts keep their alarms for 1.5 s more (quiet lasts 14 s).
PHONE_LAG_MS = 1500


def diary_files(args: List[str]) -> List[Path]:
    out = []
    for a in map(Path, args):
        out += sorted(p for p in a.rglob("diary_*.csv")) if a.is_dir() else [a]
    return out


def load_events(paths: List[str]) -> pd.DataFrame:
    frames = [R.read_event_table(p) for p in paths]
    e = pd.concat(frames, ignore_index=True).sort_values("start_ms").reset_index(drop=True)
    for col in ("part", "detail", "speaker", "gender", "place", "observed"):
        e[col] = e[col].astype(str).str.strip() if col in e else ""
    e["until_ms"] = e["until_ms"] + PHONE_LAG_MS
    e["danger"] = e["scene"] != "N"      # N = must not ring; every other scene (A-D, older L-*/P-* codes) is danger
    return e


def alarms_in(alarms: List[tuple], a: int, b: int) -> List[tuple]:
    return [x for x in alarms if a <= x[0] <= b]


def logged_alarms(d: pd.DataFrame) -> List[tuple]:
    m = d["decision"].astype(str).isin(["CHECK", "SOS"])
    return [(int(w), k, kind) for w, k, kind in zip(d.loc[m, "wall_ms"], d.loc[m, "decision"], d.loc[m, "kind"])]


def per_act(d: pd.DataFrame, e: pd.DataFrame) -> pd.DataFrame:
    """One row per act: the phone's own result, the replayed systems, the funnel and the delay."""
    phone = logged_alarms(d)
    replays = {c.name: R.replay(d, c).alarms for c in SYSTEMS}
    a_rows = d[d["kind"] == "A"]
    has_scream = "scream" in d.columns
    rows = []
    for ev in e.itertuples(index=False):
        w = a_rows[(a_rows["wall_ms"] >= ev.start_ms) & (a_rows["wall_ms"] <= ev.until_ms)]
        hit = alarms_in(phone, ev.start_ms, ev.until_ms)
        r = {"start": ev.start, "scene": ev.scene, "part": ev.part, "detail": ev.detail, "speaker": ev.speaker,
             "gender": ev.gender, "place": ev.place, "observed": ev.observed, "danger": ev.danger,
             "diary_windows": len(w),
             "phone_alarm": bool(hit), "phone_kind": hit[0][1] if hit else "",
             "phone_delay_s": round((hit[0][0] - ev.start_ms - START_WIDEN_MS) / 1000, 1) if hit else np.nan,
             "voice_check": bool((w["voice"] == 1).any()),
             "max_p": round(float(pd.to_numeric(w["p_smooth"], errors="coerce").max()), 3) if len(w) else np.nan,
             "scream_heard": bool((pd.to_numeric(w["scream"], errors="coerce") == 1).any()) if has_scream else False,
             "max_p_scream": (round(float(pd.to_numeric(w["p_scream"], errors="coerce").max()), 3)
                              if has_scream and len(w) else np.nan)}
        r["judge_medium"] = bool(r["max_p"] >= MEDIUM) if not np.isnan(r["max_p"]) else False
        for c in SYSTEMS:
            r[c.name] = bool(alarms_in(replays[c.name], ev.start_ms, ev.until_ms))
        rows.append(r)
    return pd.DataFrame(rows)


def rate(x: pd.Series) -> str:
    n, k = len(x), int(x.sum())
    return f"{k} / {n} ({100 * k / n:.0f} %)" if n else "-"


def md(t: pd.DataFrame) -> str:
    if t.empty:
        return "_(no rows)_\n"
    t = t.reset_index() if not isinstance(t.index, pd.RangeIndex) else t
    cols = [str(c) for c in t.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def agreement(acts: pd.DataFrame) -> str:
    seen = acts[acts["observed"].isin(["nothing", "rang", "sos"])]
    if seen.empty:
        return "- (no answers from the person in these event files)\n"
    ok = int(((seen["observed"] != "nothing") == seen["phone_alarm"]).sum())
    return f"- The person's own answer agrees with the diary in {ok} of {len(seen)} acts.\n"


def group_rate(acts: pd.DataFrame, by: List[str], col: str = "phone_alarm") -> pd.DataFrame:
    if acts.empty:
        return pd.DataFrame()
    return acts.groupby(by, sort=False)[col].apply(rate).rename("rang (phone)").to_frame()


def everyday(d: pd.DataFrame, e: pd.DataFrame) -> pd.DataFrame:
    """Diary rows more than EVENT_MARGIN_MS away from every act."""
    if e.empty:
        return d
    keep = np.ones(len(d), dtype=bool)
    w = d["wall_ms"].to_numpy()
    for a, b in zip(e["start_ms"], e["until_ms"]):
        keep &= ~((w >= a - EVENT_MARGIN_MS) & (w <= b + EVENT_MARGIN_MS))
    return d[keep]


def everyday_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    hour = pd.to_datetime(d["wall_ms"], unit="ms", utc=True).dt.tz_convert("Asia/Karachi").dt.hour
    for label, mask in [("night 00:00-07:00", hour < 7), ("day 07:00-24:00", hour >= 7), ("all", hour >= 0)]:
        part = d[mask.to_numpy()]
        h = R.protected_hours(part)
        al = logged_alarms(part)
        sc = int((pd.to_numeric(part.get("scream", pd.Series(dtype=float)), errors="coerce") == 1).sum())
        checks, strong = len(al), sum(k == "SOS" for _, k, _ in al)
        rows.append({"period": label, "protected_h": round(h, 2), "checks": checks,
                     "checks_per_h": round(checks / h, 2) if h else None, "strong (15 s)": strong,
                     "scream_fires_record_only": sc, "scream_fires_per_h": round(sc / h, 2) if h else None})
    return pd.DataFrame(rows)


def funnel_everyday(d: pd.DataFrame) -> pd.DataFrame:
    a = d[d["kind"] == "A"]
    p = pd.to_numeric(a["p_smooth"], errors="coerce")
    n = len(a)
    steps = [("all 3 s sound windows (every 0.5 s)", n), ("passed the voice check (Tier 1)", int((a["voice"] == 1).sum())),
             (f"judge >= medium line {MEDIUM}", int((p >= MEDIUM).sum())), (f"judge >= strict line {STRICT}", int((p >= STRICT).sum())),
             ("alarms (checks) after the k-of-n rules", len([x for x in logged_alarms(d) if x[2] == "A"]))]
    return pd.DataFrame([{"step": s, "windows": k, "share of all": f"{100 * k / n:.2f} %" if n else "-"} for s, k in steps])


def resources_section(res: Optional[str], bat: Optional[str], stats: Optional[str]) -> str:
    out = []
    if res and Path(res).exists():
        r = pd.read_csv(res)
        g = r.groupby("label").agg(samples=("cpu_pct", "size"), cpu_mean=("cpu_pct", "mean"), cpu_p95=("cpu_pct", lambda x: x.quantile(.95)),
                                   pss_mb_mean=("pss_mb", "mean"), pss_mb_max=("pss_mb", "max")).round(1)
        out += ["CPU % is of one core (100 % = one core fully busy); PSS = the app's share of RAM.\n", md(g)]
    if stats and Path(stats).exists():
        s = json.loads(Path(stats).read_text())
        calls, ms_total = s.get("judge_calls"), s.get("judge_ms_total")
        if calls and ms_total is not None:
            out.append(f"Judge on the phone: {calls:,} calls, {ms_total / 1000:.1f} s in total = "
                       f"**{ms_total / calls:.0f} ms per call** over {s.get('protected_s', 0) / 3600:.1f} protected hours "
                       f"(stats.json, counted since the app was installed).\n")
    if bat and Path(bat).exists():
        b = pd.read_csv(bat)
        b["t"] = pd.to_datetime(b["time"])
        rows = []
        for (i, x), (_, y) in zip(b.iloc[:-1].iterrows(), b.iloc[1:].iterrows()):
            h = (y["t"] - x["t"]).total_seconds() / 3600
            # a mark taken while plugged in, with "unplug now" in its note, starts a span: phone_resources.py
            # asks for the mark first and the unplugging right after it
            unplug_next = "unplug now" in str(x.get("note", ""))
            if h > 0 and (not x.get("plugged", 0) or unplug_next):
                rows.append({"from": x["time"], "to": y["time"], "hours": round(h, 2), "level": f"{x['level']} -> {y['level']} %",
                             "pct_per_h": round((x["level"] - y["level"]) / h, 2), "note": x.get("note", "")})
        out += ["Battery between marks (unplugged spans only; the whole phone, not only the app):\n", md(pd.DataFrame(rows))]
    return "\n".join(out) if out else "_(no resource files given)_\n"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--diary", nargs="+", required=True)
    ap.add_argument("--events", nargs="*", default=[])
    ap.add_argument("--resources"); ap.add_argument("--battery"); ap.add_argument("--stats")
    ap.add_argument("--out", default="shealert_audio_pipeline/output/phone_tests_2026-12-27")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    files = diary_files(a.diary)
    d = R.read_diary(files)
    if d.empty:
        raise SystemExit("no diary rows found")
    e = load_events(a.events) if a.events else pd.DataFrame(columns=["start_ms", "until_ms", "scene"])
    first, last = (datetime.fromtimestamp(d["wall_ms"].iloc[k] / 1000).strftime("%Y-%m-%d %H:%M") for k in (0, -1))

    rep = [f"# SheAlert real-phone test results\n",
           f"Diary: {len(files)} file(s), {len(d):,} windows, {first} to {last}, {R.protected_hours(d):.2f} protected hours. "
           f"Acts: {len(e)}. Rules: {V5.name}.\n"]

    p = R.parity(d, V5)
    rep += ["## 0. Parity (can the replay be trusted?)\n",
            f"Replaying the app's rules gives {p['alarms_replayed']} alarms; the phone logged {p['alarms_logged']}; "
            f"rows that differ: {p['mismatches']} of {p['rows']:,}. "
            + ("**Exact match.**" if p["mismatches"] == 0 else
               "Not exact: differences come from rows of another app version or from paused windows; sections 1, 3, 4 and 5 "
               "use what the phone logged, only section 2 uses the replay.") + "\n"]

    acts = per_act(d, e) if len(e) else pd.DataFrame()
    if not acts.empty:
        acts.to_csv(out / "acts.csv", index=False)
        dang, safe = acts[acts["danger"]], acts[~acts["danger"]]
        rep += ["## 1. Detection on the real phone (what the phone itself did)\n",
                f"- Danger acts (shouts, screams, struggles, falls) that rang: **{rate(dang['phone_alarm'])}**",
                f"- Acts that must not ring and rang anyway: **{rate(safe['phone_alarm'])}**",
                agreement(acts),
                "Per act:\n", md(group_rate(acts, ["scene", "detail"])),
                "Danger acts per speaker:\n", md(group_rate(dang, ["speaker", "gender"])),
                "Danger acts per place of the phone:\n", md(group_rate(dang, ["part", "place"]))]

        rep += ["## 2. Real synchronised fusion vs each sensor alone (panel point 3)\n",
                "The same acts, recorded once with sound and motion together, replayed through the three systems "
                "(scene A shout + struggle, B shout, C silent struggle, D fall, N must not ring).\n"]
        t = acts.groupby("scene", sort=False)[[c.name for c in SYSTEMS]].agg(rate).T
        t.index.name = "system"
        rep += [md(t)]

        rep += ["## 3. Funnel per tier (panel point 4)\n", "Staged acts (did any window of the act pass each step?):\n"]
        f = acts.groupby("scene", sort=False).agg(acts=("scene", "size"), passed_voice_check=("voice_check", "sum"),
                                                   judge_at_medium=("judge_medium", "sum"), alarm=("phone_alarm", "sum"))
        rep += [md(f)]
    every = everyday(d, e)
    rep += ["Everyday life (all windows outside the acts):\n", md(funnel_everyday(every))]

    if not acts.empty:
        timed = acts["danger"] & acts["phone_alarm"] & (acts["part"] != "checklist")   # checklist spans are minutes long
        delays = acts.loc[timed, "phone_delay_s"].dropna()
        rep += ["## 4. Time from the start of the act to the alarm (NFR-4)\n",
                (f"{len(delays)} caught acts: median **{delays.median():.1f} s**, 95th percentile {delays.quantile(.95):.1f} s, "
                 f"fastest {delays.min():.1f} s. Includes the 3 s sound window and the k-of-n rule; measured from the "
                 f"'NOW' on the laptop.\n") if len(delays) else "_(no caught acts)_\n"]

    rep += ["## 5. Everyday false alarms per protected hour (panel point 7)\n",
            "Every alarm outside the acts counts as false unless the person noted a real event.\n", md(everyday_table(every))]
    al = logged_alarms(every)
    if al:
        rows = [{"time": datetime.fromtimestamp(w / 1000).strftime("%Y-%m-%d %H:%M:%S"), "kind": k,
                 "started by": "sound" if kind == "A" else "motion"} for w, k, kind in al]
        rep += ["Every everyday alarm (label each one with what was happening):\n", md(pd.DataFrame(rows))]

    if not acts.empty and "scream" in d.columns:
        sc = acts[acts["detail"].str.contains("scream")]
        rep += ["## 6. Scream check (record only in v5)\n",
                f"Screams heard by the scream check: **{rate(sc['scream_heard'])}**; the judge rang for {rate(sc['phone_alarm'])}.\n",
                "Scream check fired during acts that must not ring: "
                f"{rate(acts.loc[~acts['danger'], 'scream_heard'])}.\n"]

    rep += ["## 7. Resources (panel point 6)\n", resources_section(a.resources, a.battery, a.stats)]
    (out / "report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))
    print(f"\nwritten: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
