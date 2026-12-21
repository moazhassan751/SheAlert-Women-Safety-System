"""Replay of the phone's score diary: the Python rules must behave like Rules.kt (see RulesTest.kt)."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import replay_score_diary as rsd  # noqa: E402


def _audio(t, p, decision="NONE", screen=0, wall0=1_700_000_000_000):
    return {"wall_ms": wall0 + int(t * 1000), "t_s": t, "kind": "A", "voice": int(p is not None),
            "p_raw": p, "p_smooth": p, "p_motion": None, "screen_on": screen, "media": 0, "call": 0, "decision": decision}


def _motion(t, p, decision="NONE", screen=0, wall0=1_700_000_000_000):
    return {"wall_ms": wall0 + int(t * 1000), "t_s": t, "kind": "M", "voice": 0, "p_raw": None, "p_smooth": None,
            "p_motion": p, "screen_on": screen, "media": 0, "call": 0, "decision": decision}


CFG = rsd.Candidate("t", strict=rsd.Point(0.8, 1, 1), medium=rsd.Point(0.5, 1, 1), motion_and=rsd.Point(0.95, 1, 1))


def test_strong_sound_is_sos_weak_sound_is_check():
    f = rsd.TieredFusion(CFG)
    assert f.on_audio(100.0, 0.9) == "SOS"
    g = rsd.TieredFusion(CFG)
    assert g.on_audio(300.0, 0.6) == "CHECK"


def test_sound_and_struggle_together_is_sos_and_refractory_holds():
    f = rsd.TieredFusion(CFG)
    assert f.on_audio(100.0, 0.6) == "CHECK"
    assert f.on_motion(104.0, 0.97) == "SOS"    # struggle joins the sound: escalates (own SOS refractory)
    assert f.on_motion(104.5, 0.97) == "NONE"   # then 10 s of quiet
    g = rsd.TieredFusion(CFG)
    assert g.on_motion(200.0, 0.97) == "NONE"   # motion alone never alarms without a motion-check point
    assert g.on_audio(205.0, 0.6) == "SOS"


def test_smoother_counts_silent_windows_as_zero():
    s = rsd.Smoother(3)
    assert s.push(0.9) == 0.3
    assert s.push(None) is None
    assert abs(s.push(0.9) - 0.6) < 1e-12


def test_parity_detects_matching_and_mismatching_logs():
    rows = [_audio(0.5 * i, None) for i in range(10)] + [_audio(5.5, 0.9, "SOS")]
    d = pd.DataFrame(rows)
    assert rsd.parity(d)["mismatches"] == 0
    d.loc[len(d) - 1, "decision"] = "NONE"
    assert rsd.parity(d)["mismatches"] == 1


def test_gap_restarts_the_rules_and_hours_skip_the_gap():
    rows = [_audio(0.0, 0.76), _audio(0.5, 0.76)] + [_audio(100.0 + 0.5 * i, 0.76) for i in range(2)]
    d = rsd.read_diary([]) if False else pd.DataFrame(rows)
    assert len(rsd.sessions(d)) == 2
    assert abs(rsd.protected_hours(d) - 1.0 / 3600) < 1e-9


def test_screen_on_gate_removes_motion_alarms_only_when_enabled():
    c = replace(CFG, motion_check=rsd.Point(0.95, 1, 1))
    rows = [_motion(1.0 * i, 0.97, screen=1) for i in range(3)]
    d = pd.DataFrame(rows)
    assert len(rsd.replay(d, c).alarms) == 1
    assert len(rsd.replay(d, replace(c, motion_ignored_when_screen_on=True)).alarms) == 0


def test_event_recall_and_choice_rule():
    alarms = [(10_000, "CHECK", "A")]
    assert rsd.event_recall(alarms, [(9_000, 12_000), (50_000, 60_000)]) == 50.0
    table = pd.DataFrame([
        {"candidate": rsd.CURRENT.name, "checks_per_hour": 2.0, "strong_checks_per_hour": 1.0, "staged_event_recall_pct": 80.0},
        {"candidate": "fewer but misses", "checks_per_hour": 0.5, "strong_checks_per_hour": 0.0, "staged_event_recall_pct": 60.0},
        {"candidate": "fewer and keeps recall", "checks_per_hour": 1.0, "strong_checks_per_hour": 0.2, "staged_event_recall_pct": 80.0},
    ])
    assert rsd.choose(table) == "fewer and keeps recall"


def test_staged_session_compares_three_systems_and_funnel(tmp_path):
    from datetime import datetime
    wall0 = int(datetime(2026, 12, 23, 15, 0, 0).timestamp() * 1000)
    rows = []
    for i in range(60):                       # 0-30 s: a shout with a struggle from 10 s, quiet otherwise
        t = 0.5 * i
        p = 0.8 if 10 <= t < 13 else None
        rows.append(_audio(t, p, wall0=wall0))
        if i % 2 == 0:
            rows.append(_motion(t, 0.97 if 10 <= t < 14 else 0.1, wall0=wall0))
    d = pd.DataFrame(rows).sort_values("wall_ms", kind="stable")
    ev_path = tmp_path / "events.csv"
    pd.DataFrame({"start": ["2026-12-23 15:00:10", "2026-12-23 15:00:20"], "end": ["2026-12-23 15:00:13", "2026-12-23 15:00:25"],
                  "scene": ["A", "N"]}).to_csv(ev_path, index=False)
    ev = rsd.read_event_table(ev_path)
    comp = rsd.compare_systems(d, ev)
    assert list(comp.index) == [c.name for c in rsd.SYSTEMS]
    assert comp.loc["sound only", "A"] == "1 / 1" and comp.loc["motion only", "A"] == "1 / 1"
    assert comp.loc["smart (sound + motion)", "A"] == "1 / 1" and comp.loc["smart (sound + motion)", "N"] == "0 / 1"
    f = rsd.funnel(d, ev)
    assert f.loc["A", "passed_voice_check"] == 1 and f.loc["A", "judge_said_distress"] == 1 and f.loc["A", "alarm"] == 1
    assert f.loc["N", "passed_voice_check"] == 0
    assert rsd.read_events(ev_path, rsd.DANGER_SCENES) == [(ev.loc[0, "start_ms"], ev.loc[0, "until_ms"])]


def test_main_end_to_end(tmp_path):
    rows = [_audio(0.5 * i, None) for i in range(20)] + [_audio(10.5, 0.9, "SOS")]
    p = tmp_path / "diary.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    out = tmp_path / "replay.csv"
    assert rsd.main(["--everyday", str(p), "--out", str(out)]) == 0
    t = pd.read_csv(out)
    assert set(t["candidate"]) == {c.name for c in rsd.CANDIDATES}
    assert int(t.loc[t["candidate"] == rsd.CURRENT.name, "checks"].iloc[0]) == 1


def test_staged_block_is_not_counted_as_everyday(tmp_path):
    from datetime import datetime
    wall0 = int(datetime(2026, 12, 23, 15, 0, 0).timestamp() * 1000)
    rows = [_audio(0.5 * i, None, wall0=wall0) for i in range(20)] + [_audio(10.5, 0.9, "SOS", wall0=wall0)]
    p = tmp_path / "diary.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    ev = tmp_path / "events.csv"
    pd.DataFrame({"start": ["2026-12-23 15:00:10"], "end": ["2026-12-23 15:00:11"], "scene": ["B"]}).to_csv(ev, index=False)
    out = tmp_path / "replay.csv"
    assert rsd.main(["--everyday", str(p), "--staged", str(p), "--events", str(ev), "--out", str(out)]) == 0
    t = pd.read_csv(out)
    cur = t[t["candidate"] == rsd.CURRENT.name].iloc[0]
    assert cur["checks"] == 0 and cur["staged_event_recall_pct"] == 100.0
    assert (tmp_path / "replay_systems.csv").exists() and (tmp_path / "replay_funnel.csv").exists()


def test_motion_held_in_hand_is_ignored_only_when_proximity_says_so():
    c = replace(CFG, motion_check=rsd.Point(0.95, 1, 1), motion_needs_pocket=True)
    rows = [_motion(10.0 * i, 0.97) for i in range(3)]          # screen off, 10 s apart: three separate alarms
    for r, near in zip(rows, (1, 0, None)):
        r["near"] = near
    d = rsd.read_diary([]) if False else pd.DataFrame(rows)
    d["near"] = pd.to_numeric(d["near"], errors="coerce")
    times = [w for w, _, _ in rsd.replay(d, c).alarms]
    assert times == [rows[0]["wall_ms"], rows[2]["wall_ms"]]   # in pocket and unknown count; held in a hand does not
