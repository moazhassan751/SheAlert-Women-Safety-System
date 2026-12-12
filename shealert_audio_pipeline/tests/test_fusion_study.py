"""Unit tests for fusion/fusion_study.py: alarm logic, scoring, time alignment, selection, and one synthetic stream."""
import numpy as np
import pandas as pd

from fusion import fusion_study as fs


def test_k_of_n_and_recent():
    hit = np.array([1, 0, 1, 1, 0, 0, 0], bool)
    assert fs.k_of_n(hit, 2, 3).tolist() == [False, False, True, True, True, False, False]
    assert fs.recent(np.array([0, 1, 0, 0, 0], bool), 2).tolist() == [False, True, True, False, False]


def test_alarm_times_refractory():
    tau = np.arange(0, 30, 0.5)
    act = np.zeros(len(tau), bool)
    act[[2, 3, 10, 30, 31]] = True          # 1.0, 1.5, 5.0, 15.0, 15.5 s
    assert fs.alarm_times(act, tau, 10.0).tolist() == [1.0, 15.0]


def test_score_hits_false_and_ignore():
    spans = np.array([[10.0, 20.0], [50.0, 60.0]])
    ignore = np.array([[100.0, 110.0]])
    hits, n, fa = fs.score(np.array([12.0, 15.0, 30.0, 105.0]), spans, ignore)
    assert (hits, n, fa) == (1, 2, 1)          # 30 s is false; 105 s is ignored
    assert fs.score(np.array([]), spans, ignore) == (0, 2, 0)
    assert fs.score(np.array([5.0]), np.zeros((0, 2)), np.zeros((0, 2))) == (0, 0, 1)


def test_motion_on_audio_grid_uses_finished_windows_only():
    vals = np.arange(10, dtype=float)          # window j covers [j, j + 2] s
    tau = np.array([1.0, 2.0, 2.5, 3.0, 11.9, 20.0])
    assert fs.motion_on_audio_grid(vals, tau).tolist() == [0.0, 0.0, 0.0, 1.0, 9.0, 0.0]


def test_rolling_max():
    assert fs.rolling_max(np.array([1.0, 3.0, 2.0, 0.0, 0.0]), 2).tolist() == [1.0, 3.0, 3.0, 2.0, 0.0]


def test_choose_budget_and_fallback():
    rows = pd.DataFrame(dict(select_score=[90.0, 70.0, 60.0], fa_per_h=[9.0, 1.5, 0.5], checks_per_h=[0, 0, 0]))
    assert fs.choose(rows, 2.0)["select_score"] == 70.0
    r = fs.choose(rows, 0.1)
    assert r["fa_per_h"] == 0.5 and not r["budget_met"]


def _stream():
    tau = np.arange(3.0, 603.0, 0.5)             # 10 minutes of decision times
    p = np.full(len(tau), 0.1)
    p[(tau >= 100) & (tau < 104)] = 0.9          # a scream at 100 s
    p[(tau >= 300) & (tau < 302)] = 0.6          # a weaker sound at 300 s, no event
    dist = np.array([[98.0, 104.0 + fs.TAIL_S]])
    return dict(tau=tau, p=p, hours=600 / 3600, kind="mixed", distress=dist,
                distress_raw=[dict(start_s=98.0, end_s=104.0, label=0)])


def test_evaluate_stream_audio_motion_and():
    s = _stream()
    ops = {b: dict(threshold=0.8 if b <= 2 else 0.5, k=1, n=1) for b in fs.AUDIO_BUDGETS}
    track = np.zeros(610)
    track[299:303] = 0.97                         # the phone shakes at 300 s, together with the weaker sound
    passes = {"everyday": dict(track=track, spans=s["distress"], ignore=np.zeros((0, 2)))}
    grid = [("audio", (1.0,)), ("audio", (30.0,)), ("motion", (0.95, (1, 1))), ("and", (30.0, 0.95, (1, 1), 10.0)),
            ("tiered", (1.0, 30.0, 0.95, (1, 1), 10.0, None))]
    r = fs.evaluate_stream(s, ops, passes, grid)
    assert r[("audio", (1.0,), "everyday")] == dict(sos_hits=1, events=1, false_sos=0, any_hits=1, false_checks=0)
    assert r[("audio", (30.0,), "everyday")]["false_sos"] == 1            # the weaker sound
    assert r[("motion", (0.95, (1, 1)), "everyday")]["false_sos"] == 1    # the shake
    assert r[("and", (30.0, 0.95, (1, 1), 10.0), "everyday")]["false_sos"] == 1   # both agree at 300 s
    t = r[("tiered", (1.0, 30.0, 0.95, (1, 1), 10.0, None), "everyday")]
    assert t["sos_hits"] == 1 and t["false_sos"] == 1


def test_build_passes_inserts_threat_at_every_scream():
    s = _stream()
    motion = dict(everyday=[np.zeros(50), np.full(30, 0.1)], threat=[np.full(12, 0.99)], fall=[np.full(8, 0.98)])
    ps = fs.build_passes(s, motion, np.random.default_rng(0))
    assert set(ps) == {"everyday", "both", "motion_only", "fall"}
    assert ps["everyday"]["track"].max() <= 0.1
    assert ps["both"]["track"][95:115].max() == 0.99 and len(ps["both"]["spans"]) == 1
    mo = ps["motion_only"]
    assert len(mo["spans"]) >= 2 and np.array_equal(mo["ignore"], s["distress"])
    d0, d1 = s["distress"][0]
    for a, b in mo["spans"]:                     # clear of the scream
        assert b < d0 or a > d1


def test_both_within_fires_only_while_one_channel_is_active():
    a = np.array([1, 1, 0, 0, 0, 0, 0, 0], bool)
    m = np.array([0, 0, 0, 1, 1, 0, 0, 0], bool)
    assert fs.both_within(a, m, 4).tolist() == [False, False, False, True, True, False, False, False]
    assert not fs.both_within(a, m, 1).any()


def test_everyday_track_keeps_each_recordings_share_of_time():
    pool = [np.ones(5)] * 10 + [np.zeros(50)]          # half the time is 'ones'
    tr = fs.everyday_track(pool, 200_000, np.random.default_rng(0))
    assert abs(tr.mean() - 0.5) < 0.02
