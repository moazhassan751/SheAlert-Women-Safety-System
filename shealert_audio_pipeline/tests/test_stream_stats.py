"""custom/stream_stats.py: alarm precision and where false alarms happen."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

EVENTS = [{"start_s": 10.0, "end_s": 12.0, "label": 0}, {"start_s": 30.0, "end_s": 33.0, "label": 1},
          {"start_s": 50.0, "end_s": 52.0, "label": 2}, {"start_s": 70.0, "end_s": 72.0, "label": 0}]


def test_false_alarm_places():
    from custom.stream_stats import false_alarm_places

    alerts = [13.0, 34.0, 53.5, 90.0, 71.0, 16.0, 16.6]  # 16.0 is inside 12 + 3 + 1.5 = 16.5; 16.6 is not
    assert false_alarm_places(alerts, EVENTS) == {"Distress": 3, "Aggression": 1, "Normal": 1, "background": 2}


def test_alarm_level_precision_recall():
    from custom.stream_stats import alarm_level

    ends = np.arange(0, 100, 0.5) + 3.0
    p = np.zeros(len(ends))
    for t in (13.0, 13.5, 34.0, 34.5):  # one alarm on the first Distress phrase, one during Aggression
        p[np.searchsorted(ends, t)] = 1.0
    frame = pd.DataFrame({"end_s": ends, "p_distress": p})
    r = alarm_level([(frame, EVENTS, 1.0)], {"threshold": 0.5, "k": 2, "n": 2})
    assert (r["alarms"], r["true_alarms"], r["false_alarms"], r["events_caught"], r["events"]) == (2, 1, 1, 1, 2)
    assert (r["alarm_precision_pct"], r["event_recall_pct"], r["f1_pct"]) == (50.0, 50.0, 50.0)
    assert r["false_alarm_places"] == {"Aggression": 1, "Normal": 0, "background": 0}
