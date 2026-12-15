"""Audio + motion fusion study: audio alone vs motion alone vs fused, on SIMULATED pairings of held-out data.

There is no recording with both a phone microphone and an IMU of the same incident. So every number here pairs two
independent held-out sources on one timeline, and ASSUMES the two are independent in everyday life (a loud TV does
not make the phone shake). Real correlation (shouting at a cricket match while jumping) would add false alarms to the
AND-type rules. Every table carries this label.

Sources (both held out from the models that score them):
  * audio: experiment-5 judge p(Distress) on the simulated custom-Urdu streams (output/gated_cascade/stream_probs_*.npz).
    validation = fold-4 streams, judge trained on folds 1-3 (retrained here, custom/gated_cascade.py);
    test       = frozen fold-0 streams, experiment 5's SAVED judge (reproduces the published test numbers exactly).
  * motion: leave-one-subject-out predictions of motion_rf_v2's recipe (mean of 3 random-forest seeds), from
    shealert_motion_pipeline/outputs/motion_stream_oof.npz. validation = subjects S01-S03 (+ their MobiAct partners),
    test = S04-S06.
Each audio stream gets a motion track built from everyday motion recordings (own Normal + MobiAct daily activity).
Scenarios (separate passes over the same timeline):
  everyday    : no motion threat; audio Distress events present. False alarms are counted here.
  audio_only  : the Distress events of the everyday pass (phone in a bag: it hears but does not feel).
  both        : a held-out Struggle/Forced recording starts within +-3 s of every Distress event (scream + struggle).
  motion_only : threat recordings inserted every 60-150 s away from Distress events (a silent struggle);
                alarms inside Distress events are ignored in this pass.
  fall        : the same with fall recordings (reported, not used for selection).
Policies (the alarm rule is the same as everywhere: k of the last n windows, 10 s refractory):
  audio, motion   : one channel alone (audio at experiment 5's operating points).
  or              : either channel.
  and             : both channels active within W seconds.
  weighted        : w * p_audio + (1 - w) * p_motion (max of the last 5 s) >= threshold, k of n (a weighted late fusion).
  tiered          : SOS at once when the strict audio point fires OR audio and motion agree within W;
                    an "Are you safe?" check (PIN countdown, user cancels) when one channel alone fires.
Selection (pre-declared): on validation only, for every policy and false-alarm budget (1, 2, 5 per hour; for tiered:
false checks per hour, with false SOS <= 0.5/h), the setting with the best MEAN recall over both / audio_only /
motion_only. Test: the chosen settings, scored once over 20 random pairings; recall CIs use one pairing's event count.

Run (repo venv):  python fusion/fusion_study.py
Writes output/fusion_study/{fusion_test_results.csv, fusion_val_choices.csv, fusion_study.json, fusion_log.txt}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PIPE = Path(__file__).resolve().parents[1]
REPO = PIPE.parent
if str(PIPE) not in sys.path:
    sys.path.insert(0, str(PIPE))

REFRACTORY_S = 10.0
TAIL_S = 4.5                       # experiment 5: an event is hit by an alarm in [start, end + 3 s + 1.5 s]
ALIGN_S = 3.0                      # 'both': the motion threat starts within +-3 s of the scream
GAP_S = (60.0, 150.0)              # motion-only / fall events every 60-150 s
CLEAR_S = 10.0                     # ... and at least 10 s away from any Distress event
MOTION_FOLDS = {"val": ("S01", "S02", "S03"), "test": ("S04", "S05", "S06")}
AUDIO_BUDGETS = (0.5, 1.0, 2.0, 5.0, 10.0, 30.0)   # experiment 5's audio operating points
MOTION_THR = (0.6, 0.7, 0.8, 0.9, 0.95)
MOTION_RULES = ((1, 1), (2, 3))
WINDOWS_S = (5.0, 10.0, 20.0)
WEIGHTS = (0.5, 0.7, 0.85)
FUSED_THR = tuple(float(x) for x in np.round(np.linspace(0.30, 0.95, 14), 3))
FUSED_RULES = ((1, 1), (2, 3), (3, 4))
BUDGETS = (1.0, 2.0, 5.0)
TIERED_SOS_BUDGET = 0.5
SELECT_ON = ("both", "audio_only", "motion_only")
DRAWS = {"val": 8, "test": 20}
NORMAL = 2                         # motion classes: Struggle, Forced, Normal, Fall
LABEL = ("SIMULATED pairing of held-out audio streams and held-out motion recordings, assuming audio and motion are "
         "independent in everyday life; not a live-device test")


# ----------------------------------------------------------------------------- pure pieces (unit-tested)
def k_of_n(hit: np.ndarray, k: int, n: int) -> np.ndarray:
    """True where at least k of the last n entries are True."""
    c = np.r_[0, np.cumsum(hit.astype(np.int32))]
    t = np.arange(1, len(hit) + 1)
    return (c[t] - c[np.maximum(0, t - n)]) >= k


def recent(active: np.ndarray, frames: int) -> np.ndarray:
    """True where `active` was True in any of the last `frames` entries (this one included)."""
    return k_of_n(active, 1, max(1, frames))


def both_within(a: np.ndarray, m: np.ndarray, frames: int) -> np.ndarray:
    """AND within a window: true while one channel is active and the other was active in the last `frames` entries.
    (Holding both channels 'recent' instead would stretch one coincidence past the refractory and alarm twice.)"""
    return (a & recent(m, frames)) | (m & recent(a, frames))


def alarm_times(active: np.ndarray, tau: np.ndarray, refractory: float = REFRACTORY_S) -> np.ndarray:
    """Times of the first active entry, then of the next one at least `refractory` seconds later, and so on."""
    ct = tau[np.flatnonzero(active)]
    out, i = [], 0
    while i < len(ct):
        out.append(ct[i])
        i = int(np.searchsorted(ct, ct[i] + refractory, side="left"))
    return np.asarray(out, float)


def inside(a: np.ndarray, spans: np.ndarray) -> np.ndarray:
    """(alarms x spans) membership; spans: (S, 2) [start, end]."""
    if len(a) == 0 or len(spans) == 0:
        return np.zeros((len(a), len(spans)), bool)
    return (a[:, None] >= spans[None, :, 0]) & (a[:, None] <= spans[None, :, 1])


def score(a: np.ndarray, spans: np.ndarray, ignore: np.ndarray) -> Tuple[int, int, int]:
    """(events hit, events, false alarms): an alarm outside every event span and every ignored span is false."""
    m = inside(a, spans)
    hits = int(m.any(0).sum()) if len(spans) else 0
    false = ~m.any(1) if len(spans) else np.ones(len(a), bool)
    if len(ignore):
        false &= ~inside(a, ignore).any(1)
    return hits, len(spans), int(false.sum())


def motion_on_audio_grid(values_1s: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Motion window j covers [j, j + 2] s; at decision time tau the latest finished window is floor(tau) - 2."""
    j = np.floor(tau).astype(int) - 2
    out = np.zeros(len(tau), values_1s.dtype)
    ok = (j >= 0) & (j < len(values_1s))
    out[ok] = values_1s[j[ok]]
    return out


def rolling_max(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x
    pad = np.r_[np.full(n - 1, -np.inf), x]
    return np.lib.stride_tricks.sliding_window_view(pad, n).max(1)


def choose(rows: pd.DataFrame, budget: float, fa_col: str = "fa_per_h", extra: Optional[Tuple[str, float]] = None) -> pd.Series:
    """Best mean recall under the budget(s); ties -> fewer false alarms. Nothing feasible -> fewest false alarms."""
    ok = rows[fa_col] <= budget + 1e-9
    if extra is not None:
        ok &= rows[extra[0]] <= extra[1] + 1e-9
    if ok.any():
        r = rows[ok].sort_values(["select_score", fa_col], ascending=[False, True]).iloc[0].copy()
        r["budget_met"] = True
    else:
        r = rows.sort_values([extra[0] if extra else fa_col, fa_col]).iloc[0].copy()
        r["budget_met"] = False
    return r


# ----------------------------------------------------------------------------- data
def load_audio(split: str, gate_dir: Path, exp5_dir: Path) -> Tuple[List[Dict], Dict[float, Dict]]:
    """Streams (decision times, smoothed p(Distress), events, hours) and the audio operating points per budget."""
    from custom.stream_boost import smooth
    from custom.two_stage import fit_operating_points
    d = np.load(gate_dir / f"stream_probs_{split}.npz", allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    streams, scored = [], []
    for i, m in enumerate(meta):
        t = d[f"s{i}_t"].astype(float)
        fr = smooth(pd.DataFrame({"t_s": t, "end_s": t + 3.0, "p_distress": d[f"s{i}_judge"].astype(float)}), 3)
        dist = np.array([[e["start_s"], e["end_s"] + TAIL_S] for e in m["events"] if e["label"] == 0]).reshape(-1, 2)
        streams.append(dict(tau=fr["end_s"].to_numpy(), p=fr["p_distress"].to_numpy(), hours=m["hours"], kind=m["kind"],
                            distress=dist, distress_raw=[e for e in m["events"] if e["label"] == 0]))
        scored.append((fr, m["events"], m["hours"]))
    if split == "val":
        ops = fit_operating_points(scored, AUDIO_BUDGETS)
    else:   # experiment 5's own operating points (fitted on its validation), as published
        v = json.loads((exp5_dir / "stream_boost_validation.json").read_text())
        ops = {b: v["operating_points"][v["chosen"]["key"]][f"{b:g}"] for b in AUDIO_BUDGETS}
    return streams, ops


def load_motion(split: str, motion_dir: Path, model: str) -> Dict[str, List[np.ndarray]]:
    """p(not Normal) per recording, in time order, grouped by kind, for the split's held-out subjects."""
    table = pd.read_csv(motion_dir / "motion_stream_oof_table.csv.gz")
    # *_aug models: trained on augmented copies (shealert_motion_pipeline/src/motion_aug_experiment.py); same held-out rows
    d = np.load(motion_dir / "motion_aug" / "motion_aug_oof.npz" if "_aug" in model else motion_dir / "motion_stream_oof.npz")
    P = np.mean([d[k] for k in d.files if k.startswith(model + "__s")], axis=0)
    pn = 1.0 - P[:, NORMAL]
    table = table.assign(pn=pn)
    # own Normal recordings are replayed in several folds (each scored by that fold's model): one stream per (fold, rec_id)
    table = table[table.fold.isin(MOTION_FOLDS[split])].sort_values(["fold", "rec_id", "widx"], kind="stable")
    out: Dict[str, List[np.ndarray]] = {"everyday": [], "threat": [], "fall": []}
    for (_, _, kind), g in table.groupby(["fold", "rec_id", "kind"], sort=False):
        out["everyday" if kind in ("adl", "normal_own") else kind].append(g.pn.to_numpy())
    return out


# ----------------------------------------------------------------------------- one simulated pairing
def everyday_track(pool: List[np.ndarray], length: int, rng: np.random.Generator) -> np.ndarray:
    """Whole recordings drawn uniformly (so each one's share of TIME is proportional to its length, as in the pooled
    motion results; drawing them in proportion to length would weight time by length squared)."""
    parts, total = [], 0
    while total < length:
        x = pool[int(rng.integers(len(pool)))]
        parts.append(x); total += len(x)
    return np.concatenate(parts)[:length].copy()


def place_events(track: np.ndarray, pool: List[np.ndarray], distress: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Insert recordings from `pool` every 60-150 s, clear of Distress events; returns their event spans."""
    spans, t = [], rng.uniform(*GAP_S)
    while t + 40 < len(track):
        x = pool[int(rng.integers(len(pool)))]
        s0 = int(t)
        lo, hi = s0 - CLEAR_S, s0 + len(x) + 1 + TAIL_S + CLEAR_S
        if not (len(distress) and ((distress[:, 0] <= hi) & (distress[:, 1] >= lo)).any()) and s0 + len(x) <= len(track):
            track[s0:s0 + len(x)] = x
            spans.append([s0, s0 + len(x) + 1 + TAIL_S])
        t += rng.uniform(*GAP_S)
    return np.array(spans, float).reshape(-1, 2)


def build_passes(s: Dict, motion: Dict, rng: np.random.Generator) -> Dict[str, Dict]:
    """Motion track (1 s grid) + event spans + ignored spans for every scenario of one stream."""
    length = int(np.ceil(s["tau"][-1])) + 4
    base = everyday_track(motion["everyday"], length, rng)
    none = np.zeros((0, 2))
    passes = {"everyday": dict(track=base, spans=s["distress"], ignore=none)}
    both = base.copy()
    spans = []
    for e in s["distress_raw"]:
        x = motion["threat"][int(rng.integers(len(motion["threat"])))]
        s0 = max(0, int(round(e["start_s"] + rng.uniform(-ALIGN_S, ALIGN_S))))
        x = x[: max(0, length - s0)]
        both[s0:s0 + len(x)] = x
        spans.append([min(e["start_s"], s0), max(e["end_s"], s0 + len(x) + 1) + TAIL_S])
    passes["both"] = dict(track=both, spans=np.array(spans, float).reshape(-1, 2), ignore=none)
    for name, kind in (("motion_only", "threat"), ("fall", "fall")):
        tr = base.copy()
        sp = place_events(tr, motion[kind], s["distress"], rng)
        passes[name] = dict(track=tr, spans=sp, ignore=s["distress"])
    return passes


# ----------------------------------------------------------------------------- policies
def policy_grid() -> List[Tuple[str, tuple]]:
    g = [("audio", (b,)) for b in AUDIO_BUDGETS]
    g += [("motion", (t, r)) for t in MOTION_THR for r in MOTION_RULES]
    g += [("or", (b, t, r)) for b in AUDIO_BUDGETS for t in MOTION_THR for r in MOTION_RULES]
    g += [("and", (b, t, r, w)) for b in AUDIO_BUDGETS for t in MOTION_THR for r in MOTION_RULES for w in WINDOWS_S]
    g += [("weighted", (wt, th, r)) for wt in WEIGHTS for th in FUSED_THR for r in FUSED_RULES]
    g += [("tiered", (bs, bm, t, r, w, m1)) for bs in (0.5, 1.0, 2.0) for bm in (2.0, 5.0, 10.0, 30.0) if bm > bs
          for t in MOTION_THR for r in MOTION_RULES for w in (10.0, 20.0) for m1 in (None, 0.9, 0.95)]
    return g


def evaluate_stream(s: Dict, ops: Dict, passes: Dict, grid: List[Tuple[str, tuple]]) -> Dict:
    """Counts per (policy, params, scenario): hits, events, false SOS, false checks (everyday pass only)."""
    tau, p = s["tau"], s["p"]
    hz = 1.0 / np.median(np.diff(tau))
    a_act = {b: k_of_n(np.nan_to_num(p, nan=-1.0) >= ops[b]["threshold"], ops[b]["k"], ops[b]["n"]) for b in AUDIO_BUDGETS}
    a_p = np.nan_to_num(p, nan=0.0)
    out = {}
    for name, ps in passes.items():
        tr = ps["track"]
        m_act = {(t, r): motion_on_audio_grid(k_of_n(tr >= t, *r), tau) for t in MOTION_THR for r in MOTION_RULES}
        m_p = motion_on_audio_grid(rolling_max(tr, 5), tau)
        for fam, prm in grid:
            prompt = None
            if fam == "audio":
                sos = a_act[prm[0]]
            elif fam == "motion":
                sos = m_act[prm]
            elif fam == "or":
                sos = a_act[prm[0]] | m_act[prm[1:]]
            elif fam == "and":
                f = int(round(prm[3] * hz))
                sos = both_within(a_act[prm[0]], m_act[prm[1:3]], f)
            elif fam == "weighted":
                sos = k_of_n(prm[0] * a_p + (1 - prm[0]) * m_p >= prm[1], *prm[2])
            else:   # tiered
                bs, bm, t, r, w, m1 = prm
                f = int(round(w * hz))
                sos = a_act[bs] | both_within(a_act[bm], m_act[(t, r)], f)
                prompt = a_act[bm] | (m_act[(m1, (1, 1))] if m1 is not None else False)
            a_sos = alarm_times(sos, tau)
            h, n, fa = score(a_sos, ps["spans"], ps["ignore"])
            rec = dict(sos_hits=h, events=n, false_sos=fa)
            if prompt is not None:
                a_any = alarm_times(sos | prompt, tau)
                h2, _, fa2 = score(a_any, ps["spans"], ps["ignore"])
                rec.update(any_hits=h2, false_checks=max(0, fa2 - fa))
            else:
                rec.update(any_hits=h, false_checks=0)
            out[(fam, prm, name)] = rec
    return out


def run_split(split: str, streams: List[Dict], ops: Dict, motion: Dict, grid, draws: int, seed: int, log) -> pd.DataFrame:
    rows, t0 = [], time.time()
    for d in range(draws):
        rng = np.random.default_rng(seed + d)
        for i, s in enumerate(streams):
            res = evaluate_stream(s, ops, build_passes(s, motion, rng), grid)
            for (fam, prm, name), r in res.items():
                rows.append(dict(draw=d, stream=i, family=fam, params=repr(prm), scenario=name, hours=s["hours"], **r))
        log(f"  {split}: pairing {d + 1}/{draws} done ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (family, params): recall per scenario (any alarm, and instant SOS), false SOS / checks per hour."""
    g = df.groupby(["family", "params", "scenario"])[["sos_hits", "any_hits", "events", "false_sos", "false_checks"]].sum()
    hours = df[df.scenario == "everyday"].drop_duplicates(["draw", "stream"]).hours.sum()
    draws = df.draw.nunique()
    rows = []
    for (fam, prm), sub in g.groupby(level=[0, 1]):
        sub = sub.droplevel([0, 1])
        r = dict(family=fam, params=prm)
        for sc in ("audio_only", "both", "motion_only", "fall"):
            src = "everyday" if sc == "audio_only" else sc
            ev = sub.loc[src, "events"]
            r[f"recall_{sc}"] = 100 * sub.loc[src, "any_hits"] / ev if ev else np.nan
            r[f"instant_{sc}"] = 100 * sub.loc[src, "sos_hits"] / ev if ev else np.nan
            r[f"events_{sc}_per_pairing"] = ev / draws
        r["fa_per_h"] = sub.loc["everyday", "false_sos"] / hours
        r["checks_per_h"] = sub.loc["everyday", "false_checks"] / hours
        r["hours_per_pairing"] = hours / draws
        r["select_score"] = float(np.mean([r[f"recall_{sc}"] for sc in SELECT_ON]))
        rows.append(r)
    return pd.DataFrame(rows)


def choices(summary: pd.DataFrame) -> pd.DataFrame:
    out = []
    for fam in ("audio", "motion", "or", "and", "weighted", "tiered"):
        rows = summary[summary.family == fam]
        for b in BUDGETS:
            if fam == "tiered":
                c = choose(rows, TIERED_SOS_BUDGET, "fa_per_h", ("checks_per_h", b))
            else:
                c = choose(rows, b)
            out.append(dict(family=fam, budget=b, params=c["params"], budget_met_on_val=bool(c["budget_met"]),
                            val_select_score=round(c["select_score"], 2), val_fa_per_h=round(c["fa_per_h"], 2),
                            val_checks_per_h=round(c["checks_per_h"], 2)))
    return pd.DataFrame(out)


def ci_rows(test_sum: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    from custom.stream_sim import poisson_ci
    from custom.two_stage import clopper_pearson
    rows = []
    for _, c in picks.iterrows():
        r = test_sum[(test_sum.family == c.family) & (test_sum.params == c.params)].iloc[0]
        row = dict(family=c.family, budget=c.budget, params=c.params, budget_met_on_val=c.budget_met_on_val)
        for sc in ("both", "audio_only", "motion_only", "fall"):
            n1 = int(round(r[f"events_{sc}_per_pairing"]))
            row[f"recall_{sc}"] = round(r[f"recall_{sc}"], 1)
            row[f"recall_{sc}_ci95"] = clopper_pearson(int(round(r[f"recall_{sc}"] / 100 * n1)), n1)
            row[f"instant_sos_{sc}"] = round(r[f"instant_{sc}"], 1)
        row["mean_recall_3"] = round(r["select_score"], 1)
        h1 = float(r["hours_per_pairing"])
        row["false_sos_per_h"] = round(r["fa_per_h"], 2)
        lo, hi = poisson_ci(int(round(r["fa_per_h"] * h1)))
        row["false_sos_per_h_ci95"] = [round(float(lo) / h1, 2), round(float(hi) / h1, 2)]
        row["false_checks_per_h"] = round(r["checks_per_h"], 2)
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-dir", type=Path, default=PIPE / "output" / "gated_cascade")
    ap.add_argument("--exp5-dir", type=Path, default=PIPE / "output" / "stream_boost")
    ap.add_argument("--motion-dir", type=Path, default=REPO / "shealert_motion_pipeline" / "outputs")
    ap.add_argument("--motion-model", default="rf", choices=["rf", "cnn", "lstm", "rf_aug", "rf_augstrong", "lstm_aug"],
                    help="mean of its 3 seeds (*_aug: trained with augmented copies, motion_aug_experiment.py)")
    ap.add_argument("--out-dir", type=Path, default=PIPE / "output" / "fusion_study")
    ap.add_argument("--draws-val", type=int, default=DRAWS["val"])
    ap.add_argument("--draws-test", type=int, default=DRAWS["test"])
    a = ap.parse_args()
    out = a.out_dir if a.motion_model == "rf" else a.out_dir.with_name(a.out_dir.name + f"_{a.motion_model}")
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "fusion_log.txt", "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    log(LABEL)
    grid = policy_grid()
    log(f"{len(grid)} policy settings; motion model: {a.motion_model} (mean of 3 seeds)")
    res = {}
    for split, draws, seed in (("val", a.draws_val, 1000), ("test", a.draws_test, 2000)):
        streams, ops = load_audio(split, a.gate_dir, a.exp5_dir)
        motion = load_motion(split, a.motion_dir, a.motion_model)
        log(f"{split}: {len(streams)} audio streams ({sum(s['hours'] for s in streams):.2f} h, "
            f"{sum(len(s['distress']) for s in streams)} Distress events); motion {MOTION_FOLDS[split]}: "
            f"{len(motion['threat'])} threat, {len(motion['fall'])} fall, {len(motion['everyday'])} everyday recordings")
        res[split] = summarise(run_split(split, streams, ops, motion, grid, draws, seed, log))
        res[split + "_ops"] = ops
    picks = choices(res["val"])
    picks.to_csv(out / "fusion_val_choices.csv", index=False)
    test = ci_rows(res["test"], picks)
    test.to_csv(out / "fusion_test_results.csv", index=False)
    res["val"].to_csv(out / "fusion_val_all_settings.csv.gz", index=False)
    (out / "fusion_study.json").write_text(json.dumps(dict(
        label=LABEL, motion_model=f"{a.motion_model} (mean of 3 seeds, leave-one-subject-out predictions)",
        scenarios=dict(everyday="false alarms", audio_only="scream, motion looks everyday", both="scream + struggle within 3 s",
                       motion_only="struggle, no Distress audio", fall="fall, no Distress audio"),
        selection=f"validation only: best mean recall over {SELECT_ON} under the false-alarm budget; tiered: false SOS <= "
                  f"{TIERED_SOS_BUDGET}/h and false checks <= budget",
        audio_operating_points={s: {f"{b:g}": res[s + "_ops"][b] for b in AUDIO_BUDGETS} for s in ("val", "test")},
        draws=dict(val=a.draws_val, test=a.draws_test), test_results=test.to_dict("records")), indent=2, default=str))
    cols = ["family", "budget", "recall_both", "recall_audio_only", "recall_motion_only", "recall_fall", "mean_recall_3",
            "false_sos_per_h", "false_checks_per_h", "budget_met_on_val"]
    log("\nTEST (" + LABEL + ")")
    for b in BUDGETS:
        log(f"\nbudget {b:g} per hour:\n" + test[test.budget == b][cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
