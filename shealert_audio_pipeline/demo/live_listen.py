"""Laptop live test of the SheAlert audio module: the laptop microphone listens while a phone plays audio.

This is NOT the Android app and NOT a validated live-device result. It runs, window by window, a detector chosen
on VALIDATION streams, with the same saved models and thresholds (temperature 1.0). Every 0.5 s, the last 3 s of
audio -> Tier 1 (WebRTC VAD + RMS floor) -> per-window peak normalisation -> YAMNet, then:
  --detector stream (default; experiment 4, custom/stream_whisper.py): the stream-trained YAMNet + short-window
    Whisper Ridge on EVERY voice window;
  --detector two_stage (experiment 3, custom/two_stage.py): stage 1 (stream-trained YAMNet Ridge) p1 -> only if
    p1 >= gate: stage 2 (YAMNet + Whisper clip Ridge, or the YAMNet clip Ridge);
-> the window passes if p(Distress) >= t -> ALARM when k of the last n windows pass, then 10 s of quiet.
The operating point is the validation choice for one false-alarm budget (default 10 per hour of SIMULATED audio).

Usage, from the repo root (run custom/stream_whisper.py --score-test first: it writes the settings and the head
this script reads; the head .npz is not in git):
  .venv/Scripts/python shealert_audio_pipeline/demo/live_listen.py --mic             # listen to the laptop microphone
  .venv/Scripts/python shealert_audio_pipeline/demo/live_listen.py --wav my_clip.m4a # run a recording through it
For an honest test, play audio the models were NOT trained on: new voices, or the frozen test speakers (fold 0).
Microphone audio is read through ffmpeg (DirectShow) and never written to disk.
"""

from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Dict, Iterator, Optional

import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPO = PIPELINE_ROOT.parent
sys.path.insert(0, str(PIPELINE_ROOT))

from custom.preprocessing import TARGET_SR, load_audio, make_window  # noqa: E402
from experiment_protocol import softmax  # noqa: E402

SR, WIN, HOP = TARGET_SR, 3 * TARGET_SR, TARGET_SR // 2
REFRACTORY_S = 10.0
OUT = PIPELINE_ROOT / "output"
SETTINGS = OUT / "two_stage" / "two_stage_validation.json"
STAGE1_NPZ = REPO / "kaggle_custom" / "results_stream_training" / "stream_trained_ridge_dense.npz"
STAGE2_NPZ = {"clip_concat": OUT / "whisper_compare_tiny" / "models" / "concat_ridge_dense.npz",
              "clip_yamnet": OUT / "whisper_compare_tiny" / "models" / "yamnet_ridge_dense.npz"}
STREAM_SETTINGS = OUT / "stream_whisper" / "stream_whisper_validation.json"
STREAM_NPZ = OUT / "stream_whisper" / "models" / "stream_concat_ridge_dense.npz"
BOOST_SETTINGS = OUT / "stream_boost" / "stream_boost_validation.json"
BOOST_DIR = OUT / "stream_boost" / "models"
LOCAL_YAMNET = REPO / "kaggle_custom" / "package" / "yamnet_savedmodel"  # from the handoff zip; else YAMNet is downloaded
MIX_SETTINGS = OUT / "stream_mix" / "stream_mix_validation.json"
MIX_DIR = OUT / "stream_mix" / "models"


class Dense:
    """A Ridge head folded into one dense layer (heads.ScaledLinear.folded_dense): probs = softmax(x @ kernel + bias)."""

    def __init__(self, path: Path):
        d = np.load(path, allow_pickle=True)
        self.kernel, self.bias = d["kernel"].astype(np.float64), d["bias"].astype(np.float64)

    def proba(self, x: np.ndarray) -> np.ndarray:
        return softmax(np.asarray(x, np.float64) @ self.kernel + self.bias)


class AlarmRule:
    """k of the last n windows passed -> alarm, then `refractory_s` of quiet: stream_sim.alerts_from, one window at a time."""

    def __init__(self, k: int, n: int, refractory_s: float = REFRACTORY_S):
        self.k, self.recent, self.refractory_s, self.last = k, deque(maxlen=n), refractory_s, -1e9

    def update(self, passed: bool, t_end: float) -> bool:
        self.recent.append(bool(passed))
        if sum(self.recent) >= self.k and t_end - self.last >= self.refractory_s:
            self.last = t_end
            return True
        return False


def load_settings(path: Path, candidate: Optional[str], budget: float) -> Dict:
    """The validation-chosen candidate (or `candidate`) and its operating point for `budget` false alarms per hour."""
    if not path.exists():
        raise SystemExit(f"{path} not found: run shealert_audio_pipeline/custom/two_stage.py first")
    v = json.loads(path.read_text())
    if "operating_points" not in v:
        raise SystemExit(f"{path} has no operating points: re-run shealert_audio_pipeline/custom/two_stage.py")
    key = candidate or v["chosen_on_validation"]
    if key not in v["candidates"]:
        raise SystemExit(f"unknown candidate {key!r}; choose from {sorted(v['candidates'])}")
    c, op = v["candidates"][key], v["operating_points"][key][f"{budget:g}"]
    gate = None if c["confirmer"] == "stage1_only" or c["share"] is None else float(v["gates"][f"{c['share']:g}"])
    return {"key": key, "confirmer": c["confirmer"], "gate": gate, "threshold": float(op["threshold"]), "k": int(op["k"]),
            "n": int(op["n"]), "budget": budget, "val_recall_pct": round(100 * op["val_recall"], 1),
            "val_fa_per_hour": round(op["val_fa_per_hour"], 2), "unreachable": "note" in op}


def load_stream_settings(path: Path, budget: float) -> Dict:
    """Experiment 4's validation choice (one YAMNet + short-window Whisper model on every voice window) for `budget`."""
    if not path.exists():
        raise SystemExit(f"{path} not found: run shealert_audio_pipeline/custom/stream_whisper.py first")
    v = json.loads(path.read_text())
    key = v["chosen_on_validation"]
    op = v["operating_points"][key][f"{budget:g}"]
    return {"key": f"stream_whisper|{key}", "confirmer": "stream_concat", "gate": None, "threshold": float(op["threshold"]),
            "k": int(op["k"]), "n": int(op["n"]), "budget": budget, "val_recall_pct": round(100 * op["val_recall"], 1),
            "val_fa_per_hour": round(op["val_fa_per_hour"], 2), "unreachable": "note" in op}


def load_boost_settings(path: Path, budget: float, name: str = "stream_boost", folder: Path = BOOST_DIR) -> Dict:
    """Experiment 5's (or 6's) validation choice (judge, smoothing) and its operating point for `budget`."""
    if not path.exists():
        raise SystemExit(f"{path} not found: run shealert_audio_pipeline/custom/{name}.py first")
    v = json.loads(path.read_text())
    c, op = v["chosen"], v["operating_points"][v["chosen_on_validation"]][f"{budget:g}"]
    return {"key": f"{name}|{v['chosen_on_validation']}", "confirmer": "boost", "head": c["head"], "smooth": int(c["smooth"]),
            "folder": folder,
            "gate": None, "threshold": float(op["threshold"]), "k": int(op["k"]), "n": int(op["n"]), "budget": budget,
            "val_recall_pct": round(100 * op["val_recall"], 1), "val_fa_per_hour": round(op["val_fa_per_hour"], 2),
            "unreachable": "note" in op}


class BoostJudge:
    """Experiments 5/6 judge: Ridge, MLP(s), or their mean ('ens'), on YAMNet + short-window Whisper features.
    Several MLP files (experiment 6's 'bag', boost_mlp_seed*.keras) are averaged first."""

    def __init__(self, head: str, folder: Path = BOOST_DIR):
        self.ridge, self.mlps = None, []
        if head in ("ridge", "ens"):
            self.ridge = Dense(folder / "boost_ridge_dense.npz")
        if head in ("mlp", "bag", "ens"):
            import tensorflow as tf
            files = sorted(folder.glob("boost_mlp*.keras"))
            if not files:
                raise SystemExit(f"no boost_mlp*.keras in {folder}: run the training script with --score-test first")
            self.mlps = [tf.keras.models.load_model(f) for f in files]
            sc = np.load(folder / "boost_mlp_scaler.npz")
            self.mean, self.scale = sc["mean"], sc["scale"]

    def proba(self, x: np.ndarray) -> np.ndarray:
        ps = []
        if self.ridge is not None:
            ps.append(self.ridge.proba(x))
        if self.mlps:
            xs = (np.asarray(x) - self.mean) / self.scale
            ps.append(np.mean([np.asarray(m(xs, training=False), np.float64) for m in self.mlps], axis=0))
        return np.mean(ps, axis=0)


class Smoother:
    """custom.stream_boost.smooth, one window at a time: mean p of the last m windows (non-voice windows count 0)."""

    def __init__(self, m: int):
        self.recent = deque(maxlen=m)

    def update(self, p: Optional[float]) -> Optional[float]:
        self.recent.append(0.0 if p is None else p)
        return None if p is None else float(sum(self.recent) / self.recent.maxlen)


class Detector:
    """Tier 1 -> YAMNet -> stage 1 -> (gate) -> stage 2 -> k-of-n alarm, for one 3 s window at a time."""

    def __init__(self, s: Dict, yamnet_path: Optional[str] = None):
        import tensorflow as tf
        from cascade.tier1_vad import Tier1VAD
        from models.yamnet_classifier import load_yamnet_backbone

        self.tf, self.s = tf, s
        self.tier1 = Tier1VAD()
        self.yamnet = load_yamnet_backbone(yamnet_path)
        self.smoother = Smoother(s.get("smooth", 1))
        if s["confirmer"] == "boost":
            self.stage1, self.stage2 = None, BoostJudge(s["head"], s.get("folder", BOOST_DIR))
        elif s["confirmer"] == "stream_concat":
            if not STREAM_NPZ.exists():
                raise SystemExit(f"{STREAM_NPZ} not found: run shealert_audio_pipeline/custom/stream_whisper.py --score-test first")
            self.stage1, self.stage2 = None, Dense(STREAM_NPZ)
        else:
            self.stage1 = Dense(STAGE1_NPZ)
            self.stage2 = None if s["confirmer"] == "stage1_only" else Dense(STAGE2_NPZ[s["confirmer"]])
        self.whisper = None
        if s["confirmer"] in ("clip_concat", "stream_concat", "boost"):
            import whisper
            self.whisper = whisper.load_model("tiny", device="cpu")
        self.rule = AlarmRule(s["k"], s["n"])

    def window(self, raw: np.ndarray, t_end: float) -> Dict:
        rms = float(np.sqrt(np.mean(raw.astype(np.float64) ** 2)))
        r = {"t": t_end, "dbfs": 20 * np.log10(rms + 1e-12), "voice": bool(self.tier1(raw)), "pass": False}
        if r["voice"]:
            w = make_window(raw, pad="zero")
            _, e, _ = self.yamnet(self.tf.constant(w, self.tf.float32))
            e = e.numpy()
            yf = np.concatenate([e.mean(0), e.max(0)])[None, :]
            if self.stage1 is None:  # experiments 4/5: one model on every voice window (+ smoothing in 5)
                from custom.stream_whisper import encode_short
                r["probs"] = self.stage2.proba(np.hstack([yf, encode_short(self.whisper, [w])]))[0]
                r["p_smoothed"] = self.smoother.update(float(r["probs"][0]))
                r["pass"] = bool(r["p_smoothed"] >= self.s["threshold"])
                r["alarm"] = self.rule.update(r["pass"], t_end)
                return r
            r["p1"] = float(self.stage1.proba(yf)[0, 0])
            if self.stage2 is None:
                r["pass"] = r["p1"] >= self.s["threshold"]
            elif self.s["gate"] is None or r["p1"] >= self.s["gate"]:
                x = yf
                if self.whisper is not None:
                    from custom.whisper_extract import encode
                    x = np.hstack([yf, encode(self.whisper, [w])])
                r["probs"] = self.stage2.proba(x)[0]
                r["pass"] = bool(r["probs"][0] >= self.s["threshold"])
        else:
            self.smoother.update(None)  # a non-voice window counts 0 in the smoothing (as in stream_boost.smooth)
        r["alarm"] = self.rule.update(r["pass"], t_end)
        return r


# ----------------------------------------------------------------------------- audio sources
def dshow_microphone() -> str:
    """The first DirectShow microphone ffmpeg lists (its ASCII 'Alternative name' when there is one)."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = r.stderr.splitlines()
    for i, line in enumerate(lines):
        if line.rstrip().endswith("(audio)") and '"' in line:
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            return nxt.split('"')[1] if "Alternative name" in nxt and '"' in nxt else line.split('"')[1]
    raise SystemExit("ffmpeg found no microphone (DirectShow). Check the Windows sound settings.")


def mic_blocks(device: str) -> Iterator[np.ndarray]:
    """0.5 s float32 blocks at 16 kHz from the microphone; a reader thread keeps capture in real time."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "dshow", "-audio_buffer_size", "50", "-i", f"audio={device}",
           "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue()

    def reader():
        while True:
            buf = proc.stdout.read(HOP * 4)
            if len(buf) < HOP * 4:
                q.put(None)
                return
            q.put(np.frombuffer(buf, np.float32).copy())

    threading.Thread(target=reader, daemon=True).start()
    try:
        while True:
            block = q.get()
            if block is None:
                raise SystemExit("the microphone stream stopped (is another program using the microphone?)")
            if q.qsize() > 4:
                print(f"  (running {q.qsize() * HOP / SR:.1f} s behind real time)", flush=True)
            yield block
    finally:
        proc.terminate()


def file_audio(path: Path) -> np.ndarray:
    """Any recording as mono 16 kHz float32: soundfile first, ffmpeg for formats it cannot read (m4a, ...)."""
    try:
        return load_audio(path)
    except Exception:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
                            "-f", "f32le", "pipe:1"], capture_output=True, check=True)
        return np.frombuffer(r.stdout, np.float32).copy()


def file_blocks(path: Path) -> Iterator[np.ndarray]:
    y = file_audio(path)
    for s in range(0, len(y) - HOP + 1, HOP):
        yield y[s:s + HOP]


# ----------------------------------------------------------------------------- output
def beep() -> None:
    try:
        import winsound
        for _ in range(3):
            winsound.Beep(1800, 250)
            time.sleep(0.08)
    except Exception:
        print("\a", end="", flush=True)


def describe(r: Dict) -> str:
    line = f"{r['t']:8.1f} s  {r['dbfs']:6.1f} dBFS  voice"
    if "p1" in r:
        line += f"  stage1 p={r['p1']:.2f}"
    if "probs" in r:
        p = r["probs"]
        line += (f"  {'stage2: ' if 'p1' in r else ''}Distress {p[0]:.2f}  Aggression {p[1]:.2f}  Normal {p[2]:.2f}"
                 + ("  <- distress window" if r["pass"] else ""))
    else:
        line += "  (below the stage-1 gate: stage 2 not run)"
    return line


def main() -> int:
    ap = argparse.ArgumentParser(description="Laptop live test of the SheAlert audio detector.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--mic", action="store_true", help="listen to the laptop microphone (Ctrl+C to stop)")
    src.add_argument("--wav", type=Path, help="run a recording (wav, mp3, m4a, ...) through the detector")
    ap.add_argument("--detector", choices=["mix", "boost", "stream", "two_stage"], default="boost",
                    help="mix = experiment 6; boost = experiment 5 (default); stream = experiment 4 (YAMNet + Whisper on "
                         "every voice window); two_stage = experiment 3")
    ap.add_argument("--budget", type=float, default=10.0, choices=[0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
                    help="false alarms per hour the operating point was fitted for on validation streams")
    ap.add_argument("--candidate", default=None, help="two_stage only: a candidate key from two_stage_validation.json")
    ap.add_argument("--settings", type=Path, default=SETTINGS, help="two_stage only")
    ap.add_argument("--stream-settings", type=Path, default=STREAM_SETTINGS, help="stream only")
    ap.add_argument("--device", default=None, help="DirectShow microphone name (default: the first one ffmpeg lists)")
    ap.add_argument("--no-sound", action="store_true", help="no beep on an alarm")
    ap.add_argument("--yamnet-path", default=None, help="YAMNet SavedModel folder (default: the local copy from the "
                    "handoff zip if present, else downloaded with kagglehub)")
    args = ap.parse_args()
    if args.yamnet_path is None and LOCAL_YAMNET.exists():
        args.yamnet_path = str(LOCAL_YAMNET)

    if args.detector in ("boost", "mix"):
        s = (load_boost_settings(BOOST_SETTINGS, args.budget) if args.detector == "boost"
             else load_boost_settings(MIX_SETTINGS, args.budget, name="stream_mix", folder=MIX_DIR))
        print(f"Detector: {s['key']} (YAMNet + Whisper on every voice window, judge '{s['head']}', smoothing over "
              f"{s['smooth']} windows) | budget {s['budget']:g} false alarms/h | threshold {s['threshold']:.4f} | "
              f"alarm when {s['k']} of the last {s['n']} windows pass")
    elif args.detector == "stream":
        s = load_stream_settings(args.stream_settings, args.budget)
        print(f"Detector: {s['key']} (YAMNet + Whisper on every voice window) | budget {s['budget']:g} false alarms/h | "
              f"threshold {s['threshold']:.4f} | alarm when {s['k']} of the last {s['n']} windows pass")
    else:
        s = load_settings(args.settings, args.candidate, args.budget)
        print(f"Detector: {s['key']} | budget {s['budget']:g} false alarms/h | gate p1 >= {s['gate']} | "
              f"stage-2 threshold {s['threshold']:.4f} | alarm when {s['k']} of the last {s['n']} windows pass")
    print(f"On validation (simulated streams) this setting caught {s['val_recall_pct']} % of Distress events "
          f"at {s['val_fa_per_hour']} false alarms/h. This laptop run is a demo, not a measurement.")
    if s["unreachable"]:
        print("WARNING: no setting met this budget on validation, so this detector never fires. Pick a larger --budget.")
    print("Loading models ...", flush=True)
    det = Detector(s, args.yamnet_path)

    if args.mic:
        device = args.device or dshow_microphone()
        print(f"Listening on: {device}\nPlay audio on the phone near the laptop. Press Ctrl+C to stop.\n", flush=True)
        blocks = mic_blocks(device)
    else:
        print(f"Reading {args.wav}\n", flush=True)
        blocks = file_blocks(args.wav)

    buf, t, alarms, last_quiet = np.zeros(0, np.float32), 0.0, [], -1e9
    try:
        for block in blocks:
            buf = np.concatenate([buf, block])[-WIN:]
            t += len(block) / SR
            if len(buf) < WIN:
                continue
            r = det.window(buf, t)
            if r["alarm"]:
                alarms.append(round(t, 1))
                p = r["probs"][0] if "probs" in r else r["p1"]
                print(f"\n{'=' * 22} ALARM: DISTRESS DETECTED at {t:.1f} s (p(Distress) {p:.2f}) {'=' * 22}\n", flush=True)
                if not args.no_sound:
                    threading.Thread(target=beep, daemon=True).start()
            elif r["voice"]:
                print(describe(r), flush=True)
            elif t - last_quiet >= 5.0:
                print(f"{t:8.1f} s  {r['dbfs']:6.1f} dBFS  (no voice)", flush=True)
                last_quiet = t
    except KeyboardInterrupt:
        pass
    print(f"\nStopped after {t:.1f} s: {len(alarms)} alarm(s) at {alarms} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
