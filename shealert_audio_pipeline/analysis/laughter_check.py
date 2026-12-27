"""Does laughter ring the phone app's sound alarm? (26 Dec 2026)

On the phone a light laugh scored 0.91 and started a strong "Are you safe?" check. This replays laughter clips the
model never saw through the same chain the app uses, offline:
  3 s windows every 0.5 s -> voice check (RMS >= 0.005 and >= 15 % of 30 ms frames voiced, WebRTC VAD mode 2)
  -> the app's judge (shealert_judge_fp16.tflite, p[0] = Distress) -> smoothing m = 3 -> the app's alarm rules
  (replay_score_diary: final 27 Dec settings and the 22 Dec settings).
Each clip gets 3 s of silence before and after, like a laugh inside quiet everyday audio.

Laughter sources:
  * esc50: the 40 ESC-50 "laughing" clips. They were excluded from the training noise pool (custom/noise_pool.py,
    EXCLUDED_ESC), so the judge never heard them.
  * vocalsound: VocalSound laughter clips (Gong et al. 2022, CC BY-SA 4.0), if downloaded; gender from the file name.
    The original Dropbox link is dead (Dec 2026); 200 female + 200 male laughter clips (seed 26) were fetched from the
    Hugging Face copy MahiA/VocalSound (VocalSound.zip, read by HTTP range so only those files are downloaded).
Positive control: clean Distress clips of the own Urdu recordings, dev folds 1-4 only (never fold 0).
Caveat: clean recordings played into the model directly, not through a phone microphone.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PIPE = HERE.parent
REPO = PIPE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PIPE))

import replay_score_diary as R  # noqa: E402

SR, WIN, HOP = 16000, 48000, 8000
MIN_RMS, MIN_SPEECH_RATIO, FRAME = 0.005, 0.15, 480
PAD_S = 3.0
JUDGE = REPO / "shealert_android" / "app" / "src" / "main" / "assets" / "shealert_judge_fp16.tflite"


def load(path: Path) -> np.ndarray:
    import librosa
    x, _ = librosa.load(str(path), sr=SR, mono=True)
    return x.astype(np.float32)


def voice(w: np.ndarray, vad) -> bool:
    if np.sqrt(np.mean(w.astype(np.float64) ** 2)) < MIN_RMS:
        return False
    pcm = (np.clip(w, -1, 1) * 32767).astype(np.int16)
    n = len(pcm) // FRAME
    voiced = sum(vad.is_speech(pcm[i * FRAME:(i + 1) * FRAME].tobytes(), SR) for i in range(n))
    return voiced / n >= MIN_SPEECH_RATIO


def clip_rows(x: np.ndarray, interp, vad, start_ms: float) -> list:
    pad = np.zeros(int(PAD_S * SR), np.float32)
    s = np.concatenate([pad, x, pad])
    inp, out = interp.get_input_details()[0]["index"], interp.get_output_details()[0]["index"]
    rows = []
    for k, end in enumerate(range(WIN, len(s) + 1, HOP)):
        w = s[end - WIN:end]
        v = voice(w, vad)
        p = None
        if v:
            interp.set_tensor(inp, w)
            interp.invoke()
            p = float(interp.get_tensor(out)[0])
        rows.append({"wall_ms": start_ms + 500 * k, "t_s": start_ms / 1000 + 0.5 * k, "kind": "A", "voice": int(v),
                     "p_raw": p, "p_smooth": np.nan, "p_motion": np.nan, "screen_on": 0, "media": 0, "call": 0,
                     "decision": "NONE", "near": np.nan})
    return rows


def run(name: str, clips: pd.DataFrame, interp, vad) -> tuple[pd.DataFrame, dict]:
    per = []
    for i, c in enumerate(clips.itertuples()):
        d = pd.DataFrame(clip_rows(load(Path(c.path)), interp, vad, 1e12 + i * 600_000))
        sm = R.Smoother(3)
        p_s = [sm.push(p if v else None) for p, v in zip(d["p_raw"], d["voice"])]
        rec = {"source": name, "clip": Path(c.path).name, "group": c.group, "voice_windows": int(d["voice"].sum()),
               "max_p_smooth": round(max([p for p in p_s if p is not None], default=0.0), 4)}
        for tag, cand in (("final", R.FINAL_27DEC), ("dec22", R.STANDARD_22DEC)):
            al = R.replay(d, cand, recompute_smoothing=True).alarms
            rec[f"{tag}_alarm"] = bool(al)
            rec[f"{tag}_strong"] = any(a[1] == "SOS" for a in al)
        per.append(rec)
    per = pd.DataFrame(per)
    summ = {}
    for g, t in per.groupby("group"):
        summ[g] = {"clips": len(t), "with_voice_pct": round(100 * float((t["voice_windows"] > 0).mean()), 1),
                   "rings_final_pct": round(100 * float(t["final_alarm"].mean()), 1),
                   "strong_final_pct": round(100 * float(t["final_strong"].mean()), 1),
                   "rings_dec22_pct": round(100 * float(t["dec22_alarm"].mean()), 1),
                   "median_max_p_smooth": round(float(t["max_p_smooth"].median()), 3)}
    return per, summ


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocalsound-dir", type=Path, default=None, help="folder with VocalSound wav files (optional)")
    ap.add_argument("--vocalsound-n", type=int, default=200, help="laughter clips per gender, seed 26")
    ap.add_argument("--control-n", type=int, default=60)
    ap.add_argument("--out-dir", type=Path, default=PIPE / "output" / "laughter_check")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    import tensorflow as tf
    import webrtcvad
    interp = tf.lite.Interpreter(model_path=str(JUDGE))
    interp.allocate_tensors()
    vad = webrtcvad.Vad(2)
    rng = np.random.default_rng(26)

    data = REPO / "audio data set fyp"
    esc = pd.read_csv(data / "ESC-50" / "meta" / "esc50.csv")
    esc = esc[esc["category"] == "laughing"]
    sets = {"esc50_laughing": pd.DataFrame({"path": [str(data / "ESC-50" / "audio" / f) for f in esc["filename"]],
                                            "group": "laughter (ESC-50, gender unknown)"})}

    if args.vocalsound_dir:
        files = sorted(args.vocalsound_dir.rglob("*laughter*.wav"))
        vs = pd.DataFrame({"path": [str(f) for f in files]})
        # file names look like f0004_0_laughter.wav: the first letter is the speaker's gender
        vs["gender"] = vs["path"].map(lambda p: {"f": "female", "m": "male"}.get(Path(p).name[:1].lower(), "unknown"))
        parts = [g.iloc[rng.permutation(len(g))[:args.vocalsound_n]] for _, g in vs[vs["gender"] != "unknown"].groupby("gender")]
        if parts:
            vs = pd.concat(parts)
            sets["vocalsound_laughter"] = vs.assign(group="laughter (VocalSound, " + vs["gender"] + ")")[["path", "group"]]

    from custom.custom_data import load_custom_splits
    from custom.extract import build_items
    items = build_items(load_custom_splits(data / "custom dataset" / "dataset_fyp"), PIPE / "output" / "splits.csv", data)
    ctl = items[(items["kind"] == "clean") & items["fold"].isin([1, 2, 3, 4]) & (items["label"] == 0)]
    ctl = ctl.iloc[rng.permutation(len(ctl))[:args.control_n]]
    sets["control_distress"] = pd.DataFrame({"path": ctl["path"].astype(str).to_numpy(), "group": "own Urdu Distress (control, dev folds)"})

    all_per, report = [], {"label": "laughter never seen in training; control = own Distress clips, dev folds 1-4; offline, no phone microphone",
                           "rules": {"final": "strict 0.88 1/4, medium 0.82 4/4", "dec22": "strict 0.8377 1/4, medium 0.7351 3/4"},
                           "groups": {}}
    for name, clips in sets.items():
        per, summ = run(name, clips, interp, vad)
        all_per.append(per)
        report["groups"].update(summ)
        for g, s in summ.items():
            print(f"{g:45s} {s}", flush=True)
    pd.concat(all_per).to_csv(args.out_dir / "per_clip.csv", index=False)
    (args.out_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
