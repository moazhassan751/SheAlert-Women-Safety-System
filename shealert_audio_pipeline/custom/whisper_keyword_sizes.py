"""Can a bigger Whisper recognise the Urdu alarm words? (26 Dec 2026, laptop only, validation folds only)

Why: on the phone (26 Dec) loud name-calling scored as high as "Bachao!", because the detector hears HOW a voice
sounds, not WHAT is said. Whisper tiny as a keyword check was rejected on 6 Dec: it wrote "bachao" for only 4 % of
Bachao clips. This asks whether Whisper base or small, optionally with a word-list prompt, does much better.
It does not change the app; it measures whether a word check is worth building after the presentation.

Declared before the run:
  * Clips: the clean custom recordings of dev folds 1-4 only (never fold 0). Seed 26. Up to PER_PHRASE Distress clips
    for each alarm phrase (BCH Bachao, MAD Madad karo, CHM Choro mujhe, HLP Help) and NEG_EACH Aggression plus
    NEG_EACH Normal clips (aggression is the closest stand-in for loud non-distress speech; no name-calling
    recordings exist).
  * Same 3 s windows as the earlier check (extract.render, "zero"), greedy decoding, no timestamps, at most 32 tokens,
    language "hi" (the better language for tiny on 6 Dec). Prompt off, or PROMPT on.
  * Keyword rule: whisper_keywords.has_keyword, unchanged.
  * A word check is "worth building" if a setting finds the word in >= 70 % of the three Urdu phrase clips
    (BCH + MAD + CHM pooled) while flagging <= 2 % of the Aggression + Normal clips. Laptop CPU time per window is
    reported; phone time is not measured here.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from custom.custom_data import TEST_FOLD, load_custom_splits  # noqa: E402
from custom.extract import build_items, render  # noqa: E402
from custom.noise_pool import load_pool  # noqa: E402
from custom.whisper_keywords import SAMPLE_LEN, has_keyword  # noqa: E402

REPO = PIPELINE_ROOT.parent
DEV_FOLDS = (1, 2, 3, 4)
SEED = 26
PER_PHRASE = 40
NEG_EACH = 80
URDU_PHRASES = ("BCH", "MAD", "CHM")
ALARM_PHRASES = URDU_PHRASES + ("HLP",)
PROMPT = "bachao, madad karo, choro mujhe, help"
LANGUAGE = "hi"
RULE = {"urdu_word_found_pct_min": 70.0, "non_distress_flagged_pct_max": 2.0}


def sample(items: pd.DataFrame) -> pd.DataFrame:
    c = items[(items["kind"] == "clean") & items["fold"].isin(DEV_FOLDS)].copy()
    if (c["fold"] == TEST_FOLD).any():
        raise RuntimeError("frozen test clips must not be used")
    c["phrase"] = c["filename"].str.split("_").str[3]
    rng = np.random.default_rng(SEED)
    parts = []
    for ph in ALARM_PHRASES:
        g = c[(c["label"] == 0) & (c["phrase"] == ph)]
        parts.append(g.iloc[rng.permutation(len(g))[:PER_PHRASE]])
    for lab in (1, 2):
        g = c[c["label"] == lab]
        parts.append(g.iloc[rng.permutation(len(g))[:NEG_EACH]])
    return pd.concat(parts).reset_index(drop=True)


def decode(model, windows, prompt: str | None, batch: int = 8):
    import torch
    import whisper

    opts = whisper.DecodingOptions(language=LANGUAGE, task="transcribe", without_timestamps=True, fp16=False,
                                   temperature=0.0, sample_len=SAMPLE_LEN, prompt=prompt)
    texts, t0 = [], time.perf_counter()
    for b in range(0, len(windows), batch):
        mels = torch.stack([whisper.log_mel_spectrogram(whisper.pad_or_trim(torch.from_numpy(np.ascontiguousarray(w, np.float32))),
                                                        n_mels=model.dims.n_mels) for w in windows[b:b + batch]])
        texts += [r.text.strip() for r in whisper.decode(model, mels, opts)]
    return texts, (time.perf_counter() - t0) / max(len(windows), 1)


def score(s: pd.DataFrame, hits: np.ndarray) -> dict:
    s = s.assign(hit=hits)
    urdu = s[(s["label"] == 0) & s["phrase"].isin(URDU_PHRASES)]
    neg = s[s["label"] != 0]
    out = {
        "urdu_word_found_pct": round(100 * float(urdu["hit"].mean()), 1),
        "non_distress_flagged_pct": round(100 * float(neg["hit"].mean()), 1),
        "by_phrase_pct": {ph: round(100 * float(g["hit"].mean()), 1) for ph, g in s[s["label"] == 0].groupby("phrase")},
        "aggression_flagged_pct": round(100 * float(s.loc[s["label"] == 1, "hit"].mean()), 1),
        "normal_flagged_pct": round(100 * float(s.loc[s["label"] == 2, "hit"].mean()), 1),
    }
    out["worth_building"] = bool(out["urdu_word_found_pct"] >= RULE["urdu_word_found_pct_min"]
                                 and out["non_distress_flagged_pct"] <= RULE["non_distress_flagged_pct_max"])
    return out


def main() -> int:
    pipe = PIPELINE_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, default=REPO / "audio data set fyp" / "custom dataset" / "dataset_fyp")
    ap.add_argument("--data-root", type=Path, default=REPO / "audio data set fyp")
    ap.add_argument("--public-splits", type=Path, default=pipe / "output" / "splits.csv")
    ap.add_argument("--noise-dir", type=Path, default=REPO / "kaggle_custom" / "package" / "noise_pool")
    ap.add_argument("--out-dir", type=Path, default=pipe / "output" / "whisper_keyword_sizes")
    ap.add_argument("--models", default="tiny,base,small")
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    import whisper

    items = build_items(load_custom_splits(args.custom_root), args.public_splits, args.data_root)
    s = sample(items)
    print(f"{len(s)} clips: {s.groupby(['label', 'phrase']).size().to_dict()}  speakers {s['speaker_id'].nunique()}", flush=True)
    pools = {p: load_pool(args.noise_dir, p) for p in ("train", "val", "test")}
    windows = [render(r, "zero", pools, False)[0] for _, r in s.iterrows()]

    tpath, rpath = out / "transcripts.csv", out / "results.json"
    trans = pd.read_csv(tpath, encoding="utf-8", keep_default_na=False) if tpath.exists() else pd.DataFrame(columns=["setting", "item_id", "text"])
    results = json.loads(rpath.read_text(encoding="utf-8"))["settings"] if rpath.exists() else {}
    for name in args.models.split(","):
        model = None
        for prompt in (None, PROMPT):
            setting = f"{name}|{'prompt' if prompt else 'no-prompt'}"
            if setting in results:
                print(f"{setting}: cached {results[setting]}", flush=True)
                continue
            if model is None:
                t0 = time.time()
                model = whisper.load_model(name, device="cpu")
                print(f"loaded {name} in {time.time() - t0:.0f}s", flush=True)
            texts, spw = decode(model, windows, prompt)
            hits = np.array([has_keyword(t) for t in texts])
            results[setting] = {**score(s, hits), "ms_per_window_laptop_cpu": round(1000 * spw)}
            trans = pd.concat([trans, pd.DataFrame({"setting": setting, "item_id": s["item_id"], "text": texts})], ignore_index=True)
            trans.to_csv(tpath, index=False, encoding="utf-8")
            report = {"label": "VALIDATION ONLY: clean custom clips, dev folds 1-4; frozen fold 0 not used; laptop CPU",
                      "seed": SEED, "language": LANGUAGE, "prompt": PROMPT, "rule": RULE,
                      "clips": {"per_alarm_phrase": PER_PHRASE, "aggression": NEG_EACH, "normal": NEG_EACH,
                                "speakers": int(s["speaker_id"].nunique())},
                      "settings": results}
            rpath.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"{setting}: {results[setting]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
