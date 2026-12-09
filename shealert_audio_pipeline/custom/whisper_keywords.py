"""Task 2b: Whisper as a keyword check. Does Whisper's transcript contain one of the four alarm phrases?

Why: task 2a showed that Whisper encoder features help. 2b asks whether Whisper's own transcript, checked for the
scripted alarm phrases ("Bachao", "Choro mujhe", "Help", "Madad karo"), is a better or an extra Distress check.
On a phone it would only run on audio the detector already flagged (cost paid on triggers only).

Declared before the full run (after looking at 18 dev-fold transcripts, see CHANGELOG):
  * Windows: the same rendered 3 s windows as the feature caches (extract.render), dev folds 1-4 only, clean and
    hard noise. The frozen test fold is never transcribed unless the keyword check is adopted.
  * Whisper tiny, greedy decoding (temperature 0), no timestamps, at most 32 tokens; language 'ur' and 'hi' (the
    'hi' setting often writes the words in Latin letters). The language with the larger (Distress recall - false
    positive rate) on CLEAN validation clips is used for the hard-noise clips.
  * Keyword rule (has_keyword): the alarm words in Latin letters, Urdu or Devanagari script, from the phrase list,
    not from Whisper's misspellings.
  * Comparisons, both at a matched false-positive rate (share of Aggression + Normal clips flagged) against the
    YAMNet + Whisper Ridge of task 2a (out-of-fold over the 4 dev rotations), paired speaker-bootstrap 95 % CIs:
      (A) keyword alone vs joined-feature model alone, at the keyword's own false-positive rate;
      (B) keyword OR joined-feature model vs joined-feature model alone, both at 5 % false positives.
  * Decision: adopt the keyword check (and only then test it on streams and the frozen test) if (A) is not clearly
    worse (CI upper bound >= 0) on clean AND hard, or (B) is clearly better (CI lower bound > 0) on clean OR hard.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from custom.custom_data import TEST_FOLD, load_custom_splits  # noqa: E402
from custom.extract import build_items, render  # noqa: E402
from custom.noise_pool import load_pool  # noqa: E402

REPO = PIPELINE_ROOT.parent
DEV_FOLDS = (1, 2, 3, 4)
KINDS = {"clean": "clean", "noisyval_hard": "hard"}  # cache kind -> experiments.EVAL_SETS name
LANGUAGES = ("ur", "hi")
SAMPLE_LEN = 32
CONCAT = {"level": 1.0, "cw": "none", "hp": 1000.0}  # task 2a's chosen head
OR_FP_RATE = 0.05


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


# bachao / bachaao / bachaw ; choro / chhoro / chodo / chhodo / chor ; help ; madad / madat
LATIN = re.compile(r"\bbach+a+[owu]|\bch+o+[rd]|\bhelp|\bmada[dt]")
# Urdu: bacha(o) stem, chhor(o), madad, help ; Devanagari: bacha(o), chhod (with or without nukta), madad, help
SCRIPT_WORDS = tuple(normalize(w) for w in ("بچا", "چھوڑ", "مدد", "ہیلپ", "बचा", "छोड", "मदद", "हेल्प"))


def has_keyword(text: str) -> bool:
    t = normalize(text)
    return bool(LATIN.search(t)) or any(w in t for w in SCRIPT_WORDS)


def transcribe(model, windows: List[np.ndarray], language: str, batch: int = 16) -> Tuple[List[str], float]:
    """Greedy Whisper transcripts of 3 s windows (zero-padded to 30 s); returns texts and seconds per window."""
    import torch
    import whisper

    opts = whisper.DecodingOptions(language=language, task="transcribe", without_timestamps=True, fp16=False,
                                   temperature=0.0, sample_len=SAMPLE_LEN)
    texts, t0 = [], time.perf_counter()
    for b in range(0, len(windows), batch):
        mels = torch.stack([whisper.log_mel_spectrogram(whisper.pad_or_trim(torch.from_numpy(np.ascontiguousarray(w, np.float32))),
                                                        n_mels=model.dims.n_mels) for w in windows[b:b + batch]])
        texts += [r.text.strip() for r in whisper.decode(model, mels, opts)]
    return texts, (time.perf_counter() - t0) / max(len(windows), 1)


def threshold_for_count(p: np.ndarray, negative: np.ndarray, allowed: int) -> float:
    """Threshold t such that (p > t) flags at most `allowed` of the negative clips (inf when allowed < 0)."""
    if allowed < 0:
        return np.inf
    neg = np.sort(p[negative])[::-1]
    return float(neg[allowed]) if allowed < len(neg) else -np.inf


def threshold_for_fp(p: np.ndarray, negative: np.ndarray, fp_rate: float) -> float:
    """Threshold t such that (p > t) flags at most floor(fp_rate * n_negative) negative clips."""
    return threshold_for_count(p, negative, int(np.floor(fp_rate * negative.sum())))


def rates(y: np.ndarray, flags: np.ndarray) -> Dict[str, float]:
    return {"distress_recall_pct": round(100 * float(flags[y == 0].mean()), 2),
            "false_positive_pct": round(100 * float(flags[y != 0].mean()), 2),
            "aggression_flagged_pct": round(100 * float(flags[y == 1].mean()), 2),
            "normal_flagged_pct": round(100 * float(flags[y == 2].mean()), 2)}


def paired_recall_diff(a: np.ndarray, b: np.ndarray, y: np.ndarray, speakers: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Dict:
    """Distress recall of flags a minus flags b (percentage points), 95 % CI resampling speakers (thresholds fixed)."""
    d = y == 0
    fa, fb, spk = a[d].astype(float), b[d].astype(float), speakers[d]
    groups = [np.flatnonzero(spk == s) for s in np.unique(spk)]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        pick = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        diffs[i] = 100 * (fa[pick].mean() - fb[pick].mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff_pct_points": round(100 * float(fa.mean() - fb.mean()), 2), "ci95": [round(float(lo), 2), round(float(hi), 2)]}


def compare(y: np.ndarray, kw: np.ndarray, p: np.ndarray, speakers: np.ndarray) -> Dict:
    """(A) keyword vs joined-feature model at the keyword's false-positive rate; (B) keyword OR model vs model at 5 %."""
    neg = y != 0
    fp_kw = float(kw[neg].mean())
    model_a = p > threshold_for_fp(p, neg, fp_kw)
    out = {"keyword": rates(y, kw), "A_model_at_keyword_fp": rates(y, model_a),
           "A_keyword_minus_model": paired_recall_diff(kw, model_a, y, speakers)}
    budget = int(np.floor(OR_FP_RATE * neg.sum()))
    model_5 = p > threshold_for_count(p, neg, budget)
    spare = budget - int((kw & neg).sum())  # false positives left for the model once the keyword's are counted
    either = kw | (p > threshold_for_count(p, neg & ~kw, spare))
    out.update({"B_model_at_5pct": rates(y, model_5), "B_keyword_or_model": rates(y, either), "B_feasible": spare >= 0,
                "B_or_minus_model": paired_recall_diff(either, model_5, y, speakers)})
    return out


def main() -> int:
    pipe = PIPELINE_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, default=REPO / "audio data set fyp" / "custom dataset" / "dataset_fyp")
    ap.add_argument("--data-root", type=Path, default=REPO / "audio data set fyp")
    ap.add_argument("--public-splits", type=Path, default=pipe / "output" / "splits.csv")
    ap.add_argument("--noise-dir", type=Path, default=REPO / "kaggle_custom" / "package" / "noise_pool")
    ap.add_argument("--concat-cache", type=Path, default=pipe / "output" / "cached_embeddings" / "custom_local_v1_concat_tiny")
    ap.add_argument("--out-dir", type=Path, default=pipe / "output" / "whisper_keywords_tiny")
    ap.add_argument("--model", default="tiny")
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    import whisper
    from custom.experiments import Data
    from custom.heads import FastRidgePath
    from custom.whisper_compare import train_rows

    df = load_custom_splits(args.custom_root)
    items = build_items(df, args.public_splits, args.data_root)
    items = items[items["kind"].isin(list(KINDS)) & items["fold"].isin(DEV_FOLDS)].reset_index(drop=True)
    if (items["fold"] == TEST_FOLD).any():
        raise RuntimeError("frozen test clips must not be transcribed here")
    pools = {p: load_pool(args.noise_dir, p) for p in ("train", "val", "test")}
    model = whisper.load_model(args.model, device="cpu")

    cache = out / "transcripts.csv"
    done = pd.read_csv(cache, encoding="utf-8", keep_default_na=False) if cache.exists() else pd.DataFrame(columns=["item_id", "language", "text"])
    timing = {}

    def run(kind: str, language: str) -> pd.DataFrame:
        nonlocal done
        sel = items[items["kind"] == kind]
        have = set(done.loc[done["language"] == language, "item_id"])
        todo = sel[~sel["item_id"].isin(have)]
        if len(todo):
            windows = [render(r, "zero", pools, False)[0] for _, r in todo.iterrows()]
            texts, spw = transcribe(model, windows, language)
            timing[f"{kind}|{language}"] = round(1000 * spw, 1)
            done = pd.concat([done, pd.DataFrame({"item_id": todo["item_id"], "language": language, "text": texts})], ignore_index=True)
            done.to_csv(cache, index=False, encoding="utf-8")
            print(f"transcribed {len(todo)} {kind} windows, language {language}: {1000 * spw:.0f} ms/window ({time.time() - t0:.0f}s)", flush=True)
        t = done[done["language"] == language].set_index("item_id")["text"]
        return sel.assign(text=sel["item_id"].map(t).fillna(""), keyword=lambda d: d["text"].map(has_keyword))

    # out-of-fold p(Distress) of the task 2a joined-feature head, same rotations as whisper_compare
    data_c = Data(args.concat_cache, "zero")
    oof = {name: [] for name in KINDS.values()}
    for vf in DEV_FOLDS:
        head = FastRidgePath(*train_rows(data_c, [f for f in DEV_FOLDS if f != vf], CONCAT["level"], CONCAT["cw"])).model(CONCAT["hp"])
        ev = data_c.eval_sets([vf])
        for name in oof:
            x, meta = ev[name]
            oof[name].append(meta.assign(p_distress=head.predict_proba(x)[:, 0]))
    oof = {k: pd.concat(v).set_index("filename")["p_distress"] for k, v in oof.items()}

    def evaluate(t: pd.DataFrame, kind: str) -> Dict:
        p = t["filename"].map(oof[KINDS[kind]]).to_numpy()
        if np.isnan(p).any():
            raise RuntimeError(f"{kind}: a clip has no out-of-fold joined-feature score")
        return compare(t["label"].to_numpy(), t["keyword"].to_numpy(bool), p, t["speaker_id"].to_numpy())

    clean = {lang: run("clean", lang) for lang in LANGUAGES}
    lang_score = {lang: evaluate(t, "clean")["keyword"] for lang, t in clean.items()}
    chosen = max(LANGUAGES, key=lambda g: (lang_score[g]["distress_recall_pct"] - lang_score[g]["false_positive_pct"], g == "ur"))
    hard = run("noisyval_hard", chosen)
    res = {"clean": evaluate(clean[chosen], "clean"), "hard": evaluate(hard, "noisyval_hard")}
    a_ok = all(res[s]["A_keyword_minus_model"]["ci95"][1] >= 0 for s in res)
    b_ok = any(res[s]["B_or_minus_model"]["ci95"][0] > 0 for s in res)
    by_phrase = clean[chosen].assign(phrase=clean[chosen]["filename"].str.split("_").str[3])
    report = {
        "label": "VALIDATION ONLY (dev folds 1-4, out-of-fold joined-feature scores); frozen test not used",
        "model": f"openai-whisper {args.model}", "sample_len": SAMPLE_LEN, "languages_tried_on_clean": lang_score,
        "language_chosen": chosen, "ms_per_window_decode_laptop_cpu": timing, "results": res,
        "keyword_hit_pct_by_phrase_clean": {ph: round(100 * float(g["keyword"].mean()), 1) for ph, g in by_phrase.groupby("phrase")},
        "decision": {"adopt": bool(a_ok or b_ok), "A_not_clearly_worse_on_clean_and_hard": a_ok, "B_clearly_better_on_clean_or_hard": b_ok,
                     "rule": "adopt if (A) CI upper >= 0 on clean and hard, or (B) CI lower > 0 on clean or hard"},
    }
    (out / "keyword_results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
