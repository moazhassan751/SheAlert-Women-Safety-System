"""Task 2a: does adding Whisper-encoder features to YAMNet improve the custom clip classifier?

Feature sets (same windows, same items, aligned by item_id):
  'yamnet'  - the reference (2048-d, the 63.1 % model's features);
  'whisper' - DIAGNOSTIC ONLY, validation only, never a final candidate (Whisper alone is out of scope);
  'concat'  - yamnet + whisper (the only new candidate).
Head: StandardScaler + Ridge (FastRidgePath), grid level {0, 0.5, 1.0} x class weights {none, balanced} x alpha.

Declared before any run:
  * Validation score = Phase 4's: 0.5 clean + 0.25 moderate-noise + 0.25 hard-noise macro-F1, pooled out-of-fold
    over the 4 speaker rotations of folds 1-4. Best config per feature set = highest score (ties: larger alpha).
  * Decision: 'concat' replaces 'yamnet' only if its score minus yamnet's has a paired speaker-bootstrap 95 % CI
    entirely above 0.
  * Sentence-held-out check (validation only, reported, not used for the decision): every Aggression and Normal
    sentence is held out of training while it is evaluated (odd/even sentence halves), Distress phrases are kept.
    It shows how much of any gain comes from recognising the scripted sentences, which recur in every fold.
  * Frozen test fold 0: scored only with --score-test, only when the decision is 'concat', once, for both
    'yamnet' and 'concat' (paired, speaker-bootstrap CIs).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from custom.custom_data import DEV_FOLDS, TEST_FOLD, TEST_SPEAKERS, assert_no_test_leak, load_custom_splits  # noqa: E402
from custom.experiments import (EVAL_SETS, Config, Data, bootstrap_score_diff, finish, full_metrics, load_bank,  # noqa: E402
                                macro_f1, paired_diff_ci, score_of)
from custom.extract import KINDS  # noqa: E402
from custom.heads import FastRidgePath, class_balanced_weights  # noqa: E402
from experiment_protocol import apply_temperature, fit_temperature, threshold_at_far  # noqa: E402
from provenance import cache_config_hash, load_cached_npz, run_identity  # noqa: E402

FEATURES = ("yamnet", "whisper", "concat")
LEVELS = (0.0, 0.5, 1.0)
CLASS_WEIGHTS = ("none", "balanced")
ALPHAS = (10.0, 100.0, 1000.0, 10000.0, 100000.0)
REFERENCE = {"level": 1.0, "cw": "balanced", "hp": 1000.0}  # notebook 02's chosen model (63.1 % on the frozen test)
SENTENCE_HALVES = ({f"{p}{i:02d}" for p in ("L", "Q") for i in (1, 3, 5, 7, 9)},
                   {f"{p}{i:02d}" for p in ("L", "Q") for i in (2, 4, 6, 8)})


# ----------------------------------------------------------------------------- feature caches
def build_concat_cache(yamnet_dir: Path, whisper_dir: Path, out_dir: Path, pad: str = "zero") -> str:
    """Write yamnet || whisper features per kind, aligned by item_id; refuses differing item sets or metadata."""
    yh = json.loads((yamnet_dir / "cache_config.json").read_text())["hash"]
    wh = json.loads((whisper_dir / "cache_config.json").read_text())["hash"]
    chash = cache_config_hash({"concat": [yh, wh], "order": "yamnet features then whisper features"})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cache_config.json").write_text(json.dumps({"hash": chash, "config": {
        "yamnet_cache": str(yamnet_dir), "yamnet_hash": yh, "whisper_cache": str(whisper_dir), "whisper_hash": wh}}, indent=2))
    for kind in KINDS:
        fy, fw = yamnet_dir / f"{kind}__{pad}.npz", whisper_dir / f"{kind}__{pad}.npz"
        if not (fy.exists() and fw.exists()):
            continue
        y, w = load_cached_npz(fy, expected_hash=yh), load_cached_npz(fw, expected_hash=wh)
        iy, iw = y["item_id"].astype(str), w["item_id"].astype(str)
        if len(iy) != len(iw) or set(iy) != set(iw):
            raise ValueError(f"{kind}: YAMNet and Whisper caches hold different items")
        order = pd.Series(np.arange(len(iw)), index=iw)[iy].to_numpy()
        for field in ("filename", "speaker_id", "label", "fold"):
            if not np.array_equal(np.asarray(y[field]).astype(str), np.asarray(w[field])[order].astype(str)):
                raise ValueError(f"{kind}: {field} differs between the YAMNet and Whisper caches")
        np.savez_compressed(out_dir / f"{kind}__{pad}.npz", features=np.hstack([y["features"], w["features"][order]]).astype(np.float32),
                            item_id=y["item_id"], params=y["params"], filename=y["filename"], speaker_id=y["speaker_id"],
                            label=y["label"], fold=y["fold"], cache_config_hash=np.array(chash))
    return chash


def check_same_rows(datas: Dict[str, Data]) -> None:
    """Paired comparisons need identical row order in every bank of every feature set."""
    ref = datas["yamnet"].banks
    for feat, data in datas.items():
        for kind, bank in data.banks.items():
            if not np.array_equal(bank.meta["filename"].to_numpy(), ref[kind].meta["filename"].to_numpy()):
                raise ValueError(f"{feat}/{kind}: row order differs from the YAMNet cache")


# ----------------------------------------------------------------------------- training rows
def train_rows(data: Data, train_folds, level: float, cw: str, exclude_phrases=frozenset(), phrase_of=None):
    """Custom-only training set exactly as Data.train_set, optionally without some sentences (clean + aug copies)."""
    parts_x, parts_y = [], []
    for bank, extra in ((data.banks["clean"], None), (data.banks["aug"], level)):
        m = bank.meta["fold"].isin(train_folds)
        if extra is not None:
            m &= bank.meta["rank_u"] < extra
        if exclude_phrases:
            m &= ~bank.meta["filename"].map(phrase_of).isin(exclude_phrases)
        m = m.to_numpy()
        assert_no_test_leak(bank.meta[m])
        parts_x.append(bank.x[m]); parts_y.append(bank.meta["label"].to_numpy()[m])
    x, y = np.concatenate(parts_x), np.concatenate(parts_y).astype(int)
    w = class_balanced_weights(y) if cw == "balanced" else np.ones(len(y))
    return x, y, w


def ridge_grid(data: Data, feat: str, store: Dict) -> List[Dict]:
    rows = []
    for level in LEVELS:
        for cw in CLASS_WEIGHTS:
            oof = {a: {k: [] for k in EVAL_SETS} for a in ALPHAS}
            metas = {k: [] for k in EVAL_SETS}
            for val_fold in DEV_FOLDS:
                path = FastRidgePath(*train_rows(data, [f for f in DEV_FOLDS if f != val_fold], level, cw))
                for k, (xv, mv) in data.eval_sets([val_fold]).items():
                    metas[k].append(mv)
                    for a in ALPHAS:
                        oof[a][k].append(path.model(a).predict_proba(xv))
            rows += [finish(Config(feat, level, "ridge", a, cw, 1.0, data.pad), oof[a], metas, store) for a in ALPHAS]
    return rows


def best_row(rows: List[Dict], feat: str) -> Dict:
    return max((r for r in rows if r["regime"] == feat), key=lambda r: (r["val_score"], r["hp"], -r["level"]))


def key_of(row: Dict) -> str:
    return Config(row["regime"], row["level"], "ridge", row["hp"], row["cw"], 1.0, row["pad"]).key


# ----------------------------------------------------------------------------- sentence-held-out check
def sentence_heldout(data: Data, row: Dict, phrase_of: Dict[str, str]) -> Dict:
    """Validation probabilities when each Aggression/Normal sentence is unseen in training (Distress kept)."""
    probs = {k: [] for k in EVAL_SETS}; metas = {k: [] for k in EVAL_SETS}
    for val_fold in DEV_FOLDS:
        train_folds = [f for f in DEV_FOLDS if f != val_fold]
        evals = data.eval_sets([val_fold])
        acc = {k: np.zeros((len(evals[k][1]), 3)) for k in EVAL_SETS}
        hits = {k: np.zeros(len(evals[k][1])) for k in EVAL_SETS}
        for half in SENTENCE_HALVES:
            model = FastRidgePath(*train_rows(data, train_folds, row["level"], row["cw"], half, phrase_of)).model(row["hp"])
            for k, (xv, mv) in evals.items():
                phrase = mv["filename"].map(phrase_of)
                use = ((mv["label"] == 0) | phrase.isin(half)).to_numpy()  # held-out sentences (+ every Distress clip)
                acc[k][use] += model.predict_proba(xv[use]); hits[k][use] += 1
        for k in EVAL_SETS:
            if (hits[k] == 0).any():
                raise ValueError("a validation clip got no sentence-held-out prediction")
            probs[k].append(acc[k] / hits[k][:, None]); metas[k].append(evals[k][1])
    return {"probs": {k: np.concatenate(v) for k, v in probs.items()},
            "meta": {k: pd.concat(v).reset_index(drop=True) for k, v in metas.items()}}


def score_entry(entry: Dict) -> Dict:
    f1 = {k: macro_f1(entry["meta"][k]["label"].to_numpy(), entry["probs"][k].argmax(1)) for k in EVAL_SETS}
    return {**{f"f1_{k}": round(100 * v, 2) for k, v in f1.items()}, "score": round(100 * score_of(f1), 2)}


# ----------------------------------------------------------------------------- frozen test (once)
def score_test(datas, caches, rows, store, out: Path) -> Dict:
    test_kinds = {"clean_test": "clean", "noisy_test_moderate": "noisytest_moderate", "noisy_test_hard": "noisytest_hard",
                  "realworld_urdu_ood": "ood"}
    results, probs_by = {}, {}
    for feat in ("yamnet", "concat"):
        row, data = rows[feat], datas[feat]
        st = store[key_of(row)]
        val_probs, val_y = st["probs"]["clean"], st["meta"]["clean"]["label"].to_numpy()
        temperature = fit_temperature(np.log(np.clip(val_probs, 1e-12, 1)), val_y)
        thr5, rec5 = threshold_at_far(apply_temperature(val_probs, temperature)[:, 0], val_y, 0.05)
        model = FastRidgePath(*train_rows(data, list(DEV_FOLDS), row["level"], row["cw"])).model(row["hp"])
        w, b = model.folded_dense()
        (out / "models").mkdir(parents=True, exist_ok=True)
        np.savez(out / "models" / f"{feat}_ridge_dense.npz", kernel=w.astype(np.float32), bias=b.astype(np.float32),
                 note=np.array(f"{key_of(row)}; logits = x @ kernel + bias; probs = softmax(logits); T={temperature:.4f}"))
        sets = {}
        for name, kind in test_kinds.items():
            bank = load_bank(caches[feat], kind, data.pad, data.chash)
            keep = (bank.meta["fold"] == TEST_FOLD).to_numpy() if kind == "clean" else np.ones(len(bank.meta), bool)
            x, meta = bank.x[keep], bank.meta[keep].reset_index(drop=True)
            if name != "realworld_urdu_ood" and set(meta["speaker_id"]) - set(TEST_SPEAKERS):
                raise RuntimeError(f"{name} contains non-test speakers")
            p = apply_temperature(model.predict_proba(x), temperature)
            probs_by[(feat, name)] = (p, meta)
            clusters = meta["filename"].to_numpy() if name == "realworld_urdu_ood" else meta["speaker_id"].to_numpy()
            sets[name] = full_metrics(meta["label"].to_numpy(), p, clusters, threshold=thr5)
        results[feat] = {"config": key_of(row), "temperature": round(temperature, 4), "val_threshold_5pct_far": thr5,
                         "val_distress_recall_at_5pct_far": round(100 * rec5, 2), "n_features": int(len(w)), "sets": sets}
    results["concat_minus_yamnet"] = {}
    for name in test_kinds:
        pa, meta = probs_by[("concat", name)]; pb, _ = probs_by[("yamnet", name)]
        clusters = meta["filename"].to_numpy() if name == "realworld_urdu_ood" else meta["speaker_id"].to_numpy()
        results["concat_minus_yamnet"][name] = paired_diff_ci(meta["label"].to_numpy(), pa, pb, clusters)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, required=True)
    ap.add_argument("--yamnet-cache", type=Path, required=True)
    ap.add_argument("--whisper-cache", type=Path, required=True)
    ap.add_argument("--concat-cache", type=Path, required=True, help="output folder for the aligned yamnet||whisper features")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--kaggle-val-grid", type=Path, default=None, help="results_phase4/val_grid.csv: reference check")
    ap.add_argument("--score-test", action="store_true", help="score the frozen test ONCE (only if validation adopts concat)")
    args = ap.parse_args()
    out = args.out_dir; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = load_custom_splits(args.custom_root, verify=True)
    phrase_of = dict(zip(df["filename"], df["phrase_code"]))
    build_concat_cache(args.yamnet_cache, args.whisper_cache, args.concat_cache)
    caches = {"yamnet": args.yamnet_cache, "whisper": args.whisper_cache, "concat": args.concat_cache}
    datas = {feat: Data(path, "zero", None) for feat, path in caches.items()}
    check_same_rows(datas)

    store, rows = {}, []
    for feat in FEATURES:
        rows += ridge_grid(datas[feat], feat, store)
        print(f"validation grid done: {feat} ({time.time() - t0:.0f}s)", flush=True)
    grid = pd.DataFrame(rows).rename(columns={"regime": "features"})
    grid.to_csv(out / "val_grid.csv", index=False)

    best = {feat: best_row(rows, feat) for feat in FEATURES}
    ref_row = next(r for r in rows if r["regime"] == "yamnet" and r["level"] == REFERENCE["level"]
                   and r["cw"] == REFERENCE["cw"] and r["hp"] == REFERENCE["hp"])
    summary = {"identity": run_identity(splits_file=args.custom_root / "dataset_splits.csv", cache_dir=args.concat_cache,
                                        cache_hash=datas["concat"].chash, extra={
                                            "yamnet_cache": str(args.yamnet_cache), "yamnet_hash": datas["yamnet"].chash,
                                            "whisper_cache": str(args.whisper_cache), "whisper_hash": datas["whisper"].chash,
                                            "whisper_config": json.loads((args.whisper_cache / "cache_config.json").read_text())["config"]["encoder"],
                                            "selection_score": "0.5*clean + 0.25*moderate + 0.25*hard (val macro-F1, OOF, folds 1-4)"}),
               "label": "VALIDATION ONLY (custom folds 1-4); frozen test not used for any choice",
               "best_per_feature_set": {feat: {k: best[feat][k] for k in ("level", "cw", "hp", "val_score", "val_f1_clean", "val_f1_moderate", "val_f1_hard")}
                                        for feat in FEATURES},
               "reference_config_this_environment": {k: ref_row[k] for k in ("val_score", "val_f1_clean", "val_f1_moderate", "val_f1_hard")}}
    if args.kaggle_val_grid and args.kaggle_val_grid.exists():
        kg = pd.read_csv(args.kaggle_val_grid)
        kr = kg[(kg["regime"] == "custom_only") & (kg["head"] == "ridge") & (kg["level"] == REFERENCE["level"])
                & (kg["cw"] == REFERENCE["cw"]) & (kg["hp"] == REFERENCE["hp"]) & (kg["pad"] == "zero")]
        if len(kr):
            summary["reference_config_kaggle"] = {k: float(kr.iloc[0][k]) for k in ("val_score", "val_f1_clean", "val_f1_moderate", "val_f1_hard")}

    lo, hi = bootstrap_score_diff(store, key_of(best["concat"]), key_of(best["yamnet"]))
    diff = round(best["concat"]["val_score"] - best["yamnet"]["val_score"], 2)
    decision = "concat" if lo > 0 else "yamnet"
    summary["decision"] = {"concat_minus_yamnet_val_score": diff, "ci95": [round(lo, 2), round(hi, 2)], "adopt": decision,
                           "rule": "adopt concat only if the paired speaker-bootstrap 95 % CI is entirely above 0"}
    print(f"validation: concat - yamnet = {diff} points, CI [{lo:.2f}, {hi:.2f}] -> {decision}", flush=True)

    held = {}
    for feat in FEATURES:
        held[feat] = sentence_heldout(datas[feat], best[feat], phrase_of)
    h_store = {f"held|{feat}": e for feat, e in held.items()}
    hlo, hhi = bootstrap_score_diff(h_store, "held|concat", "held|yamnet")
    summary["sentence_heldout_check"] = {
        "what": "each Aggression/Normal sentence unseen in training while evaluated (odd/even halves); Distress phrases kept",
        **{feat: score_entry(e) for feat, e in held.items()},
        "concat_minus_yamnet_ci95": [round(hlo, 2), round(hhi, 2)]}
    print("sentence-held-out:", {feat: summary["sentence_heldout_check"][feat]["score"] for feat in FEATURES}, flush=True)

    if args.score_test:
        if decision != "concat":
            summary["test"] = "NOT SCORED: validation did not adopt concat (rule declared before the run)"
        else:
            test = score_test(datas, caches, best, store, out)
            (out / "test_results.json").write_text(json.dumps({"identity": summary["identity"], "results": test}, indent=2, default=str))
            summary["test"] = "scored once: see test_results.json"
    (out / "val_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "identity"}, indent=1, default=str))
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
