"""Phase 4: custom-data experiments. Everything is chosen on VALIDATION (custom folds 1-4, speaker
rotations); the frozen test fold 0 is scored ONCE per final candidate.

Grid: training data {public only (zero-shot), custom only, public + custom} x augmentation level
{0, 20, 30, 50, 100 %} x heads {Ridge (alpha grid), LogReg (C grid), MLP M0 (3 real seeds)} x
class weighting {none, balanced}; public+custom also tunes the custom-sample weight.
Same recipe for every variant. Validation score (declared before any run):
    score = 0.5 * macroF1(clean val) + 0.25 * macroF1(moderate-noise val) + 0.25 * macroF1(hard-noise val)
pooled over the 4 rotations (out-of-fold). Simplicity rule: a simpler head (ridge < logreg < mlp)
replaces a better-scoring one when the paired speaker-bootstrap 95 % CI of their score difference
contains 0.
Outputs (all with run_identity): val_grid.csv, level_curve.csv/png, selection.json,
test_results.json/csv, confusion matrices, level_balance.csv, final models (npz / keras).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from custom import augment_v2 as A  # noqa: E402
from custom.custom_data import DEV_FOLDS, TEST_SPEAKERS, assert_no_test_leak, load_custom_splits  # noqa: E402
from custom.heads import FastRidgePath, class_balanced_weights, fit_logreg, fit_mlp  # noqa: E402
from experiment_protocol import apply_temperature, fit_temperature, threshold_at_far, alert_metrics_at_threshold  # noqa: E402
from provenance import load_cached_npz, run_identity, sha256_file  # noqa: E402

ALPHAS = (1.0, 10.0, 100.0, 1000.0)
CS = (0.01, 0.1, 1.0)
MLP_SEEDS = (11, 29, 43)
PUB_WEIGHTS = (1.0, 5.0, 20.0)
MLP_MAX_EPOCHS = 40
COMPLEXITY = {"ridge": 0, "logreg": 1, "mlp": 2}
EVAL_SETS = ("clean", "moderate", "hard")


# ----------------------------------------------------------------------------- data
@dataclass
class Bank:
    """Features of one kind (clean / aug / noisy...) for one pad policy, indexed by filename."""
    x: np.ndarray
    meta: pd.DataFrame


def load_bank(cache_dir: Path, kind: str, pad: str, chash: str) -> Bank:
    d = load_cached_npz(cache_dir / f"{kind}__{pad}.npz", expected_hash=chash)
    meta = pd.DataFrame({"filename": d["filename"].astype(str), "speaker_id": d["speaker_id"].astype(str),
                         "label": d["label"].astype(int), "fold": d["fold"].astype(int)})
    return Bank(d["features"].astype(np.float32), meta)


def select(bank: Bank, mask: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    return bank.x[mask], bank.meta[mask].reset_index(drop=True)


class Data:
    def __init__(self, cache_dir: Path, pad: str, public: Optional[Dict] = None):
        cfg = json.loads((cache_dir / "cache_config.json").read_text())
        self.chash = cfg["hash"]
        self.pad = pad
        self.banks = {
            "clean": load_bank(cache_dir, "clean", pad, self.chash),
            "aug": load_bank(cache_dir, "aug", pad, self.chash),
            "moderate": load_bank(cache_dir, "noisyval_moderate", pad, self.chash),
            "hard": load_bank(cache_dir, "noisyval_hard", pad, self.chash),
        }
        aug = self.banks["aug"].meta
        aug["rank_u"] = [A.stable_unit(f) for f in aug["filename"]]
        self.public = public  # {"x":..., "y":...} or None

    def train_set(self, train_folds, level: float, regime: str, cw: str, pub_weight: float):
        clean = self.banks["clean"]
        xc, mc = select(clean, clean.meta["fold"].isin(train_folds).to_numpy())
        aug = self.banks["aug"]
        am = aug.meta
        xa, ma = select(aug, (am["fold"].isin(train_folds) & (am["rank_u"] < level)).to_numpy())
        assert_no_test_leak(mc, ma)
        x = np.concatenate([xc, xa]); y = np.concatenate([mc["label"], ma["label"]]).astype(int)
        w = class_balanced_weights(y) if cw == "balanced" else np.ones(len(y))
        if regime == "public_plus_custom":
            px, py = self.public["x"], self.public["y"]
            pw = class_balanced_weights(py) if cw == "balanced" else np.ones(len(py))
            # custom samples weighted pub_weight x relative to a public sample; total re-normalised to mean 1
            x = np.concatenate([px, x]); y = np.concatenate([py, y]).astype(int)
            w = np.concatenate([pw, w * pub_weight]); w = w / w.mean()
        return x, y, w

    def eval_sets(self, folds) -> Dict[str, tuple[np.ndarray, pd.DataFrame]]:
        return {k: select(self.banks[k], self.banks[k].meta["fold"].isin(folds).to_numpy()) for k in EVAL_SETS}


# ----------------------------------------------------------------------------- metrics
def macro_f1(y, p) -> float:
    return float(f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0))


def full_metrics(y: np.ndarray, probs: np.ndarray, speakers: np.ndarray, threshold: Optional[float] = None, n_boot: int = 2000) -> Dict:
    pred = probs.argmax(1)
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    normal = y == 2
    out = {
        "n": int(len(y)), "n_speakers": int(len(np.unique(speakers))),
        "accuracy": 100 * float(accuracy_score(y, pred)), "macro_f1": 100 * macro_f1(y, pred),
        "recall_distress": 100 * float(rec[0]), "recall_aggression": 100 * float(rec[1]), "recall_normal": 100 * float(rec[2]),
        "normal_predicted_distress_pct": 100 * float(np.mean(pred[normal] == 0)) if normal.any() else None,
        "confusion_rows_true_DAN": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    }
    if threshold is not None:
        out["alert_at_val_threshold"] = {k: 100 * v for k, v in alert_metrics_at_threshold(y, probs[:, 0], threshold).items()}
    # speaker-cluster bootstrap CIs
    rng = np.random.default_rng(11)
    uniq = np.unique(speakers); idx = {s: np.flatnonzero(speakers == s) for s in uniq}
    f1s, accs, rds = [], [], []
    for _ in range(n_boot):
        take = np.concatenate([idx[s] for s in rng.choice(uniq, len(uniq))])
        f1s.append(macro_f1(y[take], pred[take])); accs.append(float(np.mean(y[take] == pred[take])))
        d = y[take] == 0
        if d.any():
            rds.append(float(np.mean(pred[take][d] == 0)))
    q = lambda v: [round(100 * float(np.quantile(v, 0.025)), 1), round(100 * float(np.quantile(v, 0.975)), 1)]
    out.update({"macro_f1_ci95": q(f1s), "accuracy_ci95": q(accs), "recall_distress_ci95": q(rds) if rds else None})
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items()}


def paired_diff_ci(y, p_a, p_b, speakers, n_boot: int = 2000) -> Dict:
    """Macro-F1(a) - macro-F1(b) with a speaker-bootstrap 95 % CI (same clips, paired)."""
    rng = np.random.default_rng(29)
    uniq = np.unique(speakers); idx = {s: np.flatnonzero(speakers == s) for s in uniq}
    pa, pb = p_a.argmax(1), p_b.argmax(1)
    diffs = []
    for _ in range(n_boot):
        take = np.concatenate([idx[s] for s in rng.choice(uniq, len(uniq))])
        diffs.append(macro_f1(y[take], pa[take]) - macro_f1(y[take], pb[take]))
    point = macro_f1(y, pa) - macro_f1(y, pb)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"diff_pct_points": round(100 * point, 2), "ci95": [round(100 * lo, 2), round(100 * hi, 2)],
            "verdict": "clear difference" if (lo > 0 or hi < 0) else "no clear difference"}


def score_of(f1: Dict[str, float]) -> float:
    return 0.5 * f1["clean"] + 0.25 * f1["moderate"] + 0.25 * f1["hard"]


# ----------------------------------------------------------------------------- validation grid
@dataclass
class Config:
    regime: str
    level: float
    head: str
    hp: float
    cw: str
    pub_weight: float = 1.0
    pad: str = "zero"
    seeds: tuple = field(default_factory=tuple)

    @property
    def key(self) -> str:
        return f"{self.regime}|L{self.level}|{self.head}|hp{self.hp}|{self.cw}|w{self.pub_weight}|{self.pad}"


def run_rotations(data: Data, cfg: Config, store: Dict[str, Dict]) -> Dict:
    """OOF validation probabilities for one config over the 4 rotations (ridge path fits handled outside)."""
    oof = {k: [] for k in EVAL_SETS}; metas = {k: [] for k in EVAL_SETS}; epochs = []
    for val_fold in DEV_FOLDS:
        train_folds = [f for f in DEV_FOLDS if f != val_fold]
        x, y, w = data.train_set(train_folds, cfg.level, cfg.regime, cfg.cw, cfg.pub_weight)
        evals = data.eval_sets([val_fold])
        if cfg.head == "logreg":
            models = [fit_logreg(x, y, cfg.hp, sample_weight=w)]
        else:
            models = [fit_mlp(x, y, s, sample_weight=w, val=(evals["clean"][0], evals["clean"][1]["label"].to_numpy()), max_epochs=MLP_MAX_EPOCHS) for s in cfg.seeds]
            epochs += [m.best_epoch for m in models]
        for k, (xv, mv) in evals.items():
            oof[k].append(np.mean([m.predict_proba(xv) for m in models], axis=0)); metas[k].append(mv)
    return finish(cfg, oof, metas, store, extra={"mlp_best_epochs": epochs} if epochs else {})


def finish(cfg: Config, oof, metas, store, extra=None) -> Dict:
    probs = {k: np.concatenate(v) for k, v in oof.items()}
    meta = {k: pd.concat(v).reset_index(drop=True) for k, v in metas.items()}
    f1 = {k: macro_f1(meta[k]["label"].to_numpy(), probs[k].argmax(1)) for k in EVAL_SETS}
    store[cfg.key] = {"cfg": cfg, "probs": probs, "meta": meta, **(extra or {})}
    clean_y = meta["clean"]["label"].to_numpy()
    rec = recall_score(clean_y, probs["clean"].argmax(1), labels=[0, 1, 2], average=None, zero_division=0)
    return {**{k: v for k, v in asdict(cfg).items() if k != "seeds"}, "n_seeds": len(cfg.seeds) or None,
            **{f"val_f1_{k}": round(100 * v, 2) for k, v in f1.items()}, "val_score": round(100 * score_of(f1), 2),
            "val_recall_distress": round(100 * rec[0], 1), **(extra or {})}


def ridge_grid(data: Data, regime: str, level: float, cw: str, pub_weight: float, store) -> List[Dict]:
    oof = {a: {k: [] for k in EVAL_SETS} for a in ALPHAS}; metas = {k: [] for k in EVAL_SETS}
    for val_fold in DEV_FOLDS:
        train_folds = [f for f in DEV_FOLDS if f != val_fold]
        x, y, w = data.train_set(train_folds, level, regime, cw, pub_weight)
        path = FastRidgePath(x, y, w)
        evals = data.eval_sets([val_fold])
        for k, (xv, mv) in evals.items():
            metas[k].append(mv)
            for a in ALPHAS:
                oof[a][k].append(path.model(a).predict_proba(xv))
    return [finish(Config(regime, level, "ridge", a, cw, pub_weight, data.pad), oof[a], metas, store) for a in ALPHAS]


def logreg_grid(data: Data, regime: str, level: float, cw: str, pub_weight: float, store) -> List[Dict]:
    """All C values per rotation with ONE warm-started LogisticRegression (C ascending): same optimum,
    fewer L-BFGS iterations than independent fits."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from custom.heads import SkModel

    oof = {c: {k: [] for k in EVAL_SETS} for c in CS}; metas = {k: [] for k in EVAL_SETS}
    for val_fold in DEV_FOLDS:
        train_folds = [f for f in DEV_FOLDS if f != val_fold]
        x, y, w = data.train_set(train_folds, level, regime, cw, pub_weight)
        scaler = StandardScaler().fit(x); xs = scaler.transform(x)
        clf = LogisticRegression(max_iter=3000, warm_start=True)
        evals = data.eval_sets([val_fold])
        for k, (xv, mv) in evals.items():
            metas[k].append(mv)
        for c in sorted(CS):
            clf.set_params(C=c); clf.fit(xs, y, sample_weight=w)
            model = SkModel(scaler, clf)
            for k, (xv, _) in evals.items():
                oof[c][k].append(model.predict_proba(xv))
    return [finish(Config(regime, level, "logreg", c, cw, pub_weight, data.pad), oof[c], metas, store) for c in CS]


def bootstrap_score_diff(store, key_a: str, key_b: str, n_boot: int = 1000) -> tuple[float, float]:
    """Paired speaker bootstrap of val score(a) - score(b) on the shared OOF clips."""
    a, b = store[key_a], store[key_b]
    spk = a["meta"]["clean"]["speaker_id"].to_numpy(); uniq = np.unique(spk)
    rng = np.random.default_rng(43); diffs = []
    idx = {k: {s: np.flatnonzero(a["meta"][k]["speaker_id"].to_numpy() == s) for s in uniq} for k in EVAL_SETS}
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq)); f = {}
        for k in EVAL_SETS:
            t = np.concatenate([idx[k][s] for s in pick]); y = a["meta"][k]["label"].to_numpy()[t]
            f[k] = (macro_f1(y, a["probs"][k][t].argmax(1)), macro_f1(y, b["probs"][k][t].argmax(1)))
        diffs.append(score_of({k: v[0] for k, v in f.items()}) - score_of({k: v[1] for k, v in f.items()}))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return 100 * float(lo), 100 * float(hi)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-root", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--public-cache-dir", type=Path, required=True, help="official center_3s cache (pinned SHA)")
    ap.add_argument("--public-splits", type=Path, required=True)
    ap.add_argument("--public-audit", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--levels", nargs="+", type=float, default=[0.0, 0.2, 0.3, 0.5, 1.0])
    ap.add_argument("--pads", nargs="+", default=["zero", "native", "noise"])
    ap.add_argument("--skip-mlp", action="store_true")
    ap.add_argument("--heads", nargs="+", default=["ridge", "logreg", "mlp"], help="dry-run: e.g. --heads ridge")
    ap.add_argument("--quick", action="store_true", help="dry-run: 1 MLP seed, 1 C, levels 0 and 0.5")
    args = ap.parse_args()
    out = args.out_dir; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    global ALPHAS, CS, MLP_SEEDS, PUB_WEIGHTS, MLP_MAX_EPOCHS
    if args.quick:
        CS, MLP_SEEDS, PUB_WEIGHTS, MLP_MAX_EPOCHS = (0.1,), (11,), (5.0,), 2
        args.levels = [0.0, 0.5]

    df = load_custom_splits(args.custom_root, verify=True)
    from head_experiments import load_verified_data
    pub_folds, _ = load_verified_data(args.public_cache_dir, args.public_splits, args.public_audit)
    public = {"x": np.concatenate([pub_folds[f]["features"] for f in range(5)]),
              "y": np.concatenate([pub_folds[f]["labels"] for f in range(5)]).astype(int)}
    identity = run_identity(splits_file=args.custom_root / "dataset_splits.csv", audit_csv=args.public_audit,
                            cache_dir=args.cache_dir, cache_hash=json.loads((args.cache_dir / "cache_config.json").read_text())["hash"],
                            seeds=MLP_SEEDS, extra={"public_splits_sha256": sha256_file(args.public_splits),
                                                    "public_cache_dir": str(args.public_cache_dir),
                                                    "selection_score": "0.5*clean + 0.25*moderate + 0.25*hard (val macro-F1)"})
    (out / "run_identity.json").write_text(json.dumps(identity, indent=2))

    # 0. Reference: public Ridge R0 nested CV in THIS environment (expect 73.30 % pooled macro-F1)
    ref = reproduce_public_r0(pub_folds)
    (out / "reference_public_r0.json").write_text(json.dumps(ref, indent=2))
    print("public R0 reference (this environment):", ref["pooled_macro_f1"], "% (official 73.30)", flush=True)

    rows, store = [], {}
    # 1. Pad policy on validation: custom-only ridge, level 0, no class weights
    pad_rows = []
    for pad in args.pads:
        data = Data(args.cache_dir, pad, public)
        pad_rows += ridge_grid(data, "custom_only", 0.0, "none", 1.0, store)
    pad_df = pd.DataFrame(pad_rows); pad_df.to_csv(out / "val_pad_selection.csv", index=False)
    best_pad = pad_df.sort_values("val_score", ascending=False).iloc[0]["pad"]
    print("pad selection (val):", pad_df.groupby("pad")["val_score"].max().round(2).to_dict(), "->", best_pad, flush=True)
    data = Data(args.cache_dir, best_pad, public)
    rows += [r for r in pad_rows if r["pad"] == best_pad]  # other pads only in val_pad_selection.csv

    # 2. Public-only zero-shot (no custom training): ridge alpha on public, scored on custom dev clips
    zs = zero_shot_public(data, public, store, best_pad)
    rows.append(zs)

    # 3. Main grid with the chosen pad
    for level in args.levels:
        for cw in ("none", "balanced"):
            rows += ridge_grid(data, "custom_only", level, cw, 1.0, store) if (level, cw) != (0.0, "none") else []
            for pw in PUB_WEIGHTS:
                rows += ridge_grid(data, "public_plus_custom", level, cw, pw, store)
        print(f"ridge done for level {level} ({time.time() - t0:.0f}s)", flush=True)
    grid = pd.DataFrame(rows)
    best_cw = {r: grid[(grid["regime"] == r) & (grid["head"] == "ridge")].sort_values("val_score").iloc[-1] for r in ("custom_only", "public_plus_custom")}
    for level in args.levels:
        for regime in ("custom_only", "public_plus_custom"):
            b = best_cw[regime]
            if "logreg" in args.heads:
                rows += logreg_grid(data, regime, level, b["cw"], b["pub_weight"], store)
            # MLP: every level for custom-only (cheap); for public+custom (23k samples, several GPU hours
            # for the full sweep) only at level 0 and at the ridge-best level - stated in the report.
            if "mlp" in args.heads and not args.skip_mlp and (regime == "custom_only" or level in (0.0, float(b["level"]))):
                rows.append(run_rotations(data, Config(regime, level, "mlp", 0.0, b["cw"], b["pub_weight"], best_pad, MLP_SEEDS), store))
        print(f"logreg/mlp done for level {level} ({time.time() - t0:.0f}s)", flush=True)
    grid = pd.DataFrame(rows)
    grid.to_csv(out / "val_grid.csv", index=False)
    pd.DataFrame(A.level_report(A.plan_copies(df[df["fold"].isin(DEV_FOLDS)]), df[df["fold"].isin(DEV_FOLDS)])).to_csv(out / "level_balance.csv", index=False)
    level_curve(grid, store, out)

    # 4. Selection on validation (with the simplicity rule) -> final candidates
    selection = select_candidates(grid, store)
    (out / "selection.json").write_text(json.dumps(selection, indent=2, default=str))
    print("selected:", {k: v["key"] for k, v in selection.items()}, flush=True)

    # 5. Refit on all dev folds, calibrate on OOF validation, score the frozen test ONCE per candidate
    test = final_test(args, data, public, store, selection, out)
    (out / "test_results.json").write_text(json.dumps({"identity": identity, "results": test}, indent=2, default=str))
    flat = [{"candidate": c, "set": s, **{k: v for k, v in m.items() if not isinstance(v, (list, dict))}}
            for c, r in test.items() for s, m in r["sets"].items()]
    pd.DataFrame(flat).to_csv(out / "test_results.csv", index=False)
    print(pd.DataFrame(flat)[["candidate", "set", "macro_f1", "recall_distress", "normal_predicted_distress_pct"]].to_string(), flush=True)
    print(f"done in {time.time() - t0:.0f}s")
    return 0


def reproduce_public_r0(folds) -> Dict:
    """head_experiments R0 (alpha in 0.1/1/10 chosen on the val fold, nested rotation) with FastRidgePath."""
    preds, ys = [], []
    for t in range(5):
        v = (t + 1) % 5; tr = [f for f in range(5) if f not in (t, v)]
        path = FastRidgePath(np.concatenate([folds[f]["features"] for f in tr]), np.concatenate([folds[f]["labels"] for f in tr]))
        best = max((0.1, 1.0, 10.0), key=lambda a: macro_f1(folds[v]["labels"], path.model(a).predict_proba(folds[v]["features"]).argmax(1)))
        preds.append(path.model(best).predict_proba(folds[t]["features"]).argmax(1)); ys.append(folds[t]["labels"])
    pooled = round(100 * macro_f1(np.concatenate(ys), np.concatenate(preds)), 2)
    return {"pooled_macro_f1": pooled, "official": 73.30, "abs_diff": round(abs(pooled - 73.30), 2),
            "note": "Ridge is deterministic: one run equals the official 15-run mean when the environment matches."}


def zero_shot_public(data: Data, public, store, pad) -> Dict:
    """Shipped recipe: StandardScaler + Ridge(alpha=1) on all public folds; never sees custom audio."""
    model = FastRidgePath(public["x"], public["y"]).model(1.0)
    cfg = Config("public_only", 0.0, "ridge", 1.0, "none", 1.0, pad)
    oof = {k: [] for k in EVAL_SETS}; metas = {k: [] for k in EVAL_SETS}
    for val_fold in DEV_FOLDS:
        for k, (xv, mv) in data.eval_sets([val_fold]).items():
            oof[k].append(model.predict_proba(xv)); metas[k].append(mv)
    store["__public_model__"] = model
    return finish(cfg, oof, metas, store)


def select_candidates(grid: pd.DataFrame, store) -> Dict:
    sel = {"public_only": grid[grid.regime == "public_only"].iloc[0].to_dict()}
    for regime in ("custom_only", "public_plus_custom"):
        g = grid[grid.regime == regime].sort_values("val_score", ascending=False)
        best = g.iloc[0]
        chosen = best
        for head in sorted(COMPLEXITY, key=COMPLEXITY.get):  # simplest first
            if COMPLEXITY[head] >= COMPLEXITY[best["head"]]:
                break
            simpler = g[g["head"] == head]
            if len(simpler) == 0:
                continue
            s = simpler.iloc[0]
            lo, hi = bootstrap_score_diff(store, key_of(best), key_of(s))
            if lo <= 0.0 <= hi:
                chosen = s
                chosen = chosen.copy(); chosen["simplicity_rule"] = f"{head} within noise of {best['head']} (score diff CI [{lo:.2f}, {hi:.2f}])"
                break
        sel[regime] = chosen.to_dict()
    for k, v in sel.items():
        v["key"] = key_of(v)
    return sel


def key_of(row) -> str:
    return Config(row["regime"], row["level"], row["head"], row["hp"], row["cw"], row["pub_weight"], row["pad"]).key


def level_curve(grid: pd.DataFrame, store, out: Path) -> None:
    rows = []
    for (regime, head), g in grid[grid.regime != "public_only"].groupby(["regime", "head"]):
        for level, gl in g.groupby("level"):
            b = gl.sort_values("val_score").iloc[-1]
            rows.append({"regime": regime, "head": head, "level": level, "val_score": b["val_score"], "val_f1_clean": b["val_f1_clean"],
                         "val_f1_moderate": b["val_f1_moderate"], "val_f1_hard": b["val_f1_hard"]})
    curve = pd.DataFrame(rows)
    # CI of each level vs level 0 (same regime/head, best hp) on validation
    cis = []
    for r in curve.itertuples():
        base = curve[(curve.regime == r.regime) & (curve["head"] == r.head) & (curve.level == 0.0)]
        if r.level == 0.0 or base.empty:
            cis.append(None); continue
        g = grid[(grid.regime == r.regime) & (grid["head"] == r.head)]
        ka = key_of(g[g.level == r.level].sort_values("val_score").iloc[-1]); kb = key_of(g[g.level == 0.0].sort_values("val_score").iloc[-1])
        cis.append([round(v, 2) for v in bootstrap_score_diff(store, ka, kb)])
    curve["score_minus_level0_ci95"] = cis
    curve.to_csv(out / "level_curve.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for (regime, head), g in curve.groupby(["regime", "head"]):
            ax.plot(100 * g["level"], g["val_score"], marker="o", label=f"{regime} / {head}")
        ax.set_xlabel("augmented copies (% of training set)"); ax.set_ylabel("validation score (macro-F1 %)")
        ax.set_title("Augmentation level vs validation score (custom folds 1-4)"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(out / "level_curve.png", dpi=150); plt.close(fig)
    except Exception as exc:
        print("plot skipped:", exc)


def final_test(args, data: Data, public, store, selection, out: Path) -> Dict:
    """Refit each candidate on folds 1-4, calibrate on its OOF validation probabilities, score test once."""
    df = load_custom_splits(args.custom_root, verify=True)
    test_kinds = {"clean_test": "clean", "noisy_test_moderate": "noisytest_moderate", "noisy_test_hard": "noisytest_hard", "realworld_urdu_ood": "ood"}
    banks = {name: load_bank(args.cache_dir, kind, data.pad, data.chash) for name, kind in test_kinds.items()}
    clean = banks["clean_test"]  # the clean bank holds every fold: keep only the frozen test fold
    keep = (clean.meta["fold"] == 0).to_numpy()
    banks["clean_test"] = Bank(clean.x[keep], clean.meta[keep].reset_index(drop=True))
    for name, b in banks.items():
        if name != "realworld_urdu_ood" and (set(b.meta["speaker_id"]) - set(TEST_SPEAKERS)):
            raise RuntimeError(f"{name} contains non-test speakers")
    results, probs_by = {}, {}
    for cand, row in selection.items():
        st = store[row["key"]]
        val_probs, val_y = st["probs"]["clean"], st["meta"]["clean"]["label"].to_numpy()
        temperature = fit_temperature(np.log(np.clip(val_probs, 1e-12, 1)), val_y)
        cal_val = apply_temperature(val_probs, temperature)
        thr5, rec5 = threshold_at_far(cal_val[:, 0], val_y, 0.05)
        model_info = refit(data, public, row, st, cand, out, store)
        sets = {}
        for name, b in banks.items():
            p = apply_temperature(np.mean([m.predict_proba(b.x) for m in model_info["models"]], axis=0), temperature)
            probs_by[(cand, name)] = (p, b.meta)
            clusters = b.meta["filename"].to_numpy() if name == "realworld_urdu_ood" else b.meta["speaker_id"].to_numpy()  # OOD has no speaker ids
            sets[name] = full_metrics(b.meta["label"].to_numpy(), p, clusters, threshold=thr5)
        lat = latency_ms(model_info["models"][0], banks["clean_test"].x[:1])
        results[cand] = {"config": row["key"], "temperature": round(temperature, 4), "val_threshold_5pct_far": thr5,
                         "val_distress_recall_at_5pct_far": round(100 * rec5, 2), "head_params": model_info["models"][0].n_params,
                         "head_size_kb_fp16": round(2 * model_info["models"][0].n_params / 1024, 1),
                         "head_latency_ms_host_cpu": lat, "n_models_averaged": len(model_info["models"]), "sets": sets,
                         "note": "Full on-device model = YAMNet backbone (shipped FP16 TFLite with ridge head: 6.18 MB) + this head; "
                                 "host CPU latency is not phone latency."}
    # paired comparisons vs the public-only (zero-shot) reference on every test set
    for cand in results:
        if cand == "public_only":
            continue
        results[cand]["vs_public_only"] = {}
        for name in banks:
            pa, meta = probs_by[(cand, name)]; pb, _ = probs_by[("public_only", name)]
            spk = meta["speaker_id"].to_numpy() if name != "realworld_urdu_ood" else meta["filename"].to_numpy()
            results[cand]["vs_public_only"][name] = paired_diff_ci(meta["label"].to_numpy(), pa, pb, spk)
    return results


def refit(data: Data, public, row, st, cand: str, out: Path, store) -> Dict:
    if cand == "public_only":
        model = store["__public_model__"]; models = [model]
    else:
        x, y, w = data.train_set(list(DEV_FOLDS), row["level"], row["regime"], row["cw"], row["pub_weight"])
        if row["head"] == "ridge":
            models = [FastRidgePath(x, y, w).model(row["hp"])]
        elif row["head"] == "logreg":
            models = [fit_logreg(x, y, row["hp"], sample_weight=w)]
        else:
            ep = int(np.median(st.get("mlp_best_epochs") or [20]))
            models = [fit_mlp(x, y, s, sample_weight=w, fixed_epochs=ep) for s in MLP_SEEDS]
    mdir = out / "models"; mdir.mkdir(exist_ok=True)
    m0 = models[0]
    if hasattr(m0, "folded_dense"):
        wd, bd = m0.folded_dense()
        np.savez(mdir / f"{cand}_ridge_dense.npz", kernel=wd.astype(np.float32), bias=bd.astype(np.float32),
                 note=np.array("logits = x @ kernel + bias; probs = softmax(logits); x = concat(mean,max) YAMNet 2048-d"))
    elif hasattr(m0, "keras_model"):
        for i, m in enumerate(models):
            m.keras_model.save(mdir / f"{cand}_mlp_seed{i}.keras")
            np.savez(mdir / f"{cand}_mlp_seed{i}_scaler.npz", mean=m.scaler.mean_, scale=m.scaler.scale_)  # input scaling lives outside Keras
    elif hasattr(m0, "clf"):
        np.savez(mdir / f"{cand}_logreg.npz", mean=m0.scaler.mean_, scale=m0.scaler.scale_, coef=m0.clf.coef_, intercept=m0.clf.intercept_)
    return {"models": models}


def latency_ms(model, x1: np.ndarray, reps: int = 200) -> float:
    model.predict_proba(x1)
    t = time.perf_counter()
    for _ in range(reps):
        model.predict_proba(x1)
    return round(1000 * (time.perf_counter() - t) / reps, 3)


if __name__ == "__main__":
    raise SystemExit(main())
