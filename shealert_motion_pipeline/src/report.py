"""Step 6b: figures + outputs/report.md from the saved pipeline outputs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .augment import Augmenter
from .baseline import summarise
from .config import load_config
from .windowing import load_recordings, make_windows, threshold_sweep

COL = {"Struggle": "#c0392b", "Forced": "#b9770e", "Normal": "#1f77b4"}
CH = ["ax", "ay", "az", "gx", "gy", "gz"]


def fig_qc(qc, fdir):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    x = np.arange(len(qc))
    for k, (c, lab) in enumerate([("acc_hz_before", "accelerometer"), ("gyr_hz_before", "gyroscope")]):
        ax[k].scatter(x[~qc.flagged], qc[c][~qc.flagged], s=8, c="#2e86c1", label="native rate (normal)")
        ax[k].scatter(x[qc.flagged], qc[c][qc.flagged], s=14, c="#c0392b", label="flagged -> resampled")
        ax[k].axhline(50, color="k", ls="--", lw=0.8, label="target 50 Hz")
        ax[k].set_yscale("log"); ax[k].set_title(f"{lab}: native rate before resampling"); ax[k].set_xlabel("recording index"); ax[k].set_ylabel("Hz")
    ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(fdir / "01_qc_rates.png", dpi=140); plt.close(fig)


def fig_event_profile(recs, cfg, fdir):
    hz = cfg["preprocess"]["target_hz"]; edges = np.arange(0, 14.01, 0.5)
    fig, axs = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    for j, cls in enumerate([c for c in cfg["classes"] if c != "Normal"]):
        dyn, gy = [], []
        for r in recs.values():
            if r["cls"] != cls: continue
            x = r["x"]; t = r["t0"] + np.arange(len(x)) / hz
            am = np.linalg.norm(x[:, :3], axis=1); am = am - am.mean(); gm = np.linalg.norm(x[:, 3:], axis=1)
            idx = np.digitize(t, edges) - 1
            dyn.append([np.sqrt((am[idx == b] ** 2).mean()) if (idx == b).any() else np.nan for b in range(len(edges) - 1)])
            gy.append([gm[idx == b].mean() if (idx == b).any() else np.nan for b in range(len(edges) - 1)])
        mid = (edges[:-1] + edges[1:]) / 2
        for i, (arr, lab) in enumerate([(dyn, "accel dynamic RMS (m/s²)"), (gy, "|gyro| mean (rad/s)")]):
            a = np.array(arr); ax = axs[i, j]
            ax.plot(mid, np.nanmedian(a, 0), color=COL[cls]); ax.fill_between(mid, np.nanpercentile(a, 25, 0), np.nanpercentile(a, 75, 0), color=COL[cls], alpha=0.2)
            ax.axvspan(0, cfg["windowing"]["calm_start_s"], color="grey", alpha=0.2); ax.axvspan(14 - cfg["windowing"]["calm_end_s"], 14, color="grey", alpha=0.2)
            ax.set_title(f"{cls}: {lab}", fontsize=9); ax.set_xlabel("time in recording (s)")
    fig.suptitle("Is the nominal 2 s calm / 10 s event / 2 s calm timing real? (median and IQR over recordings; grey = nominal calm)", fontsize=9)
    fig.tight_layout(); fig.savefig(fdir / "02_event_profile.png", dpi=140); plt.close(fig)


def fig_window_counts(meta, fdir):
    t = meta.assign(cls=meta.label_name.fillna(meta.cls), state=np.where(meta.kept, "kept", "dropped (calm)")).groupby(["subject_id", "cls", "state"]).size().unstack("state", fill_value=0)
    subs = sorted(meta.subject_id.unique()); fig, ax = plt.subplots(figsize=(10, 3.8)); w = 0.27
    classes = [c for c in COL]
    for k, cls in enumerate(classes):
        kept = [t.loc[(s, cls), "kept"] if (s, cls) in t.index else 0 for s in subs]
        drop = [t.loc[(s, cls), "dropped (calm)"] if (s, cls) in t.index else 0 for s in subs]
        xs = np.arange(len(subs)) + (k - 1) * w
        ax.bar(xs, kept, w, color=COL[cls], label=f"{cls} kept"); ax.bar(xs, drop, w, bottom=kept, color=COL[cls], alpha=0.3, label=f"{cls} dropped")
    ax.set_xticks(range(len(subs))); ax.set_xticklabels(subs); ax.set_ylabel("windows"); ax.legend(fontsize=7, ncol=3); ax.set_title("Windows per subject and class (faded = dropped: calm segment or per-recording cap)")
    fig.tight_layout(); fig.savefig(fdir / "03_window_counts.png", dpi=140); plt.close(fig)


def _pick(meta, cls):
    c = meta[(meta.kept) & (meta.cls == cls) & (meta.event_frac == 1.0)]
    c = c[c.subject_id == sorted(c.subject_id.unique())[0]]
    return c.iloc[len(c) // 2]


def fig_aug_examples(cfg, X, meta, recs, fdir):
    tr = meta.index[meta.kept]
    aug = Augmenter(cfg, recs, X[tr].reshape(-1, 6).std(0), seed=cfg["augment"]["seed"])
    fig, axs = plt.subplots(2 * len(cfg["classes"]), 4, figsize=(13, 4.3 * len(cfg["classes"])), sharex=True)
    for j, cls in enumerate(cfg["classes"]):
        m = _pick(meta, cls); raw = recs[m.rec_id]["x"][m.start:m.start + 100]; t = np.arange(100) / 50
        for k in range(4):
            if k == 0: w, title = raw, "raw"
            else: w, ap = aug.make(m.rec_id, int(m.start)); title = "aug: " + "+".join(ap)
            for r_, sl in enumerate((slice(0, 3), slice(3, 6))):
                ax = axs[2 * j + r_, k]
                if k > 0: ax.plot(t, raw[:, sl], color="0.75", lw=0.8)
                ax.plot(t, w[:, sl], lw=1.0); ax.set_title(f"{cls} {'accel' if r_ == 0 else 'gyro'} | {title}", fontsize=6.5)
    for ax in axs[-1]: ax.set_xlabel("time (s)")
    fig.tight_layout(); fig.savefig(fdir / "04_aug_examples_per_class.png", dpi=140); plt.close(fig)


def fig_aug_each(cfg, X, meta, recs, fdir):
    tr = meta.index[meta.kept]; m = _pick(meta, "Struggle")
    cfg2 = {**cfg, "augment": {**cfg["augment"], "window_slice": {**cfg["augment"]["window_slice"], "enabled": True}}}
    aug = Augmenter(cfg2, recs, X[tr].reshape(-1, 6).std(0), seed=3)
    raw = recs[m.rec_id]["x"][m.start:m.start + 100]; t = np.arange(100) / 50
    names = ["jitter", "scaling", "rotation", "time_warp", "magnitude_warp", "time_shift", "window_slice"]
    fig, axs = plt.subplots(2, 4, figsize=(13, 5)); axs = axs.ravel()
    axs[0].plot(t, raw[:, 3:], lw=0.9); axs[0].set_title("raw gyro (Struggle)", fontsize=8)
    for a, nme in zip(axs[1:], names):
        w, _ = aug.make(m.rec_id, int(m.start), force=[nme])
        a.plot(t, raw[:, 3:], color="0.75", lw=0.8); a.plot(t, w[:, 3:], lw=0.9); a.set_title(f"{nme} only (gyro)", fontsize=8)
    fig.tight_layout(); fig.savefig(fdir / "05_aug_each_transform.png", dpi=140); plt.close(fig)


def fig_balance(bal, fdir):
    b = bal[bal.condition == "aug_x2"]
    if b.empty: return
    subs = sorted(b.test_subject.unique()); fig, axs = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
    for ax, cls in zip(axs, ["Struggle", "Forced", "Normal"]):
        d = b[b.cls == cls].set_index("test_subject").loc[subs]
        ax.bar(subs, d.before, color=COL[cls], label="original"); ax.bar(subs, d.added, bottom=d.before, color=COL[cls], alpha=0.35, label="augmented copies")
        ax.set_title(f"{cls}: training windows per fold (x = held-out threat subject)", fontsize=8); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fdir / "06_class_balance.png", dpi=140); plt.close(fig)


def fig_baseline(res, fdir):
    fold = res.groupby(["test_subject", "condition", "seed"]).macro_f1.mean().groupby(["test_subject", "condition"]).agg(["mean", "std"]).reset_index()
    conds = list(res.condition.unique()); subs = sorted(res.test_subject.unique()); w = 0.8 / len(conds)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for k, c in enumerate(conds):
        d = fold[fold.condition == c].set_index("test_subject").loc[subs]
        ax.bar(np.arange(len(subs)) + k * w, d["mean"], w, yerr=d["std"], capsize=2, label=c)
    ax.set_xticks(np.arange(len(subs)) + w * (len(conds) - 1) / 2); ax.set_xticklabels(subs); ax.set_ylabel("macro-F1 (held-out subject)")
    ax.set_ylim(0, 1); ax.axhline(0.5, color="k", ls=":", lw=0.8); ax.legend(fontsize=8); ax.set_title("Random forest, LOSO: with vs without augmentation (error bars = std over seeds)")
    fig.tight_layout(); fig.savefig(fdir / "07_baseline_macroF1.png", dpi=140); plt.close(fig)


def md_table(df, index=False):
    return df.to_markdown(index=index) if hasattr(df, "to_markdown") else df.to_string(index=index)


def main(cfg=None):
    cfg = cfg or load_config()
    out = Path(cfg["paths"]["output_dir"]); fdir = out / "figures"; fdir.mkdir(parents=True, exist_ok=True)
    qc = pd.read_csv(cfg["paths"]["qc_table"]); recs = load_recordings(cfg, qc); X, meta = make_windows(cfg, recs)
    fig_qc(qc, fdir); fig_event_profile(recs, cfg, fdir); fig_window_counts(meta, fdir); fig_aug_examples(cfg, X, meta, recs, fdir); fig_aug_each(cfg, X, meta, recs, fdir)
    res_p, bal_p = out / "baseline_results.csv", out / "balance_report.csv"
    have = res_p.exists() and bal_p.exists()
    if have:
        res, bal = pd.read_csv(res_p), pd.read_csv(bal_p); fig_balance(bal, fdir); fig_baseline(res, fdir)
    L = ["# SheAlert motion data: preprocessing, windowing, augmentation report\n"]
    L += ["## 1. Preprocessing / QC\n", f"{len(qc)} recordings resampled to {cfg['preprocess']['target_hz']} Hz (linear interpolation; streams above "
          f"{cfg['preprocess']['antialias_ratio']}x target first low-passed at {cfg['preprocess']['antialias_cutoff_hz']} Hz, zero-phase, to avoid aliasing).\n",
          "Flagged recordings (native rate off 50 Hz by >10%):\n", md_table(qc.loc[qc.flagged, ["rec_id", "acc_hz_before", "gyr_hz_before", "dur_after", "nan_before", "nan_after"]]), "\n",
          f"NaNs before/after: {int(qc.nan_before.sum())}/{int(qc.nan_after.sum())}; duplicate or out-of-order timestamps repaired: {int(qc.non_monotonic_ts.sum())} (S05/S06 files).\n",
          "![qc](figures/01_qc_rates.png)\n"]
    L += ["## 2. Windowing and calm-segment rule\n", f"Rule: keep a window only if >= {cfg['windowing']['min_event_fraction']:.0%} of its samples lie in the nominal event segment "
          f"[{cfg['windowing']['calm_start_s']} s, T-{cfg['windowing']['calm_end_s']} s]; others are dropped.\n",
          f"Generated {len(meta)} windows, kept {int(meta.kept.sum())}, dropped {int((~meta.kept).sum())} ({100 * (~meta.kept).mean():.1f}%): {meta[~meta.kept].drop_reason.value_counts().to_dict()}. 'cap' = per-recording cap (max_windows_per_recording) that stops the 294 s multi-activity Normal session from dominating.\n",
          md_table(threshold_sweep(cfg, recs)), "\n", "Kept windows per subject x class:\n",
          md_table(meta[meta.kept].pivot_table(index="subject_id", columns="label_name", values="rec_id", aggfunc="count", margins=True).reset_index()), "\n", "Normal windows by source (recorded Normal vs relabelled pure-calm windows of Struggle/Forced recordings):\n", md_table(meta[meta.kept & (meta.label_name == "Normal")].pivot_table(index="subject_id", columns="source", values="rec_id", aggfunc="count", margins=True).reset_index()), "\n",
          "![timing](figures/02_event_profile.png)\n", "![counts](figures/03_window_counts.png)\n"]
    L += ["## 3. Augmentation examples\n", "![aug](figures/04_aug_examples_per_class.png)\n", "![each](figures/05_aug_each_transform.png)\n"]
    if have:
        s, fold = summarise(res)
        L += ["## 4. Class balance before/after augmentation (training side of each LOSO fold, seed 0)\n",
              md_table(bal[bal.condition != "none"].groupby(["condition", "cls"])[["before", "added", "after", "shortfall"]].mean().round(1).reset_index()), "\n",
              "![balance](figures/06_class_balance.png)\n",
              "## 5. Baseline: random forest, paired leave-one-subject-out\n",
              "Each fold holds out one threat subject (S01-S06) and one Normal subject (same person if they have Normal data, else a Normal-only person). "
              "Neither is ever in training. `macroF1_3class` = Struggle/Forced/Normal; `binary_macro_f1`, `threat_recall`, `normal_recall` = Normal vs (Struggle or Forced).\n",
              md_table(res.groupby(["test_subject", "normal_test_subject"]).size().reset_index()[["test_subject", "normal_test_subject"]].rename(columns={"test_subject": "held-out threat subject", "normal_test_subject": "held-out Normal subject"})), "\n",
              md_table(s.reset_index()), "\n", "3-class macro-F1 per fold (mean over seeds):\n", md_table(fold.reset_index()), "\n",
              "![baseline](figures/07_baseline_macroF1.png)\n"]
    (out / "report.md").write_text("\n".join(L))
    print(f"Report written to {out / 'report.md'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None)
    main(load_config(ap.parse_args().config))
