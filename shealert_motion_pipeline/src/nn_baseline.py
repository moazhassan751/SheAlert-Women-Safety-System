"""1D CNN and LSTM baselines on raw 100x6 windows, same paired LOSO folds as baseline.py, with/without augmentation.

Fixed epochs, no early stopping or selection on held-out subjects. Per-fold channel standardisation uses training
windows only. Augmented copies come only from training windows (balance.build_training_set).
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

from .balance import build_training_set
from .config import ROOT, load_config
from .splits import grouped_folds
from .windowing import load_recordings, make_windows


def build_model(kind, n_classes, seed):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    L = tf.keras.layers
    if kind == "cnn":
        m = tf.keras.Sequential([L.Input((100, 6)), L.Conv1D(32, 5, activation="relu", padding="same"), L.MaxPool1D(2),
                                 L.Conv1D(64, 5, activation="relu", padding="same"), L.GlobalAveragePooling1D(), L.Dropout(0.3), L.Dense(n_classes, activation="softmax")])
    else:
        m = tf.keras.Sequential([L.Input((100, 6)), L.LSTM(64), L.Dropout(0.3), L.Dense(n_classes, activation="softmax")])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    return m


def main(cfg=None):
    cfg = cfg or load_config(); nc = cfg["nn"]
    recs = load_recordings(cfg); X, meta = make_windows(cfg, recs)
    nid = cfg["classes"].index("Normal"); conds = [("none", 1.0)] + [(f"aug_x{m:g}", m) for m in nc["multipliers"]]
    rows = []
    for seed in range(nc["n_seeds"]):
        for fold, tr, te in grouped_folds(meta, cfg):
            held = set(fold["held_out"]); subj = fold["threat_subject"]; yte = meta.loc[te, "label"].to_numpy()
            src = meta.loc[te, "source"].to_numpy()
            for cname, mult in conds:
                Xtr, ytr, subjs, is_aug, _ = build_training_set(cfg, X, meta, recs, tr, seed=cfg["augment"]["seed"] + 1000 * seed + int(subj[1:]), multiplier=mult)
                assert held.isdisjoint(set(subjs))
                mu, sd = X[tr].reshape(-1, 6).mean(0), X[tr].reshape(-1, 6).std(0) + 1e-6          # training-originals statistics only
                Ztr, Zte = (Xtr - mu) / sd, (X[te] - mu) / sd
                cw = dict(enumerate(compute_class_weight("balanced", classes=np.unique(ytr), y=ytr))) if nc["class_weight"] == "balanced" else None
                for kind in nc["models"]:
                    m = build_model(kind, len(cfg["classes"]), seed)
                    m.fit(Ztr, ytr, epochs=nc["epochs"], batch_size=nc["batch_size"], class_weight=cw, verbose=0)
                    p = m.predict(Zte, verbose=0).argmax(1); tb, pb = yte != nid, p != nid
                    rows.append(dict(model=kind, seed=seed, test_subject=subj, normal_test_subject=fold["normal_subject"], condition=cname,
                                     macro_f1_3class=f1_score(yte, p, average="macro"), binary_macro_f1=f1_score(tb, pb, average="macro"),
                                     threat_recall=recall_score(tb, pb, pos_label=True), normal_recall=recall_score(tb, pb, pos_label=False), n_train=len(ytr), n_aug=int(is_aug.sum())))
                    print(f"seed {seed} fold {subj} {cname} {kind}: bin-F1 {rows[-1]['binary_macro_f1']:.2f} thr {rows[-1]['threat_recall']:.2f} norm {rows[-1]['normal_recall']:.2f}", flush=True)
            pd.DataFrame(rows).to_csv(ROOT / "outputs" / "nn_results.csv", index=False)
    d = pd.DataFrame(rows); pd.set_option("display.width", 200)
    print("\nMean over 6 folds:\n", d.groupby(["model", "condition"])[["macro_f1_3class", "binary_macro_f1", "threat_recall", "normal_recall"]].mean().round(3).to_string())
    print("\nPer fold binary macro-F1:\n", d.pivot_table(index="test_subject", columns=["model", "condition"], values="binary_macro_f1").round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None); main(load_config(ap.parse_args().config))
