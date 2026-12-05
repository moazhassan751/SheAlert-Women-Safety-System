"""Steps 3+5: build the TRAINING set of one fold (originals + augmented copies) and report class balance.

Augmented copies are generated only from the fold's training windows. Test windows are never passed in.
Class balance: every class is topped up to ceil(majority_count * target_multiplier); minority classes therefore
receive the most copies. Sources are used round-robin (shuffled), and no window is used as source more than
`max_copies_per_window` times, so we never create thousands of near-copies of a few windows.
"""
import math

import numpy as np
import pandas as pd

from .augment import Augmenter


def build_training_set(cfg, X, meta, recs, train_idx, seed, multiplier=None):
    """Returns Xtr, ytr, subj_tr, is_aug, report_df. multiplier None/1.0 => no augmentation."""
    multiplier = cfg["balance"]["target_multiplier"] if multiplier is None else multiplier
    classes = cfg["classes"]
    cap = cfg["balance"]["max_copies_per_window"]
    ytr = meta.loc[train_idx, "label"].to_numpy()
    counts = {k: int((ytr == k).sum()) for k in range(len(classes))}
    ch_std = X[train_idx].reshape(-1, X.shape[2]).std(0)            # noise scale from training data only
    aug = Augmenter(cfg, recs, ch_std, seed)
    rng = np.random.default_rng(seed + 1)
    target = math.ceil(max(counts.values()) * multiplier)
    Xa, ya, sa, rows = [], [], [], []
    for k, name in enumerate(classes):
        src = train_idx[ytr == k]
        need = 0 if multiplier <= 1.0 else max(0, target - counts[k])
        need = min(need, cap * len(src))
        order = np.concatenate([rng.permutation(src) for _ in range(math.ceil(need / max(len(src), 1)) or 0)])[:need] if need else []
        for i in order:
            m = meta.loc[i]
            xw, _ = aug.make(m.rec_id, int(m.start))
            Xa.append(xw); ya.append(k); sa.append(m.subject_id)
        rows.append(dict(cls=name, before=counts[k], target=target if multiplier > 1 else counts[k], added=len(order),
                         after=counts[k] + len(order), shortfall=max(0, target - counts[k] - len(order)) if multiplier > 1 else 0,
                         max_copies_used=int(math.ceil(len(order) / max(len(src), 1))) if len(order) else 0))
    Xtr = np.concatenate([X[train_idx]] + ([np.stack(Xa)] if Xa else []))
    ytr_all = np.concatenate([ytr, np.array(ya, dtype=int)])
    subj = np.concatenate([meta.loc[train_idx, "subject_id"].to_numpy(), np.array(sa, dtype=object)])
    is_aug = np.concatenate([np.zeros(len(train_idx), bool), np.ones(len(ya), bool)])
    return Xtr, ytr_all, subj, is_aug, pd.DataFrame(rows)
