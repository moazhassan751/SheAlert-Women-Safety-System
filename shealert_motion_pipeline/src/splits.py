"""Step 3: folds over KEPT windows. Splits are made on ORIGINAL windows only.

One fold per subject that has threat (Struggle/Forced) windows. Held out together:
  - ALL kept windows of that subject (threat windows + their relabelled calm-Normal windows), and
  - the RECORDED Normal windows of a paired Normal subject (the same person if they have recorded Normal data,
    otherwise a Normal-only person, round-robin).
All held-out people are removed from training, so nobody is in both train and test.
"""
import numpy as np


def grouped_folds(meta, cfg):
    kept = meta[meta.kept]
    threat_subj = sorted(kept[kept.label_name != "Normal"].subject_id.unique())
    normal_subj = sorted(kept[kept.source == "recorded"].subject_id.unique())
    normal_only = [s for s in normal_subj if s not in threat_subj]
    rr = 0
    for subj in threat_subj:
        if subj in normal_subj:
            n_test = subj
        elif normal_only:
            n_test = normal_only[rr % len(normal_only)]; rr += 1
        else:
            n_test = None
        test_mask = (kept.subject_id == subj) | ((kept.subject_id == n_test) & (kept.source == "recorded"))
        held = {subj} | ({n_test} if n_test else set())
        te = kept.index[test_mask].to_numpy()
        tr = kept.index[~kept.subject_id.isin(held)].to_numpy()
        assert set(meta.loc[tr, "subject_id"]).isdisjoint(held)
        yield dict(threat_subject=subj, normal_subject=n_test, held_out=sorted(held)), tr, te


def loso_folds(meta):
    """Plain LOSO (threat-only analyses). Yields (subject, train_idx, test_idx)."""
    kept = meta[meta.kept]
    for subj in sorted(kept.subject_id.unique()):
        yield subj, kept.index[kept.subject_id != subj].to_numpy(), kept.index[kept.subject_id == subj].to_numpy()
