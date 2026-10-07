"""SheAlert Matched False-Alarm Rate & Threshold Analysis Engine.

Performs a scientifically rigorous comparison between:
A. Frozen Baseline YAMNet model
B. Step 1B Fine-Tuned YAMNet model

Evaluated on the exact same 4,442 held-out validation clips of Fold 2.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    f1_score,
    recall_score,
    precision_score,
    classification_report,
)

PIPELINE_ROOT = Path("f:/SheAlert-Women-Safety-System/shealert_audio_pipeline")
eval_npz = PIPELINE_ROOT / "stage1_verification/e2e_anchor_fold2/matched_far_eval.npz"

data = np.load(eval_npz)
targets = data["targets"]  # 0: Distress, 1: Aggression, 2: Normal
sources = data["sources"]
base_probs = data["base_probs"]  # (4442, 3)
ft_probs = data["ft_probs"]      # (4442, 3)

print("=" * 80)
print(f"SHEALERT MATCHED FALSE-ALARM RATE & COMPARATIVE AUDIT (N = {len(targets)} CLIPS)")
print("=" * 80)

# Class counts
n_distress = int(np.sum(targets == 0))
n_aggression = int(np.sum(targets == 1))
n_normal = int(np.sum(targets == 2))
print(f"Class breakdown: Distress = {n_distress}, Aggression = {n_aggression}, Normal = {n_normal}")

# 1. Standard Argmax (Default Decision Rule)
b_preds = np.argmax(base_probs, axis=1)
ft_preds = np.argmax(ft_probs, axis=1)

def compute_argmax_metrics(preds, model_name):
    macro_f1 = f1_score(targets, preds, average="macro") * 100.0
    recalls = recall_score(targets, preds, average=None, labels=[0, 1, 2]) * 100.0
    precisions = precision_score(targets, preds, average=None, labels=[0, 1, 2]) * 100.0
    f1s = f1_score(targets, preds, average=None, labels=[0, 1, 2]) * 100.0
    cm = confusion_matrix(targets, preds, labels=[0, 1, 2])
    
    # Overall Normal FA
    norm_mask = (targets == 2)
    norm_fa = np.mean(preds[norm_mask] != 2) * 100.0
    
    # Speech Normal FA
    sp_norm_mask = (targets == 2) & np.isin(sources, ["urduspeech", "urduser", "realworld_urdu"])
    sp_norm_fa = np.mean(preds[sp_norm_mask] != 2) * 100.0 if np.sum(sp_norm_mask) > 0 else 0.0
    
    # Per-source recalls
    def src_rec(src, c):
        m = (sources == src) & (targets == c)
        return np.mean(preds[m] == c) * 100.0 if np.sum(m) > 0 else 0.0
        
    return {
        "model": model_name,
        "macro_f1": macro_f1,
        "distress_rec": recalls[0],
        "aggr_rec": recalls[1],
        "normal_rec": recalls[2],
        "distress_prec": precisions[0],
        "aggr_prec": precisions[1],
        "normal_prec": precisions[2],
        "distress_f1": f1s[0],
        "aggr_f1": f1s[1],
        "normal_f1": f1s[2],
        "normal_fa": norm_fa,
        "speech_normal_fa": sp_norm_fa,
        "cm": cm,
        "urduser_distress": src_rec("urduser", 0),
        "urduspeech_distress": src_rec("urduspeech", 0),
        "scream_distress": src_rec("audioset_scream", 0),
        "urduser_aggr": src_rec("urduser", 1),
        "urduspeech_aggr": src_rec("urduspeech", 1),
    }

m_base = compute_argmax_metrics(b_preds, "Baseline (Frozen)")
m_ft = compute_argmax_metrics(ft_preds, "Fine-Tuned (E2E)")

print("\n--- 1. ARGMAX METRICS COMPARISON ---")
metrics_table = [
    ("Macro F1 (%)", m_base["macro_f1"], m_ft["macro_f1"]),
    ("Distress Recall (%)", m_base["distress_rec"], m_ft["distress_rec"]),
    ("Aggression Recall (%)", m_base["aggr_rec"], m_ft["aggr_rec"]),
    ("Normal Recall (%)", m_base["normal_rec"], m_ft["normal_rec"]),
    ("Distress Precision (%)", m_base["distress_prec"], m_ft["distress_prec"]),
    ("Aggression Precision (%)", m_base["aggr_prec"], m_ft["aggr_prec"]),
    ("Normal Precision (%)", m_base["normal_prec"], m_ft["normal_prec"]),
    ("Normal False Alarm Rate (%)", m_base["normal_fa"], m_ft["normal_fa"]),
    ("Speech Normal FA Rate (%)", m_base["speech_normal_fa"], m_ft["speech_normal_fa"]),
    ("UrduSER Distress Recall (%)", m_base["urduser_distress"], m_ft["urduser_distress"]),
    ("UrduSpeech Distress Recall (%)", m_base["urduspeech_distress"], m_ft["urduspeech_distress"]),
    ("AudioSet Scream Recall (%)", m_base["scream_distress"], m_ft["scream_distress"]),
    ("UrduSER Aggression Recall (%)", m_base["urduser_aggr"], m_ft["urduser_aggr"]),
    ("UrduSpeech Aggression Recall (%)", m_base["urduspeech_aggr"], m_ft["urduspeech_aggr"]),
]

print(f"{'Metric':<35} | {'Baseline (Frozen)':<20} | {'Fine-Tuned':<20} | {'Delta':<10}")
print("-" * 90)
for label_str, b, ft in metrics_table:
    delta = ft - b
    sign = "+" if delta >= 0 else ""
    print(f"{label_str:<35} | {b:18.2f}% | {ft:18.2f}% | {sign}{delta:6.2f}%")

print("\nConfusion Matrix Baseline (rows: True [D, A, N], cols: Pred [D, A, N]):")
print(m_base["cm"])
print("\nConfusion Matrix Fine-Tuned (rows: True [D, A, N], cols: Pred [D, A, N]):")
print(m_ft["cm"])

# 2. Binary Threat ROC & PR Analysis (Threat = Distress or Aggression vs Normal)
# Binary ground truth: Threat (1) vs Normal (0)
binary_targets = (targets != 2).astype(int)  # 1 if Threat, 0 if Normal
b_threat_scores = base_probs[:, 0] + base_probs[:, 1]
ft_threat_scores = ft_probs[:, 0] + ft_probs[:, 1]

fpr_b, tpr_b, thresh_b = roc_curve(binary_targets, b_threat_scores)
fpr_ft, tpr_ft, thresh_ft = roc_curve(binary_targets, ft_threat_scores)
roc_auc_b = auc(fpr_b, tpr_b)
roc_auc_ft = auc(fpr_ft, tpr_ft)

prec_b, rec_b, _ = precision_recall_curve(binary_targets, b_threat_scores)
prec_ft, rec_ft, _ = precision_recall_curve(binary_targets, ft_threat_scores)
pr_auc_b = average_precision_score(binary_targets, b_threat_scores)
pr_auc_ft = average_precision_score(binary_targets, ft_threat_scores)

print("\n--- 2. BINARY THREAT DETECTION ROC & PR METRICS ---")
print(f"ROC-AUC: Baseline = {roc_auc_b:.4f} | Fine-Tuned = {roc_auc_ft:.4f} (Delta = {roc_auc_ft - roc_auc_b:+.4f})")
print(f"PR-AUC : Baseline = {pr_auc_b:.4f} | Fine-Tuned = {pr_auc_ft:.4f} (Delta = {pr_auc_ft - pr_auc_b:+.4f})")

# 3. Distress-Specific ROC & PR (Distress vs Normal only)
distress_normal_mask = (targets != 1)
dn_targets = (targets[distress_normal_mask] == 0).astype(int)  # 1 if Distress, 0 if Normal
b_d_scores = base_probs[distress_normal_mask, 0]
ft_d_scores = ft_probs[distress_normal_mask, 0]

d_fpr_b, d_tpr_b, d_th_b = roc_curve(dn_targets, b_d_scores)
d_fpr_ft, d_tpr_ft, d_th_ft = roc_curve(dn_targets, ft_d_scores)
d_roc_auc_b = auc(d_fpr_b, d_tpr_b)
d_roc_auc_ft = auc(d_fpr_ft, d_tpr_ft)
d_pr_auc_b = average_precision_score(dn_targets, b_d_scores)
d_pr_auc_ft = average_precision_score(dn_targets, ft_d_scores)

print(f"Distress-only ROC-AUC: Baseline = {d_roc_auc_b:.4f} | Fine-Tuned = {d_roc_auc_ft:.4f} (Delta = {d_roc_auc_ft - d_roc_auc_b:+.4f})")
print(f"Distress-only PR-AUC : Baseline = {d_pr_auc_b:.4f} | Fine-Tuned = {d_pr_auc_ft:.4f} (Delta = {d_pr_auc_ft - d_pr_auc_b:+.4f})")

# 4. MATCHED FALSE-ALARM RATE COMPARISON
# Operating points across fixed Speech Normal FAR levels
print("\n--- 3. MATCHED FALSE-ALARM RATE THRESHOLD SWEEP ---")
print("Evaluating Distress Recall when models are calibrated to EXACT SAME False-Alarm Rates:")

# We sweep the decision threshold on P(Distress) so that Normal False-Alarm Rate matches target FAR
target_fars = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 70.0]

def find_distress_recall_at_far(scores, is_normal, is_distress, target_far_pct):
    # Sort thresholds to find threshold giving <= target_far_pct
    thresholds = np.linspace(0.0, 1.0, 1001)
    best_t = 0.5
    best_rec = 0.0
    actual_far = 0.0
    for t in thresholds:
        predicted_pos = scores >= t
        cur_far = np.mean(predicted_pos[is_normal]) * 100.0
        if cur_far <= target_far_pct:
            best_t = t
            best_rec = np.mean(predicted_pos[is_distress]) * 100.0
            actual_far = cur_far
            break
    return actual_far, best_rec, best_t

is_norm = (targets == 2)
is_dist = (targets == 0)

sp_norm_mask = (targets == 2) & np.isin(sources, ["urduspeech", "urduser", "realworld_urdu"])

print(f"{'Target FAR':<12} | {'Base Distress Rec':<20} | {'FT Distress Rec':<20} | {'Base Thresh':<12} | {'FT Thresh':<12} | {'Winner':<10}")
print("-" * 95)
matched_records = []
for tfar in target_fars:
    far_b, rec_b, th_b = find_distress_recall_at_far(base_probs[:, 0], is_norm, is_dist, tfar)
    far_ft, rec_ft, th_ft = find_distress_recall_at_far(ft_probs[:, 0], is_norm, is_dist, tfar)
    winner = "Baseline" if rec_b > rec_ft else ("Fine-Tuned" if rec_ft > rec_b else "Tie")
    print(f"{tfar:5.1f}%       | {rec_b:18.2f}% | {rec_ft:18.2f}% | {th_b:10.4f}   | {th_ft:10.4f}   | {winner}")
    matched_records.append({
        "target_far_pct": tfar,
        "baseline_distress_recall": rec_b,
        "finetuned_distress_recall": rec_ft,
        "baseline_threshold": th_b,
        "finetuned_threshold": th_ft,
        "winner": winner,
    })

# Key comparison: Baseline at FT's default FAR, and FT at Baseline's default FAR
ft_actual_far = m_ft["normal_fa"]
far_b_at_ft_far, rec_b_at_ft_far, th_b_matched = find_distress_recall_at_far(base_probs[:, 0], is_norm, is_dist, ft_actual_far)

base_actual_far = m_base["normal_fa"]
far_ft_at_base_far, rec_ft_at_base_far, th_ft_matched = find_distress_recall_at_far(ft_probs[:, 0], is_norm, is_dist, base_actual_far)

print("\n--- 4. DIRECT OPERATING POINT MATCHING ---")
print(f"Fine-Tuned Default Normal FAR is {ft_actual_far:.2f}%.")
print(f"  At that SAME FAR ({far_b_at_ft_far:.2f}%), Baseline Distress Recall is: {rec_b_at_ft_far:.2f}% (vs FT {m_ft['distress_rec']:.2f}%) -> Delta: {m_ft['distress_rec'] - rec_b_at_ft_far:+.2f}%")

print(f"\nBaseline Default Normal FAR is {base_actual_far:.2f}%.")
print(f"  At that SAME FAR ({far_ft_at_base_far:.2f}%), Fine-Tuned Distress Recall is: {rec_ft_at_base_far:.2f}% (vs Baseline {m_base['distress_rec']:.2f}%) -> Delta: {rec_ft_at_base_far - m_base['distress_rec']:+.2f}%")

# Save matched FAR CSV
pd.DataFrame(matched_records).to_csv(PIPELINE_ROOT / "output/matched_far_sweep.csv", index=False)
print("\nSaved matched_far_sweep.csv")
