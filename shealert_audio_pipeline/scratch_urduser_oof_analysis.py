import pandas as pd
from pathlib import Path
from sklearn.metrics import recall_score, f1_score, confusion_matrix

PIPELINE_ROOT = Path("f:/SheAlert-Women-Safety-System/shealert_audio_pipeline")
oof_df = pd.read_csv(PIPELINE_ROOT / "stage1_verification/oof_probs.csv")

print(f"Total OOF rows: {len(oof_df)}")
print("Sources in OOF:", oof_df["source_dataset"].value_counts())

# Filter UrduSER
urduser_oof = oof_df[oof_df["source_dataset"] == "urduser"].copy()
print(f"\nTotal UrduSER in oof_probs.csv: {len(urduser_oof)}")

def get_actor(row):
    stem = Path(row["filepath"]).stem
    parts = stem.split("_")
    return int(parts[0]) if parts[0].isdigit() else -1

urduser_oof["actor"] = urduser_oof.apply(get_actor, axis=1)

print("\n--- Baseline OOF UrduSER Performance Overall ---")
overall_cm = confusion_matrix(urduser_oof["label"], urduser_oof["predicted"], labels=["Distress", "Aggression", "Normal"])
print("Confusion Matrix (rows: true, cols: pred [Distress, Aggression, Normal]):")
print(overall_cm)
for label in ["Distress", "Aggression", "Normal"]:
    sub = urduser_oof[urduser_oof["label"] == label]
    rec = (sub["predicted"] == label).mean() * 100.0
    print(f"  {label} Recall: {rec:.2f}% ({sum(sub['predicted'] == label)}/{len(sub)})")

print("\n--- Baseline OOF UrduSER Performance Per Fold ---")
for fold in sorted(urduser_oof["fold"].unique()):
    f_sub = urduser_oof[urduser_oof["fold"] == fold]
    actors = f_sub["actor"].unique().tolist()
    d_sub = f_sub[f_sub["label"] == "Distress"]
    a_sub = f_sub[f_sub["label"] == "Aggression"]
    n_sub = f_sub[f_sub["label"] == "Normal"]
    d_rec = (d_sub["predicted"] == "Distress").mean() * 100.0 if len(d_sub) > 0 else 0
    a_rec = (a_sub["predicted"] == "Aggression").mean() * 100.0 if len(a_sub) > 0 else 0
    n_rec = (n_sub["predicted"] == "Normal").mean() * 100.0 if len(n_sub) > 0 else 0
    print(f"Fold {fold} (Actors {actors}, Total {len(f_sub)}): Distress Rec={d_rec:.1f}% ({sum(d_sub['predicted']=='Distress')}/{len(d_sub)}), Aggr Rec={a_rec:.1f}% ({sum(a_sub['predicted']=='Aggression')}/{len(a_sub)}), Normal Rec={n_rec:.1f}% ({sum(n_sub['predicted']=='Normal')}/{len(n_sub)})")

print("\n--- Baseline OOF UrduSER Performance Per Actor ---")
for actor in sorted(urduser_oof["actor"].unique()):
    a_sub = urduser_oof[urduser_oof["actor"] == actor]
    fold = a_sub["fold"].iloc[0]
    d_sub = a_sub[a_sub["label"] == "Distress"]
    aggr_sub = a_sub[a_sub["label"] == "Aggression"]
    n_sub = a_sub[a_sub["label"] == "Normal"]
    d_rec = (d_sub["predicted"] == "Distress").mean() * 100.0
    aggr_rec = (aggr_sub["predicted"] == "Aggression").mean() * 100.0
    n_rec = (n_sub["predicted"] == "Normal").mean() * 100.0
    print(f"Actor {actor:2d} (Fold {fold}): Distress Rec={d_rec:.1f}% ({sum(d_sub['predicted']=='Distress')}/{len(d_sub)}), Aggr Rec={aggr_rec:.1f}% ({sum(aggr_sub['predicted']=='Aggression')}/{len(aggr_sub)}), Normal Rec={n_rec:.1f}% ({sum(n_sub['predicted']=='Normal')}/{len(n_sub)})")
