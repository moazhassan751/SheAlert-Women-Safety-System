import pandas as pd
from pathlib import Path
from collections import Counter

PIPELINE_ROOT = Path("f:/SheAlert-Women-Safety-System/shealert_audio_pipeline")
splits_df = pd.read_csv(PIPELINE_ROOT / "output/splits.csv")

# Filter urduser
urduser_df = splits_df[splits_df["source_dataset"] == "urduser"].copy()
print(f"Total UrduSER clips in splits.csv: {len(urduser_df)}")

# Parse actor
def get_actor(row):
    stem = Path(row["filepath"]).stem
    parts = stem.split("_")
    return int(parts[0]) if parts[0].isdigit() else -1

urduser_df["actor"] = urduser_df.apply(get_actor, axis=1)

print("\n--- UrduSER Actors, Fold Assignment, and Clip Counts ---")
actor_fold_summary = urduser_df.groupby(["actor", "fold", "group_id"]).agg(
    total=("label", "count"),
    distress=("label", lambda s: (s == "Distress").sum()),
    aggression=("label", lambda s: (s == "Aggression").sum()),
    normal=("label", lambda s: (s == "Normal").sum()),
).reset_index()
print(actor_fold_summary.to_string(index=False))

print("\n--- UrduSER per-fold summary ---")
fold_summary = urduser_df.groupby("fold").agg(
    total=("label", "count"),
    actors=("actor", lambda s: list(s.unique())),
    distress=("label", lambda s: (s == "Distress").sum()),
    aggression=("label", lambda s: (s == "Aggression").sum()),
    normal=("label", lambda s: (s == "Normal").sum()),
).reset_index()
print(fold_summary.to_string(index=False))

print("\n--- Total UrduSER per actor across dataset ---")
actor_summary = urduser_df.groupby("actor").agg(
    total=("label", "count"),
    distress=("label", lambda s: (s == "Distress").sum()),
    aggression=("label", lambda s: (s == "Aggression").sum()),
    normal=("label", lambda s: (s == "Normal").sum()),
).reset_index()
print(actor_summary.to_string(index=False))

# Check actor leakage across folds
actor_folds = urduser_df.groupby("actor")["fold"].unique()
print("\n--- Actor Folds (Check Leakage) ---")
for actor, f_list in actor_folds.items():
    print(f"Actor {actor}: folds {f_list}")
