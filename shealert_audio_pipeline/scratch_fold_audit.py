import numpy as np
import pandas as pd
from pathlib import Path

PIPELINE_ROOT = Path("f:/SheAlert-Women-Safety-System/shealert_audio_pipeline")

splits_df = pd.read_csv(PIPELINE_ROOT / "output/splits.csv")
print("=== splits.csv Fold Counts ===")
print(splits_df["fold"].value_counts().sort_index())

print("\n=== Class Distribution by Fold in splits.csv ===")
print(pd.crosstab(splits_df["fold"], splits_df["label"], margins=True))

print("\n=== Source Distribution by Fold in splits.csv ===")
print(pd.crosstab(splits_df["fold"], splits_df["source_dataset"]))

print("\n=== cached_embeddings file counts ===")
for f in ["0", "1", "2", "3", "4", "ood"]:
    npz_path = PIPELINE_ROOT / f"output/cached_embeddings/fold_{f}.npz"
    if npz_path.exists():
        d = np.load(npz_path, allow_pickle=True)
        lbls = d["labels"]
        print(f"Fold {f}: {len(lbls)} clips, features shape: {d['mean_embeddings'].shape}, classes: D={np.sum(lbls==0)}, A={np.sum(lbls==1)}, N={np.sum(lbls==2)}")
