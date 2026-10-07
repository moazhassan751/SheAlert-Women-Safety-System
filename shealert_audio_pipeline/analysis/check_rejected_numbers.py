import pandas as pd
from pathlib import Path

cur_rej = pd.read_csv("F:/SheAlert-Women-Safety-System/shealert_audio_pipeline/output/rejected_clips.csv")
bak_rej = pd.read_csv("F:/SheAlert-Women-Safety-System/shealert_audio_pipeline/output_backup_before_clip_change/rejected_clips.csv")

print(f"Current rejected total: {len(cur_rej)}")
print(f"Backup rejected total: {len(bak_rej)}")
print(f"Difference (Backup - Current) = {len(bak_rej) - len(cur_rej)}")

print("\n--- Current rejected by reason ---")
print(cur_rej["reason"].value_counts())

print("\n--- Backup rejected by reason ---")
print(bak_rej["reason"].value_counts())

print("\n--- Current rejected by source and reason ---")
print(pd.crosstab(cur_rej["source_dataset"], cur_rej["reason"]))

print("\n--- Backup rejected by source and reason ---")
print(pd.crosstab(bak_rej["source_dataset"], bak_rej["reason"]))

# Search for 688, 1307, 323, 62
print("\n--- Checking specific numbers ---")
for df_name, df in [("Current", cur_rej), ("Backup", bak_rej)]:
    for col in ["reason", "source_dataset"]:
        vc = df[col].value_counts()
        for k, v in vc.items():
            if v in [688, 1307, 323, 62]:
                print(f"MATCH in {df_name} {col}: {k} = {v}")
