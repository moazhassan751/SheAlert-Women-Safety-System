"""Audit class-assignment evidence without destructively changing source annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import config


SOURCE_MAPPING = {
    "cremad": "CREMA-D FEA=Distress, ANG=Aggression; filename emotion code is the source annotation.",
    "ravdess": "RAVDESS 06=fearful=Distress, 05=angry=Aggression; audio-only speech and source filename emotion code.",
    "urduser": "UrduSER Fear=Distress, Angry=Aggression, Neutral=Normal; immediate emotion-folder annotation.",
    "urdu_dataset_master": "URDU-Dataset-master Angry=Aggression, Neutral=Normal; ambiguous distress/fear labels are absent.",
    "semour": "SEMOUR+ Fearful=Distress, Anger=Aggression, Neutral=Normal; immediate emotion-folder annotation.",
    "urduspeech": "Machine-transcript emotion description is mapped through the source manifest's sheAlert_class; conflicts and anxious-only labels remain ambiguous.",
    "audioset_scream": "All retained clips are derived from a screaming-audio source and mapped to Distress.",
    "esc50": "Environmental audio categories are mapped to Normal; these are background/ambient events, not normal conversational speech.",
    "urbansound8k": "Environmental audio categories are mapped to Normal; gun_shot is excluded.",
    "realworld_urdu": "RealWorld-Urdu Angry=Aggression and Neutral=Normal; held out from model selection and kept as independent OOD.",
}


def add_counts(frame: pd.DataFrame) -> dict:
    counts = frame["verification_status"].value_counts().to_dict()
    return {
        "rows": int(len(frame)),
        "by_status": counts,
        "by_source": {
            source: frame.loc[frame["source_dataset"] == source, "verification_status"].value_counts().to_dict()
            for source in sorted(frame["source_dataset"].unique())
        },
        "excluded_for_verified_eval": int(frame["exclude_for_verified_eval"].sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-csv", type=Path, default=Path("shealert_audio_pipeline/output/label_assignment_audit.csv"))
    parser.add_argument("--output-json", type=Path, default=Path("shealert_audio_pipeline/output/label_assignment_audit.json"))
    args = parser.parse_args()

    manifest = pd.read_csv(config.OUTPUT_TRAINING_MANIFEST)
    suspect_path = config.PIPELINE_ROOT / "label_check" / "suspect_rows.csv"
    multi_path = config.PIPELINE_ROOT / "label_check" / "multi_match_rows.csv"
    suspect = pd.read_csv(suspect_path) if suspect_path.exists() else pd.DataFrame()
    multi = pd.read_csv(multi_path) if multi_path.exists() else pd.DataFrame()

    suspect_names = set(suspect["clip_filename"].astype(str)) if "clip_filename" in suspect else set()
    multi_names = set(multi["clip_filename"].astype(str)) if "clip_filename" in multi else set()

    records = []
    for _, row in manifest.iterrows():
        source = str(row["source_dataset"])
        filename = Path(str(row["filepath"])).name
        original_label = str(row["label"])
        status = "metadata_verified"
        evidence = SOURCE_MAPPING.get(source, "Source mapping is not documented.")
        exclude = False

        if source == "urduspeech":
            reasons = []
            if filename in suspect_names:
                reasons.append("UrduSpeech suspect emotion-keyword or missing/conflicting description")
            if filename in multi_names:
                reasons.append("UrduSpeech emotion description matches multiple SheAlert classes")
            if reasons:
                status = "ambiguous_unverified"
                evidence = "; ".join(reasons)
                exclude = True
        elif source in {"esc50", "urbansound8k"}:
            status = "class_mapping_verified"
            evidence = SOURCE_MAPPING[source]
        elif source == "realworld_urdu":
            status = "ood_metadata_verified"
            evidence = SOURCE_MAPPING[source]

        records.append({
            "filepath": str(row["filepath"]),
            "source_dataset": source,
            "original_label": original_label,
            "final_label": original_label,
            "verification_status": status,
            "evidence": evidence,
            "exclude_for_verified_eval": exclude,
        })

    audit = pd.DataFrame(records).sort_values("filepath").reset_index(drop=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(args.output_csv, index=False)

    report = {
        "training_manifest_rows": int(len(manifest)),
        "source_mappings": SOURCE_MAPPING,
        "all_rows": add_counts(audit),
        "included_verified_rows": add_counts(audit[~audit["exclude_for_verified_eval"]]),
        "excluded_ambiguous_rows": add_counts(audit[audit["exclude_for_verified_eval"]]),
        "class_distribution_original": manifest["label"].value_counts().to_dict(),
        "class_distribution_included_verified": audit.loc[
            ~audit["exclude_for_verified_eval"], "final_label"
        ].value_counts().to_dict(),
        "limitation": "Metadata/folder verification does not prove every recording's semantic content; human listening is required for 100% semantic claim.",
    }

    splits_path = config.OUTPUT_SPLITS
    if splits_path.exists():
        splits = pd.read_csv(splits_path)
        excluded_paths = set(
            audit.loc[audit["exclude_for_verified_eval"], "filepath"].astype(str)
        )
        verified_splits = splits[
            ~splits["filepath"].astype(str).isin(excluded_paths)
        ].sort_values("filepath").reset_index(drop=True)
        verified_splits_path = config.OUTPUT_DIR / "verified_splits.csv"
        verified_splits.to_csv(verified_splits_path, index=False)
        report["verified_splits"] = str(verified_splits_path)
        report["verified_splits_rows"] = int(len(verified_splits))
        report["verified_splits_cv_rows"] = int(
            verified_splits["fold"].astype(str).isin([str(i) for i in range(5)]).sum()
        )
        report["verified_splits_ood_rows"] = int(
            (verified_splits["fold"].astype(str) == "ood").sum()
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved row audit to {args.output_csv}")
    print(f"Saved summary to {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
