"""One table of every recording used by the pipeline (Struggle/Forced from metadata.csv, Normal from the manifest)."""
from pathlib import Path

import pandas as pd

from .config import ROOT
from .ingest_normal import OUT as NORMAL_MANIFEST
from .preprocess_paths import CLASS_DIR


def build_inventory(cfg):
    rows = []
    for r in pd.read_csv(cfg["paths"]["metadata"]).to_dict("records"):
        name = f"{r['subject_id']}_{r['class']}_{r['scenario']}_T{int(r['trial']):02d}"
        rows.append(dict(rec_id=name, subject_id=r["subject_id"], cls=r["class"], scenario=r["scenario"], trial=int(r["trial"]),
                         placement=r["placement"],
                         path=str(Path(cfg["paths"]["raw_root"]) / CLASS_DIR[r["class"]] / r["subject_id"] / (name + ".xlsx"))))
    held_aside = []
    if NORMAL_MANIFEST.exists():
        keep_pl = set(cfg["data"]["normal_placements"])
        for r in pd.read_csv(NORMAL_MANIFEST).fillna("").to_dict("records"):
            if not r["use"]:
                continue
            if r["placement"] not in keep_pl:
                held_aside.append(r["file"]); continue
            d = f"_{r['direction']}" if r["direction"] else ""
            name = f"{r['subject_id']}_Normal_{r['scenario']}{d}_T{int(r['trial']):02d}"
            rows.append(dict(rec_id=name, subject_id=r["subject_id"], cls="Normal", scenario=r["scenario"] + d, trial=int(r["trial"]),
                             placement=r["placement"], path=str(ROOT / r["path"])))
    return pd.DataFrame(rows), held_aside
