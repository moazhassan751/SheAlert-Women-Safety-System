"""Small JSON/CSV experiment logger for Stage 1 improvement runs."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable


class ExperimentLogger:
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.output_dir / "stage1_improvement_results.jsonl"
        self.csv_path = self.output_dir / "stage1_improvement_results.csv"

    def log(self, experiment: str, config: Dict, seeds: Iterable[int], outcome: Dict) -> None:
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "experiment": experiment,
            "config": config,
            "seeds": list(seeds),
            "outcome": outcome,
        }
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

        fieldnames = ["timestamp_utc", "experiment", "seeds", "config", "outcome"]
        write_header = not self.csv_path.exists()
        with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow({
                "timestamp_utc": record["timestamp_utc"],
                "experiment": experiment,
                "seeds": json.dumps(record["seeds"]),
                "config": json.dumps(config, sort_keys=True),
                "outcome": json.dumps(outcome, sort_keys=True),
            })
