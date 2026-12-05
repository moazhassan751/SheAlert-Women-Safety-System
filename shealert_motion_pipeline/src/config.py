from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # make paths absolute, relative to project root
    for k, v in cfg["paths"].items():
        cfg["paths"][k] = str(ROOT / v)
    return cfg
