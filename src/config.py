"""Project settings from config.yaml and the output folders every task writes to."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

with (ROOT / "config.yaml").open(encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

RANDOM_STATE = CONFIG["random_state"]
PATHS = CONFIG["paths"]
CLASSIFICATION_DATA = ROOT / PATHS["classification_data"]


def _folder(base, *parts):
    folder = ROOT / PATHS[base]
    for part in parts:
        folder = folder / part
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def artifacts_dir(*parts):
    """artifacts/<task>/<model>: fitted pipelines."""
    return _folder("artifacts", *parts)


def tables_dir(*parts):
    """outputs/tables/<task>/<model>: result tables and configurations."""
    return _folder("tables", *parts)


def figures_dir(*parts):
    """outputs/figures/<task>/<model>: plots."""
    return _folder("figures", *parts)
