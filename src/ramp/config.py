"""Load a run configuration."""

from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    with open(path) as handle:
        config = yaml.safe_load(handle)
    root = Path(path).resolve().parent.parent
    data_dir = Path(config["data"]["dir"])
    if not data_dir.is_absolute():
        config["data"]["dir"] = str(root / data_dir)
    return config
