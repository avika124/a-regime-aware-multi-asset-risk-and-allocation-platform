"""On-disk store for raw series, with a manifest that records what was fetched.

Raw files live under ``<root>/raw`` and are not committed. The manifest
(``<root>/manifest.json``) is committed. It lists the source, the date range,
the row count and a hash for every series behind a set of results.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ramp.data.sources import FETCHERS


class Store:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.raw = self.root / "raw"
        self.manifest_path = self.root / "manifest.json"

    def _path(self, name: str) -> Path:
        return self.raw / f"{name}.csv"

    def has(self, name: str) -> bool:
        return self._path(name).exists()

    def manifest(self) -> dict:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text())
        return {}

    def save(self, name: str, frame: pd.DataFrame, source: str, symbol: str) -> dict:
        """Write one series and record it in the manifest."""
        self.raw.mkdir(parents=True, exist_ok=True)
        frame = frame.sort_index()
        frame.index.name = "date"
        text = frame.to_csv(date_format="%Y-%m-%d", float_format="%.10g")
        self._path(name).write_text(text)
        entry = {
            "source": source,
            "symbol": symbol,
            "rows": int(len(frame)),
            "first": frame.index[0].strftime("%Y-%m-%d"),
            "last": frame.index[-1].strftime("%Y-%m-%d"),
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        manifest = self.manifest()
        manifest[name] = entry
        self.manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        return entry

    def load(self, name: str) -> pd.DataFrame:
        path = self._path(name)
        if not path.exists():
            raise FileNotFoundError(f"{name} is not in the store. Run scripts/fetch_data.py first.")
        return pd.read_csv(path, index_col="date", parse_dates=["date"])

    def fetch(self, name: str, source: str, symbol: str, end: str | None = None) -> dict:
        """Download one series, cut it at ``end`` and save it.

        Cutting at a fixed end date keeps results stable when the data is
        fetched again later, and drops any partial bar for the current day.
        """
        frame = FETCHERS[source](symbol)
        if end is not None:
            frame = frame.loc[:end]
        return self.save(name, frame, source, symbol)
