"""Download every series named in the configuration into the local store."""

from __future__ import annotations

import argparse

from ramp.config import load_config
from ramp.data.store import Store


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    data = config["data"]
    store = Store(data["dir"])
    wanted = {**data["assets"], **data.get("history", {}), data["cash"]["name"]: data["cash"]}
    for name, spec in wanted.items():
        entry = store.fetch(name, spec["source"], spec["symbol"], end=data["end"])
        print(f"{name:6s} {entry['source']:6s} {entry['first']} to {entry['last']}  {entry['rows']:6d} rows")


if __name__ == "__main__":
    main()
