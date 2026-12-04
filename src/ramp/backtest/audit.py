"""Look-ahead audit.

A decision made on day ``t`` may only depend on data up to day ``t``. The
audit checks this directly. It cuts the data at a date, runs the strategy
again, and compares every decision up to the cut with the decision the
strategy made when it could see the full history. Any difference means the
strategy read data from after the decision date.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ramp.data.panel import MarketData


def lookahead_audit(strategy, data: MarketData, cuts, tolerance: float = 1e-10) -> pd.DataFrame:
    full = strategy.targets(data)
    rows = []
    for cut in pd.DatetimeIndex(cuts):
        expected = full.loc[:cut]
        actual = strategy.targets(data.truncate(cut))
        same_dates = expected.index.equals(actual.index)
        if same_dates and len(expected):
            aligned = actual.reindex(columns=expected.columns, fill_value=0.0)
            gap = float(np.abs(aligned.to_numpy() - expected.to_numpy()).max())
        else:
            gap = 0.0 if same_dates else np.inf
        rows.append(
            {
                "strategy": strategy.name,
                "cut": cut.date().isoformat(),
                "decisions": len(expected),
                "max_difference": gap,
                "passed": bool(same_dates and gap <= tolerance),
            }
        )
    return pd.DataFrame(rows)


def assert_no_lookahead(strategy, data: MarketData, cuts, tolerance: float = 1e-10) -> None:
    table = lookahead_audit(strategy, data, cuts, tolerance)
    failed = table[~table["passed"]]
    if len(failed):
        raise AssertionError(f"{strategy.name} reads future data:\n{failed.to_string(index=False)}")
