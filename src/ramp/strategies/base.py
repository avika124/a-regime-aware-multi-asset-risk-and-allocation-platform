"""What every strategy has in common."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ramp.data.panel import MarketData


class Strategy:
    """Turns market data into target weights.

    ``targets`` returns one row per decision. A row dated ``t`` may use data
    up to the close of ``t`` and nothing later. Weights are fractions of the
    portfolio. Whatever they leave over is held in cash.

    ``band`` and ``max_trade`` are passed to the engine: a trade smaller than
    ``band`` of total weight is skipped, and one larger than ``max_trade`` is
    spread over several days.
    """

    name: str = "strategy"
    band: float = 0.0
    max_trade: float | None = None

    def targets(self, data: MarketData) -> pd.DataFrame:
        raise NotImplementedError


def month_starts(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The first session of each month.

    A session is known to be the first of its month as soon as it happens.
    The last session of a month is only known once the next one arrives, so
    month ends are not used as decision dates.
    """
    month = calendar.year * 12 + calendar.month
    first = np.r_[False, month[1:] != month[:-1]]
    return calendar[first]


def normalise(weights: dict[str, float]) -> pd.Series:
    series = pd.Series(weights, dtype=float)
    if (series < 0).any() or series.sum() > 1 + 1e-9:
        raise ValueError("weights must be non-negative and sum to at most one")
    return series
