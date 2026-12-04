"""Confidence intervals by block bootstrap.

Daily returns are not independent: volatility clusters. Resampling single
days would break that up and give intervals that are too narrow. The circular
block bootstrap resamples runs of consecutive days instead, so each resampled
history keeps the short-range structure of the real one.

Every strategy is resampled with the same blocks. That keeps a comparison
between two strategies paired: both see the same resampled market.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ramp.analytics.metrics import sharpe
from ramp.data.panel import SESSIONS_PER_YEAR


def block_indices(n: int, block: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Row positions for ``reps`` resampled histories of length ``n``."""
    blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(reps, blocks))
    offsets = np.arange(block)
    index = (starts[:, :, None] + offsets[None, None, :]) % n
    return index.reshape(reps, -1)[:, :n].astype(np.int32)


def _sharpes(excess: np.ndarray, index: np.ndarray, chunk: int = 250) -> np.ndarray:
    out = np.empty(len(index))
    for start in range(0, len(index), chunk):
        sample = excess[index[start:start + chunk]]
        out[start:start + chunk] = sample.mean(axis=1) / sample.std(axis=1, ddof=1) * np.sqrt(SESSIONS_PER_YEAR)
    return out


def sharpe_intervals(
    excess: pd.DataFrame, block: int = 63, reps: int = 5000, seed: int = 0, level: float = 0.95
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sharpe ratio of every column with a percentile interval.

    Returns the interval table and the bootstrap draws, one column per
    strategy, all drawn with the same blocks.
    """
    rng = np.random.default_rng(seed)
    index = block_indices(len(excess), block, reps, rng)
    tail = (1.0 - level) / 2.0
    draws = pd.DataFrame({name: _sharpes(excess[name].to_numpy(), index) for name in excess.columns})
    table = pd.DataFrame(
        {
            "sharpe": {name: sharpe(excess[name]) for name in excess.columns},
            "low": draws.quantile(tail),
            "high": draws.quantile(1.0 - tail),
        }
    )
    return table, draws


def difference(excess: pd.DataFrame, draws: pd.DataFrame, a: str, b: str, level: float = 0.95) -> dict:
    """Sharpe of ``a`` minus Sharpe of ``b``, with a paired interval.

    ``p_value`` is two-sided: twice the share of resampled differences that
    fall on the other side of zero from the bulk.
    """
    gap = draws[a] - draws[b]
    tail = (1.0 - level) / 2.0
    share = float((gap <= 0).mean())
    return {
        "a": a,
        "b": b,
        "difference": sharpe(excess[a]) - sharpe(excess[b]),
        "low": float(gap.quantile(tail)),
        "high": float(gap.quantile(1.0 - tail)),
        "p_value": float(min(1.0, 2.0 * min(share, 1.0 - share))),
    }
