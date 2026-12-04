"""Covariance forecasts for the asset universe.

Both estimators return one matrix per day, each built from returns up to and
including that day. Daily means are taken as zero, the usual choice at this
frequency: the mean is tiny next to the standard deviation and estimating it
only adds noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from ramp.regime.walkforward import RegimeSignal


def _outer(returns: np.ndarray) -> np.ndarray:
    return returns[:, :, None] * returns[:, None, :]


def ewma_covariance(returns: pd.DataFrame, decay: float = 0.97, warmup: int = 126) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Exponentially weighted covariance. Recent days count most.

    The weights are renormalised so early estimates are not biased toward
    zero. The first ``warmup`` days are dropped.
    """
    outer = _outer(returns.to_numpy())
    raw = lfilter([1.0 - decay], [1.0, -decay], outer, axis=0)
    weight = 1.0 - decay ** np.arange(1, len(outer) + 1)
    cov = raw / weight[:, None, None]
    return returns.index[warmup:], cov[warmup:]


def regime_covariance(
    returns: pd.DataFrame, signal: RegimeSignal, prior_days: float = 252.0, warmup: int = 126
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Covariance forecast that depends on the regime.

    Each regime gets its own covariance: the average of past daily outer
    products, weighted by how likely that regime was on each day. The
    forecast is the mix of the regime covariances under the projected regime
    probabilities.

    Early on a regime may have been seen for only a few days. Its estimate is
    then pulled toward a prior: the all-days covariance, scaled by how
    volatile the regime model says that regime is. ``prior_days`` is how many
    days of data the prior is worth.
    """
    index = returns.index.intersection(signal.filtered.index)
    r = returns.loc[index].to_numpy()
    prob = signal.filtered.loc[index].to_numpy()
    projected = signal.projected.loc[index].to_numpy()
    state_var = signal.state_vol.loc[index].to_numpy() ** 2

    outer = _outer(r)
    days = np.arange(1, len(r) + 1)[:, None, None]
    overall = outer.cumsum(axis=0) / days
    seen = prob.cumsum(axis=0)
    # Each regime's variance relative to the average variance seen so far.
    average_var = (seen / seen.sum(axis=1, keepdims=True) * state_var).sum(axis=1, keepdims=True)
    scale = state_var / average_var

    forecast = np.zeros_like(outer)
    for k in range(prob.shape[1]):
        weighted = (prob[:, k, None, None] * outer).cumsum(axis=0)
        prior = prior_days * scale[:, k, None, None] * overall
        regime_cov = (weighted + prior) / (seen[:, k, None, None] + prior_days)
        forecast += projected[:, k, None, None] * regime_cov
    return index[warmup:], forecast[warmup:]
