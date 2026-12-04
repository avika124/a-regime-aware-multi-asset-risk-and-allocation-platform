"""Strategies driven by the regime model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ramp.data.panel import MarketData, log_returns
from ramp.regime.walkforward import RegimeSignal, walk_forward
from ramp.strategies.base import Strategy, normalise


class RegimeModel:
    """Walk-forward HMM on one history series, with a small cache.

    The cache key is the span of the series, so a truncated copy of the data
    gets its own fit. Nothing is shared between the full run and an audit run.
    """

    def __init__(self, series: str, first_refit: str, train_start: str | None = None,
                 states: int = 2, refit_months: int = 12, horizon: int = 2, emission: str = "gaussian"):
        self.series = series
        self.first_refit = first_refit
        self.train_start = train_start
        self.states = states
        self.refit_months = refit_months
        self.horizon = horizon
        self.emission = emission
        self._cache: dict[tuple, RegimeSignal] = {}

    def signal(self, data: MarketData) -> RegimeSignal:
        prices = data.history[self.series]
        key = (len(prices), prices.index[0], prices.index[-1])
        if key not in self._cache:
            self._cache[key] = walk_forward(
                log_returns(prices),
                first_refit=self.first_refit,
                refit_months=self.refit_months,
                n_states=self.states,
                horizon=self.horizon,
                train_start=self.train_start,
                emission=self.emission,
            )
        return self._cache[key]


def risk_scaling(signal: RegimeSignal) -> pd.Series:
    """Exposure that keeps risk level across regimes.

    In regime ``k`` the exposure is the calm regime's volatility over regime
    ``k``'s volatility: one in the calm regime, less in the others. The
    result is the average of those ratios under the projected regime
    probabilities. It has no free parameter.
    """
    ratio = signal.state_vol.iloc[:, [0]].to_numpy() / signal.state_vol.to_numpy()
    return pd.Series((signal.projected.to_numpy() * ratio).sum(axis=1), index=signal.projected.index)


class RegimeScale(Strategy):
    """Scale a fixed mix down when the model sees a turbulent regime.

    The same shape as ``VolTarget``: one fixed mix, an exposure between zero
    and one, the rest in cash. Only the source of the exposure differs.
    """

    def __init__(self, weights: dict[str, float], model: RegimeModel, band: float = 0.05,
                 name: str = "HMM regime"):
        self.weights = normalise(weights)
        self.model = model
        self.band = band
        self.name = name

    def exposure(self, data: MarketData) -> pd.Series:
        exposure = risk_scaling(self.model.signal(data))
        return exposure.reindex(data.calendar).dropna()

    def targets(self, data: MarketData) -> pd.DataFrame:
        exposure = self.exposure(data)
        return pd.DataFrame(np.outer(exposure, self.weights), index=exposure.index, columns=self.weights.index)
