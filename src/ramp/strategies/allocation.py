"""Allocation across the whole asset universe."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ramp.data.panel import SESSIONS_PER_YEAR, MarketData
from ramp.portfolio.covariance import ewma_covariance, regime_covariance
from ramp.portfolio.risk_parity import equal_risk_weights
from ramp.strategies.base import Strategy, month_starts
from ramp.strategies.regime import RegimeModel


class EwmaCovariance:
    """Covariance from an exponentially weighted window. Knows no regimes."""

    def __init__(self, decay: float = 0.97):
        self.decay = decay

    def forecast(self, data: MarketData):
        return ewma_covariance(data.returns.iloc[1:], self.decay)


class RegimeCovariance:
    """Covariance that switches with the regime model."""

    def __init__(self, model: RegimeModel, prior_days: float = 252.0):
        self.model = model
        self.prior_days = prior_days

    def forecast(self, data: MarketData):
        return regime_covariance(data.returns.iloc[1:], self.model.signal(data), self.prior_days)


class RiskParity(Strategy):
    """Equal risk contribution across all assets.

    Weights are set at the start of each month from that day's covariance
    forecast. With ``target_vol`` set, the whole portfolio is scaled every day
    so its forecast volatility meets the target, never above 100% invested.
    The covariance source is the only thing that differs between the plain
    and the regime-aware versions.
    """

    def __init__(self, covariance, name: str, target_vol: float | None = None,
                 band: float = 0.0, max_trade: float | None = None):
        self.covariance = covariance
        self.name = name
        self.target_vol = target_vol
        self.band = band
        self.max_trade = max_trade

    def targets(self, data: MarketData) -> pd.DataFrame:
        index, cov = self.covariance.forecast(data)
        position = pd.Series(np.arange(len(index)), index=index)
        rebalance = month_starts(data.calendar).intersection(index)
        if len(rebalance) == 0:
            return pd.DataFrame(columns=data.assets, dtype=float)
        weights = pd.DataFrame(
            [equal_risk_weights(cov[position[d]]) for d in rebalance], index=rebalance, columns=data.assets
        )
        if self.target_vol is None:
            return weights
        daily = weights.reindex(index, method="ffill").dropna()
        w = daily.to_numpy()
        matrices = cov[position[daily.index].to_numpy()]
        variance = np.einsum("ti,tij,tj->t", w, matrices, w)
        exposure = np.minimum(1.0, self.target_vol / np.sqrt(variance * SESSIONS_PER_YEAR))
        return daily.mul(exposure, axis=0)
