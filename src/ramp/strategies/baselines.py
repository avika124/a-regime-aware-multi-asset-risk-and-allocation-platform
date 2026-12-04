"""Baselines that use no regime model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ramp.data.panel import SESSIONS_PER_YEAR, MarketData
from ramp.strategies.base import Strategy, month_starts, normalise


class BuyAndHold(Strategy):
    """Buy once and never trade again."""

    def __init__(self, asset: str, name: str | None = None):
        self.asset = asset
        self.name = name or f"Buy and hold {asset}"

    def targets(self, data: MarketData) -> pd.DataFrame:
        return pd.DataFrame({self.asset: [1.0]}, index=data.calendar[:1])


class FixedMix(Strategy):
    """Hold fixed weights, rebalanced at the start of every month."""

    def __init__(self, weights: dict[str, float], name: str):
        self.weights = normalise(weights)
        self.name = name

    def targets(self, data: MarketData) -> pd.DataFrame:
        dates = data.calendar[:1].union(month_starts(data.calendar))
        rows = np.tile(self.weights.to_numpy(), (len(dates), 1))
        return pd.DataFrame(rows, index=dates, columns=self.weights.index)


class EqualWeight(Strategy):
    """The same weight in every asset, rebalanced monthly."""

    name = "Equal weight"

    def targets(self, data: MarketData) -> pd.DataFrame:
        dates = data.calendar[:1].union(month_starts(data.calendar))
        n = len(data.assets)
        return pd.DataFrame(1.0 / n, index=dates, columns=data.assets)


class InverseVol(Strategy):
    """Weights proportional to one over recent volatility, rebalanced monthly.

    This is risk parity without correlations: each asset gets the same
    stand-alone risk.
    """

    def __init__(self, lookback: int = 63, name: str = "Inverse volatility"):
        self.lookback = lookback
        self.name = name

    def targets(self, data: MarketData) -> pd.DataFrame:
        # Row 0 of the returns is a placeholder zero, so it is left out.
        vol = data.returns.iloc[1:].rolling(self.lookback).std()
        vol = vol.reindex(month_starts(data.calendar)).dropna(how="any")
        inverse = 1.0 / vol
        return inverse.div(inverse.sum(axis=1), axis=0)


class Trend(Strategy):
    """Hold an asset only while it trades above its moving average.

    Each asset has an equal slot. The slot is invested when the asset's total
    return price is above its average over ``lookback`` sessions and sits in
    cash otherwise. Checked monthly.
    """

    def __init__(self, lookback: int = 200, name: str = "Trend following"):
        self.lookback = lookback
        self.name = name

    def targets(self, data: MarketData) -> pd.DataFrame:
        average = data.prices.rolling(self.lookback).mean()
        above = (data.prices > average).where(average.notna())
        above = above.reindex(month_starts(data.calendar)).dropna(how="any")
        return above.astype(float) / len(data.assets)


def mix_returns(data: MarketData, weights: pd.Series) -> pd.Series:
    """Daily return of a mix held at fixed weights."""
    return data.returns[weights.index].iloc[1:] @ weights


def ewma_vol(returns: pd.Series, decay: float = 0.94, warmup: int = 60) -> pd.Series:
    """Annualised volatility from an exponentially weighted average of squares.

    ``decay`` is the weight kept from yesterday's estimate. 0.94 is the
    RiskMetrics value for daily data. The first ``warmup`` days are dropped.
    """
    variance = returns.pow(2).ewm(alpha=1.0 - decay, adjust=False).mean()
    return np.sqrt(variance * SESSIONS_PER_YEAR).iloc[warmup:]


class VolTarget(Strategy):
    """Scale a fixed mix so its forecast volatility meets a target.

    Exposure is ``target / forecast``, capped at one because the engine does
    not lever. The forecast is the EWMA volatility of the mix itself.
    Decided daily. The band keeps small changes from trading.
    """

    def __init__(self, weights: dict[str, float], target: float = 0.10, decay: float = 0.94,
                 band: float = 0.05, name: str = "Volatility target"):
        self.weights = normalise(weights)
        self.target = target
        self.decay = decay
        self.band = band
        self.name = name

    def exposure(self, data: MarketData) -> pd.Series:
        vol = ewma_vol(mix_returns(data, self.weights), self.decay)
        return (self.target / vol).clip(upper=1.0)

    def targets(self, data: MarketData) -> pd.DataFrame:
        exposure = self.exposure(data)
        return pd.DataFrame(np.outer(exposure, self.weights), index=exposure.index, columns=self.weights.index)
