"""Point-in-time market data.

Every series carries a publication lag, counted in trading sessions. A value
observed on day ``d`` with lag ``k`` enters the panel ``k`` sessions after
``d``. So row ``t`` of the panel only holds what an investor could have known
at the close of day ``t``. Strategies read the panel and nothing else.

Market prices have lag 0, because the close is known at the close. FRED
publishes daily rates on the next business day, so they have lag 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from ramp.data import quality
from ramp.data.store import Store

SESSIONS_PER_YEAR = 252


def as_known(series: pd.Series, calendar: pd.DatetimeIndex, lag: int = 0, max_stale: int = 5) -> pd.Series:
    """The value of ``series`` as known at the close of each session.

    For session ``t`` this is the last observation dated at or before the
    session ``lag`` places earlier. A value is carried forward for at most
    ``max_stale`` sessions, then it becomes missing.
    """
    if lag < 0:
        raise ValueError("lag cannot be negative: that would read the future")
    observed = series.dropna()
    aligned = observed.reindex(calendar, method="ffill", limit=max_stale)
    return aligned.shift(lag)


@dataclass(frozen=True)
class MarketData:
    """Aligned daily data on one trading calendar.

    prices   total return price index for each asset
    returns  simple daily return for each asset
    cash     daily return on cash, set from the bill rate known the day before
    history  longer series used to fit models. Each keeps its own dates and
             holds, on a given date, only what was known at that close
    """

    prices: pd.DataFrame
    returns: pd.DataFrame
    cash: pd.Series
    history: dict[str, pd.Series] = field(default_factory=dict)

    @property
    def calendar(self) -> pd.DatetimeIndex:
        return self.prices.index

    @property
    def assets(self) -> list[str]:
        return list(self.prices.columns)

    def truncate(self, end) -> "MarketData":
        """The same data with everything after ``end`` removed.

        Used to test for look-ahead: a decision made on day ``t`` must come
        out the same whether or not later rows exist.
        """
        return replace(
            self,
            prices=self.prices.loc[:end],
            returns=self.returns.loc[:end],
            cash=self.cash.loc[:end],
            history={name: series.loc[:end] for name, series in self.history.items()},
        )


def cash_return(rate_percent: pd.Series) -> pd.Series:
    """Daily cash return from an annual rate in percent."""
    return (1.0 + rate_percent / 100.0) ** (1.0 / SESSIONS_PER_YEAR) - 1.0


def build(
    asset_prices: dict[str, pd.Series],
    cash_rate: pd.Series,
    history: dict[str, tuple[pd.Series, int]] | None = None,
    cash_lag: int = 1,
) -> MarketData:
    """Assemble a panel from raw series.

    The calendar is the set of sessions on which every asset has a price,
    starting from the first such day. ``history`` maps a name to a series and
    its publication lag in that series' own sessions.
    """
    prices = pd.DataFrame(asset_prices).dropna(how="any").sort_index()
    calendar = prices.index
    returns = prices.pct_change()
    rate = as_known(cash_rate, calendar, lag=cash_lag)
    cash = cash_return(rate).rename("CASH")
    if cash.iloc[1:].isna().any():
        raise ValueError("cash rate has gaps longer than the stale limit")
    cash = cash.fillna(0.0)
    known = {}
    for name, (series, lag) in (history or {}).items():
        if lag < 0:
            raise ValueError("lag cannot be negative: that would read the future")
        known[name] = series.dropna().shift(lag).dropna()
    return MarketData(prices=prices, returns=returns.fillna(0.0), cash=cash, history=known)


def load(config: dict) -> tuple[MarketData, pd.DataFrame, pd.DataFrame]:
    """Read the store, run the quality checks and build the panel.

    Returns the panel, the table of quality issues and a summary table.
    """
    data_cfg = config["data"]
    store = Store(data_cfg["dir"])
    end = pd.Timestamp(data_cfg["end"])

    raw_assets = {name: store.load(name)["adj_close"] for name in data_cfg["assets"]}
    reference = store.load(data_cfg["calendar"])["adj_close"].index

    issues: list[quality.Issue] = []
    rows = []
    for name, series in raw_assets.items():
        issues += quality.check_prices(name, series, calendar=reference)
        issues += quality.check_freshness(name, series.index, end)
        rows.append(quality.summary(name, series))

    cash_cfg = data_cfg["cash"]
    cash_rate = store.load(cash_cfg["name"])["value"]
    issues += quality.check_rate(cash_cfg["name"], cash_rate)
    issues += quality.check_freshness(cash_cfg["name"], cash_rate.dropna().index, end)
    rows.append(quality.summary(cash_cfg["name"], cash_rate))

    history = {}
    for name, spec in data_cfg.get("history", {}).items():
        if spec.get("kind", "price") == "rate":
            series = store.load(name)["value"]
            issues += quality.check_rate(name, series)
        else:
            series = store.load(name)[spec.get("column", "close")]
            issues += quality.check_prices(name, series, max_abs_return=spec.get("max_abs_return", 0.25))
        issues += quality.check_freshness(name, series.dropna().index, end)
        rows.append(quality.summary(name, series))
        history[name] = (series, spec.get("lag", 0))

    quality.raise_on_errors(issues)
    panel = build(raw_assets, cash_rate, history=history, cash_lag=cash_cfg.get("lag", 1))
    return panel, quality.report(issues), pd.DataFrame(rows)


def log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices).diff().dropna()
