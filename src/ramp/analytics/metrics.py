"""Performance numbers for a stream of daily returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ramp.backtest.engine import CASH, BacktestResult
from ramp.data.panel import SESSIONS_PER_YEAR


def growth(returns: pd.Series) -> pd.Series:
    """Value of one unit invested at the start."""
    return (1.0 + returns).cumprod()


def drawdown(returns: pd.Series) -> pd.Series:
    """Loss from the highest value reached so far. Zero or negative."""
    value = growth(returns)
    peak = np.maximum(value.cummax(), 1.0)
    return value / peak - 1.0


def sharpe(excess: np.ndarray | pd.Series) -> float:
    """Annualised mean over standard deviation of excess returns."""
    excess = np.asarray(excess, dtype=float)
    deviation = excess.std(ddof=1)
    return float(excess.mean() / deviation * np.sqrt(SESSIONS_PER_YEAR)) if deviation > 0 else float("nan")


def performance(returns: pd.Series, cash: pd.Series) -> dict:
    """Headline statistics. ``cash`` is the daily risk-free return."""
    cash = cash.reindex(returns.index)
    excess = returns - cash
    years = len(returns) / SESSIONS_PER_YEAR
    annual_return = float(growth(returns).iloc[-1] ** (1.0 / years) - 1.0)
    volatility = float(returns.std(ddof=1) * np.sqrt(SESSIONS_PER_YEAR))
    downside = np.sqrt((np.minimum(excess, 0.0) ** 2).mean() * SESSIONS_PER_YEAR)
    worst = float(drawdown(returns).min())
    monthly = (1.0 + returns).groupby([returns.index.year, returns.index.month]).prod() - 1.0
    return {
        "annual_return": annual_return,
        "volatility": volatility,
        "sharpe": sharpe(excess),
        "sortino": float(excess.mean() * SESSIONS_PER_YEAR / downside) if downside > 0 else float("nan"),
        "max_drawdown": worst,
        "calmar": annual_return / abs(worst) if worst < 0 else float("nan"),
        "worst_month": float(monthly.min()),
    }


def trading(result: BacktestResult) -> dict:
    """How much the strategy trades and what that costs."""
    years = len(result.returns) / SESSIONS_PER_YEAR
    return {
        "turnover_per_year": float(result.traded.sum() / years),
        "trades_per_year": float((result.traded > 0).sum() / years),
        "cost_per_year": float(result.costs.sum() / years),
        "average_invested": float(1.0 - result.weights[CASH].mean()),
    }


def summarise(result: BacktestResult, cash: pd.Series) -> dict:
    return {**performance(result.returns, cash), **trading(result)}


def episode_table(returns: dict[str, pd.Series], episodes: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Total return and worst drawdown of each strategy inside each window."""
    rows = []
    for episode, (start, end) in episodes.items():
        for name, series in returns.items():
            window = series.loc[start:end]
            rows.append(
                {
                    "episode": episode,
                    "start": start,
                    "end": end,
                    "strategy": name,
                    "total_return": float(growth(window).iloc[-1] - 1.0),
                    "max_drawdown": float(drawdown(window).min()),
                }
            )
    return pd.DataFrame(rows)
