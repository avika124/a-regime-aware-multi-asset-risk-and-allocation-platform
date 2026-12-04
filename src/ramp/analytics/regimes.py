"""Does the regime model tell us anything about what happens next?"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ramp.data.panel import SESSIONS_PER_YEAR
from ramp.regime.walkforward import RegimeSignal


def labels(signal: RegimeSignal) -> pd.Series:
    """Most likely regime each day, from the filtered probabilities."""
    return pd.Series(signal.filtered.to_numpy().argmax(axis=1), index=signal.filtered.index, name="regime")


def persistence(signal: RegimeSignal, start=None, end=None) -> pd.DataFrame:
    """How long each regime lasts and how often it is in force."""
    regime = labels(signal).loc[start:end]
    spell = (regime != regime.shift()).cumsum()
    lengths = regime.groupby(spell).agg(["first", "size"])
    years = len(regime) / SESSIONS_PER_YEAR
    rows = []
    for k in range(signal.n_states):
        runs = lengths.loc[lengths["first"] == k, "size"]
        rows.append(
            {
                "regime": k,
                "share_of_days": float((regime == k).mean()),
                "spells_per_year": float(len(runs) / years),
                "median_spell_days": float(runs.median()) if len(runs) else float("nan"),
                "longest_spell_days": int(runs.max()) if len(runs) else 0,
            }
        )
    return pd.DataFrame(rows)


def conditional_returns(signal: RegimeSignal, returns: pd.DataFrame, start=None, end=None, ahead: int = 1) -> pd.DataFrame:
    """Asset returns ``ahead`` sessions after each regime reading.

    The regime is read at the close of day ``t`` and the return is the one on
    day ``t + ahead``, so the table shows what the reading foretold, not what
    it described.
    """
    regime = labels(signal).reindex(returns.index)
    later = returns.shift(-ahead)
    frame = later.loc[start:end]
    regime = regime.loc[start:end]
    rows = []
    for k in range(signal.n_states):
        chosen = frame[regime == k].dropna()
        for asset in returns.columns:
            series = chosen[asset]
            rows.append(
                {
                    "regime": k,
                    "asset": asset,
                    "days": int(len(series)),
                    "annual_mean": float(series.mean() * SESSIONS_PER_YEAR),
                    "annual_vol": float(series.std(ddof=1) * np.sqrt(SESSIONS_PER_YEAR)),
                    "mean_t_stat": float(series.mean() / series.std(ddof=1) * np.sqrt(len(series))),
                }
            )
    return pd.DataFrame(rows)


def volatility_forecasts(index_returns: pd.Series, signal: RegimeSignal, horizon: int, decay: float = 0.94) -> pd.DataFrame:
    """Competing daily variance forecasts, each made with data to day ``t``.

    Every forecast is for day ``t + horizon``. The target column holds the
    squared return on that day.
    """
    squared = index_returns.pow(2)
    frame = pd.DataFrame(
        {
            "HMM": signal.forecast_vol() ** 2,
            "EWMA": squared.ewm(alpha=1.0 - decay, adjust=False).mean(),
            "Rolling 21 days": squared.rolling(21).mean(),
            "Rolling 252 days": squared.rolling(252).mean(),
            "Long-run average": squared.expanding(min_periods=252).mean(),
        }
    )
    frame["target"] = squared.shift(-horizon)
    return frame.dropna()


def forecast_scores(forecasts: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Score each variance forecast against the squared return it aimed at.

    QLIKE is ``log(h) + r^2 / h`` averaged over days. It is the standard loss
    for variance forecasts because it still ranks them correctly when the
    target is as noisy as a single squared return. Lower is better. It is
    shown relative to the best forecast. The correlation is between the
    forecast volatility and the absolute return.
    """
    frame = forecasts.loc[start:end]
    target = frame["target"]
    rows = []
    for name in frame.columns.drop("target"):
        h = frame[name]
        rows.append(
            {
                "forecast": name,
                "qlike": float((np.log(h) + target / h).mean()),
                "rmse_vol_points": float(np.sqrt(((np.sqrt(h) - np.sqrt(target)) ** 2).mean() * SESSIONS_PER_YEAR) * 100),
                "correlation": float(np.corrcoef(np.sqrt(h), np.sqrt(target))[0, 1]),
                "mean_forecast_vol": float(np.sqrt(h.mean() * SESSIONS_PER_YEAR)),
            }
        )
    table = pd.DataFrame(rows)
    table["qlike_vs_best"] = table["qlike"] - table["qlike"].min()
    return table.sort_values("qlike").reset_index(drop=True)
