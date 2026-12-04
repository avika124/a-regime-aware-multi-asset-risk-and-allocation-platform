"""Value at Risk and expected shortfall, with backtests of both.

For a daily loss, the 99% Value at Risk (VaR) is the loss that should be
exceeded on only 1 day in 100. Expected shortfall (ES) at 97.5% is the average
loss on the worst 2.5% of days. Banks report both: VaR is the older standard
and ES at 97.5% is what current market risk rules use.

A risk number is a forecast, so it can be checked. Each model here forecasts
tomorrow's VaR and ES from data up to today. The backtests then ask whether
losses went past the VaR as often as promised, whether those days bunched
together, and whether losses on the bad days matched the ES.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats


def _window_tail(values: np.ndarray, window: int, levels: tuple[float, float]) -> np.ndarray:
    """Quantile at the first level, and quantile and tail mean at the second.

    Row ``i`` uses ``values[i : i + window]``.
    """
    view = np.sort(sliding_window_view(values, window), axis=1)
    out = np.empty((len(view), 3))
    out[:, 0] = np.quantile(view, levels[0], axis=1, method="higher")
    cut = np.quantile(view, levels[1], axis=1, method="higher")
    out[:, 1] = cut
    tail = np.where(view >= cut[:, None], view, np.nan)
    out[:, 2] = np.nanmean(tail, axis=1)
    return out


def _frame(index, var_99, var_975, es_975) -> pd.DataFrame:
    return pd.DataFrame({"var_99": var_99, "var_975": var_975, "es_975": es_975}, index=index).dropna()


def forecasts(returns: pd.Series, window: int = 500, decay: float = 0.94, dof: float = 5.0) -> dict[str, pd.DataFrame]:
    """One-day-ahead risk forecasts from four models.

    Every row is dated on the day it forecasts and uses returns up to the day
    before. Losses are positive numbers.

    Historical simulation    the empirical tail of the last ``window`` losses
    Normal                   a normal distribution with EWMA volatility
    Student-t                a t distribution with EWMA volatility
    Filtered historical      the empirical tail of past losses divided by
                             their volatility forecast, scaled by today's
                             volatility forecast
    """
    loss = -returns
    levels = (0.99, 0.975)
    # Volatility forecast for each day, from squared returns up to the day before.
    sigma = np.sqrt(returns.pow(2).ewm(alpha=1.0 - decay, adjust=False).mean()).shift(1)
    sigma.iloc[: min(60, len(sigma))] = np.nan
    out: dict[str, pd.DataFrame] = {}

    tail = _window_tail(loss.to_numpy(), window, levels)[:-1]
    index = loss.index[window:]
    out["Historical simulation"] = _frame(index, tail[:, 0], tail[:, 1], tail[:, 2])

    z99, z975 = stats.norm.ppf(levels)
    out["Normal"] = _frame(sigma.index, z99 * sigma, z975 * sigma, sigma * stats.norm.pdf(z975) / (1 - levels[1]))

    unit = np.sqrt((dof - 2.0) / dof)  # rescales a t variable to unit variance
    t99, t975 = stats.t.ppf(levels, dof)
    t_es = stats.t.pdf(t975, dof) / (1 - levels[1]) * (dof + t975**2) / (dof - 1.0)
    out["Student-t"] = _frame(sigma.index, unit * t99 * sigma, unit * t975 * sigma, unit * t_es * sigma)

    scaled = (loss / sigma).dropna()
    tail = _window_tail(scaled.to_numpy(), window, levels)[:-1]
    index = scaled.index[window:]
    today = sigma.reindex(index).to_numpy()
    out["Filtered historical"] = _frame(index, tail[:, 0] * today, tail[:, 1] * today, tail[:, 2] * today)
    return out


def kupiec(hits: np.ndarray, level: float) -> dict:
    """Did losses exceed the VaR as often as promised?

    A likelihood ratio test of the observed exception rate against the
    promised one. A small p-value means the VaR is too low or too high.
    """
    n, x = len(hits), int(hits.sum())
    p = 1.0 - level
    rate = x / n

    def log_lik(q: float) -> float:
        if q <= 0.0 or q >= 1.0:
            return 0.0 if x in (0, n) else -np.inf
        return (n - x) * np.log(1.0 - q) + x * np.log(q)

    statistic = -2.0 * (log_lik(p) - log_lik(rate))
    return {"days": n, "exceptions": x, "expected": n * p, "statistic": statistic,
            "p_value": float(stats.chi2.sf(statistic, 1))}


def christoffersen(hits: np.ndarray) -> dict:
    """Do exceptions cluster?

    A correct VaR is exceeded independently from one day to the next. The
    test compares the chance of an exception after an exception with the
    chance after a quiet day. A small p-value means bad days bunch together,
    so the model reacts too slowly.
    """
    hits = np.asarray(hits, dtype=int)
    before, after = hits[:-1], hits[1:]
    n00 = int(((before == 0) & (after == 0)).sum())
    n01 = int(((before == 0) & (after == 1)).sum())
    n10 = int(((before == 1) & (after == 0)).sum())
    n11 = int(((before == 1) & (after == 1)).sum())

    def term(count: int, prob: float) -> float:
        return count * np.log(prob) if count > 0 else 0.0

    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    restricted = term(n00 + n10, 1 - pi) + term(n01 + n11, pi)
    free = term(n00, 1 - pi01) + term(n01, pi01) + term(n10, 1 - pi11) + term(n11, pi11)
    statistic = max(-2.0 * (restricted - free), 0.0)
    return {"after_quiet_day": pi01, "after_exception": pi11, "statistic": statistic,
            "p_value": float(stats.chi2.sf(statistic, 1))}


def shortfall_test(loss: np.ndarray, var: np.ndarray, es: np.ndarray) -> dict:
    """Were losses on the bad days as large as the ES said?

    On days when the loss went past the VaR, the loss divided by the ES
    should average one. The test is one-sided: a small p-value means losses
    on bad days were larger than forecast.
    """
    beyond = loss > var
    ratio = loss[beyond] / es[beyond]
    if len(ratio) < 2:
        return {"tail_days": int(len(ratio)), "loss_over_es": float("nan"), "p_value": float("nan")}
    statistic = (ratio.mean() - 1.0) / (ratio.std(ddof=1) / np.sqrt(len(ratio)))
    return {"tail_days": int(len(ratio)), "loss_over_es": float(ratio.mean()),
            "p_value": float(stats.t.sf(statistic, len(ratio) - 1))}


def backtest(returns: pd.Series, models: dict[str, pd.DataFrame], start=None, end=None) -> pd.DataFrame:
    """Score every model on the days all of them cover."""
    common = returns.loc[start:end].index
    for frame in models.values():
        common = common.intersection(frame.index)
    loss = -returns.loc[common].to_numpy()
    rows = []
    for name, frame in models.items():
        f = frame.loc[common]
        hits = loss > f["var_99"].to_numpy()
        coverage = kupiec(hits, 0.99)
        cluster = christoffersen(hits)
        joint = coverage["statistic"] + cluster["statistic"]
        tail = shortfall_test(loss, f["var_975"].to_numpy(), f["es_975"].to_numpy())
        rows.append(
            {
                "model": name,
                "days": coverage["days"],
                "exceptions": coverage["exceptions"],
                "expected": coverage["expected"],
                "coverage_p": coverage["p_value"],
                "clustering_p": cluster["p_value"],
                "joint_p": float(stats.chi2.sf(joint, 2)),
                "exception_rate_after_exception": cluster["after_exception"],
                "tail_days": tail["tail_days"],
                "loss_over_es": tail["loss_over_es"],
                "es_p": tail["p_value"],
                "average_var_99": float(f["var_99"].mean()),
            }
        )
    return pd.DataFrame(rows)
