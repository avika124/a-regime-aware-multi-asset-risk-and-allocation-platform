"""GARCH(1,1) volatility, as a baseline for the regime model.

Tomorrow's variance is a weighted mix of three things: the long-run variance,
today's squared return, and today's variance.

    var[t+1] = omega + alpha * r[t]^2 + beta * var[t]

``alpha + beta`` is the persistence: how slowly a volatility shock fades.
The long-run variance is fixed at the sample variance (variance targeting),
which leaves two parameters to fit by maximum likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

from ramp.regime.walkforward import refit_dates


@dataclass(frozen=True)
class GarchParams:
    omega: float
    alpha: float
    beta: float
    long_run: float

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta


def next_variance(r: np.ndarray, params: GarchParams) -> np.ndarray:
    """Variance forecast for day ``t + 1`` made at each day ``t``."""
    drive = params.omega + params.alpha * r**2
    out, _ = lfilter([1.0], [1.0, -params.beta], drive, zi=[params.beta * params.long_run])
    return out


def _unpack(theta: np.ndarray, long_run: float) -> GarchParams:
    persistence = 0.9999 / (1.0 + np.exp(-theta[0]))
    share = 1.0 / (1.0 + np.exp(-theta[1]))
    alpha = persistence * share
    return GarchParams(long_run * (1.0 - persistence), alpha, persistence - alpha, long_run)


def _loss(theta: np.ndarray, r: np.ndarray, long_run: float) -> float:
    params = _unpack(theta, long_run)
    variance = np.r_[long_run, next_variance(r, params)[:-1]]
    return float(0.5 * np.mean(np.log(variance) + r**2 / variance))


def fit(returns) -> GarchParams:
    r = np.asarray(returns, dtype=float)
    r = r - r.mean()
    long_run = float(r.var())
    # Start near the textbook values: persistence 0.97, alpha share 0.08.
    start = np.array([np.log(0.97 / 0.0299), np.log(0.08 / 0.92)])
    best = minimize(_loss, start, args=(r, long_run), method="L-BFGS-B")
    return _unpack(best.x, long_run)


def ahead(variance_next: np.ndarray, params: GarchParams, horizon: int) -> np.ndarray:
    """Push a one-day forecast out to ``horizon`` days. It decays to the long run."""
    return params.long_run + params.persistence ** (horizon - 1) * (variance_next - params.long_run)


def walk_forward(
    returns: pd.Series,
    first_refit,
    refit_months: int = 12,
    horizon: int = 1,
    train_start=None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Variance forecasts for day ``t + horizon`` using data up to day ``t``.

    Refitted on the same schedule as the regime model, on past data only.
    """
    x = returns.loc[train_start:] if train_start is not None else returns
    dates = refit_dates(x.index, first_refit, refit_months)
    pieces, rows = [], []
    for i, date in enumerate(dates):
        train = x[x.index < date]
        params = fit(train.to_numpy())
        stop = dates[i + 1] if i + 1 < len(dates) else None
        seen = x[x.index < stop] if stop is not None else x
        centred = seen.to_numpy() - train.to_numpy().mean()
        forecast = ahead(next_variance(centred, params), params, horizon)
        live = seen.index >= date
        pieces.append(pd.Series(forecast[live], index=seen.index[live]))
        rows.append({"refit": date, "alpha": params.alpha, "beta": params.beta,
                     "long_run_vol": np.sqrt(params.long_run)})
    return pd.concat(pieces).rename("garch_variance"), pd.DataFrame(rows).set_index("refit")
