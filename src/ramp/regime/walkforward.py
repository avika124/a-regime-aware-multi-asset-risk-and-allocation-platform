"""Walk-forward regime estimates.

The model is refitted on a schedule, each time on data strictly before the
refit date. Between refits the newest parameters filter each new day. So the
regime probability for day ``t`` depends only on data up to day ``t``, both
through the parameters and through the filter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ramp.regime import hmm


@dataclass(frozen=True)
class RegimeSignal:
    """Everything a strategy may read from the regime model.

    filtered    P(regime on day t | data to t). Regime 0 is the calmest.
    projected   P(regime ``horizon`` sessions after t | data to t)
    state_vol   daily volatility of each regime under the parameters in force
    params      one row per refit
    """

    filtered: pd.DataFrame
    projected: pd.DataFrame
    state_vol: pd.DataFrame
    params: pd.DataFrame

    @property
    def n_states(self) -> int:
        return self.filtered.shape[1]

    def forecast_vol(self) -> pd.Series:
        """Daily volatility forecast for the projected day."""
        variance = (self.projected * self.state_vol**2).sum(axis=1)
        return np.sqrt(variance).rename("hmm_vol")


def refit_dates(index: pd.DatetimeIndex, first: str | pd.Timestamp, months: int = 12) -> pd.DatetimeIndex:
    """First session of every ``months``-th month, starting at ``first``."""
    index = index[index >= pd.Timestamp(first)]
    if len(index) == 0:
        return index
    month_number = index.year * 12 + index.month
    is_first = np.r_[True, month_number[1:] != month_number[:-1]]
    on_schedule = (month_number - month_number[0]) % months == 0
    return index[is_first & on_schedule]


def walk_forward(
    features: pd.Series | pd.DataFrame,
    first_refit: str | pd.Timestamp,
    refit_months: int = 12,
    n_states: int = 2,
    horizon: int = 1,
    train_start: str | pd.Timestamp | None = None,
    emission: str = "gaussian",
) -> RegimeSignal:
    """Fit and filter on a schedule.

    ``features`` is one series or a table of several. With several, each is
    divided by its standard deviation over the training window before
    fitting, so no feature dominates because of its units. The first column
    is the one whose regime volatilities are reported, and regimes are
    ordered from calm to turbulent across all features together.
    """
    frame = features.to_frame() if isinstance(features, pd.Series) else features
    x = frame.loc[train_start:] if train_start is not None else frame
    several = x.shape[1] > 1
    dates = refit_dates(x.index, first_refit, refit_months)
    columns = [f"regime_{k}" for k in range(n_states)]
    filtered, projected, state_vol, rows = [], [], [], []
    for i, date in enumerate(dates):
        train = x[x.index < date]
        scale = train.std().to_numpy() if several else np.ones(1)
        result = hmm.fit(train.to_numpy() / scale, n_states, emission=emission)
        params = result.params
        stop = dates[i + 1] if i + 1 < len(dates) else None
        seen = x[x.index < stop] if stop is not None else x
        probs = hmm.filter_probs(seen.to_numpy() / scale, params)
        live = seen.index >= date
        index = seen.index[live]
        filtered.append(pd.DataFrame(probs[live], index=index, columns=columns))
        projected.append(
            pd.DataFrame(hmm.predict_probs(probs[live], params.trans, horizon), index=index, columns=columns)
        )
        vols = np.sqrt(params.covariances()[:, 0, 0]) * scale[0]
        state_vol.append(pd.DataFrame(np.tile(vols, (len(index), 1)), index=index, columns=columns))
        row = {"refit": date, "train_days": len(train), "iterations": result.iterations,
               "converged": result.converged, "log_likelihood": result.log_likelihood,
               "dof": params.dof if params.dof is not None else np.nan}
        for k in range(n_states):
            row[f"mean_{k}"] = params.means[k, 0] * scale[0]
            row[f"vol_{k}"] = vols[k]
            row[f"stay_{k}"] = params.trans[k, k]
        rows.append(row)
    if not rows:
        raise ValueError("no refit date falls inside the data")
    return RegimeSignal(
        filtered=pd.concat(filtered),
        projected=pd.concat(projected),
        state_vol=pd.concat(state_vol),
        params=pd.DataFrame(rows).set_index("refit"),
    )
