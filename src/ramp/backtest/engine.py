"""Daily backtest engine.

A strategy hands the engine a table of target weights. Each row is a decision
made at the close of that day. The engine then

  1. waits ``lag`` sessions before trading, so a decision made at Monday's
     close with lag 1 is traded at Tuesday's close and first earns
     Wednesday's return,
  2. lets weights drift with prices between trades,
  3. skips a trade when the weight that would change hands is inside ``band``,
     and with ``max_trade`` set moves only part of the way when a trade
     would be larger than that,
  4. charges ``cost_bps`` on every unit of weight traded,
  5. pays the cash rate on whatever is not invested.

Weights must be non-negative and sum to at most one. There is no leverage
and no shorting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CASH = "CASH"


@dataclass(frozen=True)
class BacktestResult:
    returns: pd.Series      # daily return after costs
    gross: pd.Series        # daily return before costs
    weights: pd.DataFrame   # end-of-day weights after any trade, with CASH
    traded: pd.Series       # sum of absolute weight changes on each day
    costs: pd.Series        # share of portfolio value paid in costs each day

    def window(self, start=None, end=None) -> "BacktestResult":
        return BacktestResult(
            self.returns.loc[start:end],
            self.gross.loc[start:end],
            self.weights.loc[start:end],
            self.traded.loc[start:end],
            self.costs.loc[start:end],
        )


def validate_targets(targets: pd.DataFrame, returns: pd.DataFrame) -> None:
    if targets.empty:
        raise ValueError("no target weights")
    unknown = set(targets.columns) - set(returns.columns)
    if unknown:
        raise ValueError(f"targets name assets with no returns: {sorted(unknown)}")
    if not targets.index.isin(returns.index).all():
        raise ValueError("a decision date is not a trading session")
    if not targets.index.is_monotonic_increasing or targets.index.has_duplicates:
        raise ValueError("decision dates must be unique and in order")
    values = targets.to_numpy()
    if np.isnan(values).any():
        raise ValueError("targets contain missing values")
    if (values < -1e-12).any():
        raise ValueError("short positions are not supported")
    if (values.sum(axis=1) > 1 + 1e-9).any():
        raise ValueError("leverage is not supported: weights sum to more than one")


def run_backtest(
    targets: pd.DataFrame,
    returns: pd.DataFrame,
    cash: pd.Series,
    cost_bps: float = 5.0,
    lag: int = 1,
    band: float = 0.0,
    max_trade: float | None = None,
) -> BacktestResult:
    if lag < 0:
        raise ValueError("lag cannot be negative: that would trade on the future")
    validate_targets(targets, returns)

    assets = list(returns.columns)
    calendar = returns.index
    target = targets.reindex(columns=assets, fill_value=0.0).to_numpy()
    execute_at = calendar.get_indexer(targets.index) + lag
    keep = execute_at < len(calendar)
    target, execute_at = target[keep], execute_at[keep]
    if len(execute_at) == 0:
        raise ValueError("no decision can be executed inside the data")

    first = execute_at[0]
    r = returns.to_numpy()[first:]
    rc = cash.reindex(calendar).to_numpy()[first:]
    order = dict(zip(execute_at - first, range(len(execute_at))))
    cost_rate = cost_bps / 1e4

    n, m = r.shape
    w = np.zeros(m)
    w_cash = 1.0
    net = np.empty(n)
    gross = np.empty(n)
    traded = np.zeros(n)
    costs = np.zeros(n)
    weights = np.empty((n, m + 1))
    invested = False

    for t in range(n):
        g = float(w @ r[t]) + w_cash * rc[t]
        w = w * (1.0 + r[t]) / (1.0 + g)
        w_cash = w_cash * (1.0 + rc[t]) / (1.0 + g)
        cost = 0.0
        if t in order:
            goal = target[order[t]]
            size = float(np.abs(goal - w).sum())
            if not invested or size > band:
                if invested and max_trade is not None and size > max_trade:
                    # Too big for one day: go part of the way toward the goal.
                    goal = w + (goal - w) * (max_trade / size)
                    size = max_trade
                cost = size * cost_rate
                w = goal.copy()
                w_cash = 1.0 - goal.sum()
                traded[t] = size
                invested = True
        gross[t] = g
        net[t] = (1.0 + g) * (1.0 - cost) - 1.0
        costs[t] = cost
        weights[t, :m] = w
        weights[t, m] = w_cash

    index = calendar[first:]
    return BacktestResult(
        returns=pd.Series(net, index=index, name="return"),
        gross=pd.Series(gross, index=index, name="gross"),
        weights=pd.DataFrame(weights, index=index, columns=assets + [CASH]),
        traded=pd.Series(traded, index=index, name="traded"),
        costs=pd.Series(costs, index=index, name="cost"),
    )
