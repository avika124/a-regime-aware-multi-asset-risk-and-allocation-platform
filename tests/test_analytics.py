import numpy as np
import pandas as pd
import pytest

from ramp.analytics import bootstrap, metrics, regimes
from ramp.backtest.engine import run_backtest
from ramp.regime.walkforward import walk_forward
from ramp.data.panel import log_returns


def series(values, start="2020-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_drawdown_and_growth():
    r = series([0.10, -0.50, 1.00, -0.10])
    assert metrics.growth(r).tolist() == pytest.approx([1.1, 0.55, 1.1, 0.99])
    assert metrics.drawdown(r).tolist() == pytest.approx([0.0, -0.5, 0.0, -0.1])
    # A loss on the first day is a drawdown from the starting value.
    assert metrics.drawdown(series([-0.2, 0.1])).iloc[0] == pytest.approx(-0.2)


def test_performance_on_a_known_stream():
    r = series([0.01, -0.01] * 252)
    cash = series([0.0] * 504)
    stats = metrics.performance(r, cash)
    assert stats["volatility"] == pytest.approx(0.01 * np.sqrt(252), rel=1e-2)
    assert stats["annual_return"] == pytest.approx((0.9999) ** 126 - 1, rel=1e-6)
    assert stats["sharpe"] == pytest.approx(0.0, abs=1e-9)
    assert stats["max_drawdown"] <= -0.01


def test_sharpe_uses_excess_returns():
    rng = np.random.default_rng(0)
    r = series(rng.normal(0.0005, 0.01, 2000))
    high_cash = series([0.0005] * 2000)
    assert metrics.performance(r, high_cash)["sharpe"] < metrics.performance(r, high_cash * 0)["sharpe"]


def test_trading_summary_counts_costs():
    index = pd.bdate_range("2021-01-04", periods=504)
    returns = pd.DataFrame(0.0, index=index, columns=["A", "B"])
    flips = pd.DataFrame({"A": [1.0, 0.0] * 252, "B": [0.0, 1.0] * 252}, index=index)
    result = run_backtest(flips, returns, pd.Series(0.0, index=index), cost_bps=10, lag=1)
    stats = metrics.trading(result)
    assert stats["turnover_per_year"] == pytest.approx(2.0 * 252, rel=0.01)
    assert stats["cost_per_year"] == pytest.approx(0.001 * 2 * 252, rel=0.01)
    assert stats["average_invested"] == pytest.approx(1.0)


def test_episode_table():
    r = series([0.0, -0.1, -0.1, 0.2, 0.0])
    table = metrics.episode_table({"S": r}, {"dip": (str(r.index[1].date()), str(r.index[3].date()))})
    assert table["total_return"].iloc[0] == pytest.approx(0.9 * 0.9 * 1.2 - 1)
    assert table["max_drawdown"].iloc[0] == pytest.approx(-0.19)


def test_block_indices_are_runs_of_consecutive_days():
    index = bootstrap.block_indices(100, 10, 50, np.random.default_rng(0))
    assert index.shape == (50, 100)
    steps = np.diff(index, axis=1) % 100
    assert (steps[:, :9] == 1).all()
    assert index.min() >= 0 and index.max() < 100


def test_bootstrap_interval_covers_the_truth_about_as_often_as_it_claims():
    rng = np.random.default_rng(42)
    true_sharpe = 0.8
    hits = 0
    trials = 60
    for trial in range(trials):
        r = rng.normal(true_sharpe * 0.01 / np.sqrt(252), 0.01, 1500)
        table, _ = bootstrap.sharpe_intervals(pd.DataFrame({"x": r}), block=20, reps=400, seed=trial)
        hits += table.loc["x", "low"] <= true_sharpe <= table.loc["x", "high"]
    assert hits / trials > 0.85


def test_paired_difference_is_tight_for_near_identical_strategies():
    rng = np.random.default_rng(1)
    base = rng.normal(0.0004, 0.01, 2500)
    frame = pd.DataFrame({"a": base + 0.0002, "b": base, "c": rng.normal(0.0004, 0.01, 2500)})
    table, draws = bootstrap.sharpe_intervals(frame, block=20, reps=1000, seed=3)
    paired = bootstrap.difference(frame, draws, "a", "b")
    unrelated = bootstrap.difference(frame, draws, "a", "c")
    assert paired["low"] > 0 and paired["p_value"] < 0.01
    assert (paired["high"] - paired["low"]) < 0.2 * (unrelated["high"] - unrelated["low"])
    assert paired["difference"] == pytest.approx(table.loc["a", "sharpe"] - table.loc["b", "sharpe"])


def test_regime_diagnostics(market):
    returns = log_returns(market.history["INDEX"])
    signal = walk_forward(returns, first_refit=market.calendar[40], refit_months=6, horizon=2)
    spells = regimes.persistence(signal)
    assert spells["share_of_days"].sum() == pytest.approx(1.0)
    table = regimes.conditional_returns(signal, market.returns)
    eq = table[table["asset"] == "EQ"].set_index("regime")
    # The turbulent reading should be followed by higher volatility.
    assert eq.loc[1, "annual_vol"] > 1.5 * eq.loc[0, "annual_vol"]
    assert table.groupby("asset")["days"].sum().nunique() == 1


def test_forecast_scores_rank_a_good_forecast_first(market):
    returns = log_returns(market.history["INDEX"])
    signal = walk_forward(returns, first_refit=market.calendar[40], refit_months=6, horizon=2)
    forecasts = regimes.volatility_forecasts(returns, signal, horizon=2)
    scores = regimes.forecast_scores(forecasts)
    assert scores["qlike_vs_best"].iloc[0] == 0
    # Data come from a two-regime model, so the HMM should beat a constant.
    rank = scores.set_index("forecast")["qlike"]
    assert rank["HMM"] < rank["Long-run average"]
    # The target on day t is the squared return two sessions later.
    day = forecasts.index[10]
    later = returns.index[returns.index.get_loc(day) + 2]
    assert forecasts.loc[day, "target"] == pytest.approx(returns.loc[later] ** 2)
