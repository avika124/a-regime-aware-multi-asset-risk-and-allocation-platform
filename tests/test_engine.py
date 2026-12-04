import numpy as np
import pandas as pd
import pytest

from ramp.backtest.engine import CASH, run_backtest


def frame(returns, start="2021-01-04"):
    returns = np.asarray(returns, dtype=float)
    index = pd.bdate_range(start, periods=len(returns))
    columns = [f"A{i}" for i in range(returns.shape[1])]
    return pd.DataFrame(returns, index=index, columns=columns)


def flat_cash(returns, rate=0.0):
    return pd.Series(rate, index=returns.index)


def test_a_decision_earns_nothing_until_after_it_is_executed():
    r = frame([[0.10], [0.20], [0.30], [0.40]])
    targets = pd.DataFrame({"A0": [1.0]}, index=r.index[:1])
    result = run_backtest(targets, r, flat_cash(r), cost_bps=0, lag=1)
    # Decided on day 0, traded at the close of day 1, first return on day 2.
    assert result.returns.index[0] == r.index[1]
    assert result.returns.tolist() == pytest.approx([0.0, 0.30, 0.40])


def test_lag_zero_trades_at_the_decision_close():
    r = frame([[0.10], [0.20], [0.30]])
    targets = pd.DataFrame({"A0": [1.0]}, index=r.index[:1])
    result = run_backtest(targets, r, flat_cash(r), cost_bps=0, lag=0)
    assert result.returns.tolist() == pytest.approx([0.0, 0.20, 0.30])


def test_negative_lag_is_refused():
    r = frame([[0.1], [0.1]])
    targets = pd.DataFrame({"A0": [1.0]}, index=r.index[:1])
    with pytest.raises(ValueError):
        run_backtest(targets, r, flat_cash(r), lag=-1)


def test_buy_and_hold_matches_the_asset():
    rng = np.random.default_rng(0)
    r = frame(rng.normal(0, 0.01, (300, 2)))
    targets = pd.DataFrame({"A0": [1.0]}, index=r.index[:1])
    result = run_backtest(targets, r, flat_cash(r), cost_bps=0, lag=1)
    np.testing.assert_allclose(result.returns.iloc[1:], r["A0"].iloc[2:], atol=1e-14)
    assert result.traded.iloc[1:].sum() == 0


def test_weights_drift_between_trades():
    r = frame([[0.0, 0.0], [0.0, 0.0], [0.10, 0.0], [0.0, 0.0]])
    targets = pd.DataFrame({"A0": [0.5], "A1": [0.5]}, index=r.index[:1])
    result = run_backtest(targets, r, flat_cash(r), cost_bps=0, lag=1)
    assert result.returns.iloc[1] == pytest.approx(0.05)
    assert result.weights["A0"].iloc[1] == pytest.approx(0.55 / 1.05)
    assert result.weights.sum(axis=1).tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_daily_rebalancing_matches_the_closed_form():
    rng = np.random.default_rng(1)
    r = frame(rng.normal(0, 0.01, (200, 3)))
    w = np.array([0.5, 0.3, 0.2])
    targets = pd.DataFrame(np.tile(w, (len(r), 1)), index=r.index, columns=r.columns)
    result = run_backtest(targets, r, flat_cash(r), cost_bps=0, lag=1)
    np.testing.assert_allclose(result.returns.iloc[1:], (r @ w).iloc[2:], atol=1e-14)


def test_costs_are_charged_on_weight_traded():
    r = frame(np.zeros((4, 2)))
    targets = pd.DataFrame({"A0": [1.0, 0.0], "A1": [0.0, 1.0]}, index=r.index[[0, 1]])
    result = run_backtest(targets, r, flat_cash(r), cost_bps=10, lag=1)
    # Buy 100% of A0, then sell it and buy A1: 1.0 and then 2.0 of weight.
    assert result.traded.tolist() == pytest.approx([1.0, 2.0, 0.0])
    assert result.costs.tolist() == pytest.approx([0.001, 0.002, 0.0])
    assert result.returns.tolist() == pytest.approx([-0.001, -0.002, 0.0])
    assert (result.gross == 0).all()


def test_uninvested_weight_earns_the_cash_rate():
    r = frame(np.full((5, 1), 0.01))
    targets = pd.DataFrame({"A0": [0.25]}, index=r.index[:1])
    result = run_backtest(targets, r, flat_cash(r, 0.001), cost_bps=0, lag=1)
    assert result.returns.iloc[0] == pytest.approx(0.001)
    assert result.returns.iloc[1] == pytest.approx(0.25 * 0.01 + 0.75 * 0.001)
    assert result.weights[CASH].iloc[0] == pytest.approx(0.75)


def test_band_skips_small_trades_but_not_the_first():
    r = frame(np.zeros((6, 1)))
    targets = pd.DataFrame({"A0": [0.50, 0.52, 0.58, 0.90]}, index=r.index[:4])
    result = run_backtest(targets, r, flat_cash(r), cost_bps=0, lag=1, band=0.05)
    assert result.weights["A0"].tolist() == pytest.approx([0.50, 0.50, 0.58, 0.90, 0.90])
    assert (result.traded > 0).sum() == 3


def test_bad_targets_are_refused():
    r = frame(np.zeros((4, 2)))
    cash = flat_cash(r)
    for bad in (
        pd.DataFrame({"A0": [0.7], "A1": [0.7]}, index=r.index[:1]),            # leverage
        pd.DataFrame({"A0": [-0.1]}, index=r.index[:1]),                        # short
        pd.DataFrame({"A0": [np.nan]}, index=r.index[:1]),                      # missing
        pd.DataFrame({"ZZ": [1.0]}, index=r.index[:1]),                         # unknown asset
        pd.DataFrame({"A0": [1.0]}, index=[pd.Timestamp("2021-01-02")]),        # not a session
        pd.DataFrame({"A0": [1.0, 1.0]}, index=r.index[[1, 0]]),                # out of order
    ):
        with pytest.raises(ValueError):
            run_backtest(bad, r, cash)


def test_a_decision_too_late_to_execute_is_dropped():
    r = frame(np.zeros((3, 1)))
    targets = pd.DataFrame({"A0": [1.0, 0.0]}, index=r.index[[0, 2]])
    result = run_backtest(targets, r, flat_cash(r), lag=1)
    assert result.weights["A0"].iloc[-1] == 1.0
