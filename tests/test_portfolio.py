import numpy as np
import pandas as pd
import pytest

from ramp.backtest.audit import assert_no_lookahead
from ramp.backtest.engine import run_backtest
from ramp.portfolio.covariance import ewma_covariance, regime_covariance
from ramp.portfolio.risk_parity import equal_risk_weights, risk_contributions
from ramp.regime import garch
from ramp.strategies import EwmaCovariance, RegimeCovariance, RegimeModel, RiskParity


def random_cov(n, seed):
    a = np.random.default_rng(seed).normal(size=(n, n))
    return a @ a.T + 0.1 * np.eye(n)


def test_risk_parity_equalises_risk_contributions():
    for seed in range(5):
        cov = random_cov(7, seed)
        w = equal_risk_weights(cov)
        assert w.sum() == pytest.approx(1.0) and (w > 0).all()
        np.testing.assert_allclose(risk_contributions(w, cov), 1 / 7, atol=1e-7)


def test_risk_parity_is_inverse_volatility_without_correlation():
    vols = np.array([0.05, 0.10, 0.20])
    w = equal_risk_weights(np.diag(vols**2))
    np.testing.assert_allclose(w, (1 / vols) / (1 / vols).sum(), atol=1e-9)


def test_sixty_forty_is_mostly_equity_risk():
    cov = np.diag([0.16**2, 0.06**2])
    share = risk_contributions(np.array([0.6, 0.4]), cov)
    assert share[0] > 0.9 and share.sum() == pytest.approx(1.0)


def test_ewma_covariance_recovers_a_constant_covariance():
    truth = random_cov(3, 1) * 1e-4
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.multivariate_normal(np.zeros(3), truth, 6000), index=pd.bdate_range("2000-01-03", periods=6000))
    index, cov = ewma_covariance(frame, decay=0.995)
    np.testing.assert_allclose(cov[-1], truth, atol=0.25 * np.abs(truth).max())
    assert index[0] == frame.index[126] and len(index) == len(cov)
    # Estimates at a date do not change when later rows are removed.
    _, shorter = ewma_covariance(frame.iloc[:3000], decay=0.995)
    np.testing.assert_allclose(shorter[-1], cov[3000 - 126 - 1], atol=1e-18)


def test_ewma_first_estimate_is_not_biased_toward_zero():
    frame = pd.DataFrame({"a": np.full(50, 0.01)}, index=pd.bdate_range("2020-01-01", periods=50))
    _, cov = ewma_covariance(frame, decay=0.97, warmup=0)
    np.testing.assert_allclose(cov[:, 0, 0], 1e-4)


def regime_model(market, **kwargs):
    return RegimeModel("INDEX", first_refit=market.calendar[40], refit_months=6, **kwargs)


def test_regime_covariance_is_wider_in_the_turbulent_regime(market):
    signal = regime_model(market).signal(market)
    returns = market.returns.iloc[1:]
    index, cov = regime_covariance(returns, signal)
    eq = market.assets.index("EQ")
    variance = pd.Series(cov[:, eq, eq], index=index)
    turbulent = signal.projected["regime_1"].reindex(index)
    assert variance[turbulent > 0.8].mean() > 2 * variance[turbulent < 0.2].mean()
    eigenvalues = np.linalg.eigvalsh(cov[::50])
    assert (eigenvalues > 0).all()


def test_regime_covariance_falls_back_to_the_prior(market):
    signal = regime_model(market).signal(market)
    returns = market.returns.iloc[1:]
    index, cov = regime_covariance(returns, signal, prior_days=1e12, warmup=0)
    r = returns.loc[index].to_numpy()
    overall = (r[:, :, None] * r[:, None, :]).cumsum(axis=0)[-1] / len(r)
    # With an overwhelming prior every regime is a multiple of the overall covariance.
    ratio = cov[-1] / overall
    np.testing.assert_allclose(ratio, ratio[0, 0], rtol=1e-6)


def strategies(market):
    plain = EwmaCovariance(decay=0.97)
    aware = RegimeCovariance(regime_model(market, emission="student"))
    return [
        RiskParity(plain, "rp"),
        RiskParity(plain, "rp target", target_vol=0.04, band=0.05, max_trade=0.25),
        RiskParity(aware, "rp regime", target_vol=0.04, band=0.05, max_trade=0.25),
    ]


def test_allocation_strategies_do_not_read_the_future(market):
    cal = market.calendar
    for strategy in strategies(market):
        assert_no_lookahead(strategy, market, [cal[400], cal[611], cal[-2]])


def test_allocation_targets_are_valid(market):
    plain, target, aware = (s.targets(market) for s in strategies(market))
    assert np.allclose(plain.sum(axis=1), 1.0)
    assert (target.sum(axis=1) <= 1 + 1e-12).all() and (target.to_numpy() > 0).all()
    assert target.sum(axis=1).min() < 0.9
    assert plain["BOND"].mean() > plain["GOLD"].mean() > 0
    for strategy, table in zip(strategies(market), (plain, target, aware)):
        result = run_backtest(table, market.returns, market.cash, band=strategy.band, max_trade=strategy.max_trade)
        assert np.isfinite(result.returns).all()
        if strategy.max_trade:
            assert result.traded.iloc[1:].max() <= strategy.max_trade + 1e-12


def test_max_trade_spreads_a_large_trade_over_days():
    index = pd.bdate_range("2021-01-04", periods=6)
    returns = pd.DataFrame(0.0, index=index, columns=["A", "B"])
    targets = pd.DataFrame({"A": [1.0, 0.0, 0.0, 0.0], "B": [0.0, 1.0, 1.0, 1.0]}, index=index[:4])
    result = run_backtest(targets, returns, pd.Series(0.0, index=index), cost_bps=0, lag=1, max_trade=0.8)
    # First trade is exempt. Then 2.0 of weight has to move, 0.8 a day.
    assert result.weights["A"].tolist() == pytest.approx([1.0, 0.6, 0.2, 0.0, 0.0])
    assert result.traded.tolist() == pytest.approx([1.0, 0.8, 0.8, 0.4, 0.0])


def simulate_garch(n, alpha, beta, long_run, seed):
    rng = np.random.default_rng(seed)
    omega = long_run * (1 - alpha - beta)
    r = np.empty(n)
    variance = long_run
    for t in range(n):
        r[t] = rng.normal() * np.sqrt(variance)
        variance = omega + alpha * r[t] ** 2 + beta * variance
    return r


def test_garch_recovers_known_parameters():
    r = simulate_garch(30000, 0.08, 0.90, 1e-4, seed=4)
    params = garch.fit(r)
    assert params.alpha == pytest.approx(0.08, abs=0.012)
    assert params.beta == pytest.approx(0.90, abs=0.02)
    assert params.omega == pytest.approx(params.long_run * (1 - params.persistence))


def test_garch_recursion_and_horizon():
    params = garch.GarchParams(omega=2e-6, alpha=0.1, beta=0.88, long_run=1e-4)
    r = np.random.default_rng(0).normal(0, 0.01, 50)
    fast = garch.next_variance(r, params)
    variance = params.long_run
    for t in range(50):
        variance = params.omega + params.alpha * r[t] ** 2 + params.beta * variance
        assert fast[t] == pytest.approx(variance, rel=1e-12)
    np.testing.assert_array_equal(garch.ahead(fast, params, 1), fast)
    np.testing.assert_allclose(garch.ahead(fast, params, 5000), params.long_run)
    step_two = params.omega + params.persistence * fast
    np.testing.assert_allclose(garch.ahead(fast, params, 2), step_two)


def test_garch_walk_forward_uses_only_the_past():
    index = pd.bdate_range("2015-01-01", periods=2500)
    r = pd.Series(simulate_garch(2500, 0.08, 0.9, 1e-4, seed=1), index=index)
    forecast, params = garch.walk_forward(r, first_refit=index[800], refit_months=12, horizon=2)
    assert forecast.index[0] == index[800] and (forecast > 0).all()
    changed = r.copy()
    changed.iloc[1500:] *= 4
    again, _ = garch.walk_forward(changed, first_refit=index[800], refit_months=12, horizon=2)
    np.testing.assert_array_equal(again.loc[: index[1499]].to_numpy(), forecast.loc[: index[1499]].to_numpy())
    assert len(params) >= 6
