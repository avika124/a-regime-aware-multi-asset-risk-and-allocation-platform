import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ramp.risk import var


def series(values):
    return pd.Series(values, index=pd.bdate_range("2000-01-03", periods=len(values)))


def garch_like(n, seed, dof=None):
    rng = np.random.default_rng(seed)
    r = np.empty(n)
    variance = 1e-4
    for t in range(n):
        shock = rng.normal() if dof is None else rng.standard_t(dof) * np.sqrt((dof - 2) / dof)
        r[t] = shock * np.sqrt(variance)
        variance = 2e-6 + 0.10 * r[t] ** 2 + 0.88 * variance
    return series(r)


def test_forecasts_use_only_earlier_days():
    r = garch_like(1500, 0)
    full = var.forecasts(r, window=250)
    cut = var.forecasts(r.iloc[:900], window=250)
    for name in full:
        pd.testing.assert_frame_equal(cut[name], full[name].loc[: r.index[899]])
        assert (full[name]["es_975"] > full[name]["var_975"]).all()
    # The forecast for a day cannot depend on that day's own return.
    bumped = r.copy()
    bumped.iloc[700] = -0.5
    again = var.forecasts(bumped, window=250)
    for name in full:
        pd.testing.assert_series_equal(again[name].loc[r.index[700]], full[name].loc[r.index[700]])


def test_historical_simulation_is_the_empirical_tail():
    r = series(-np.arange(1.0, 301.0) / 1000)  # losses 0.001 .. 0.300 in order
    hs = var.forecasts(r, window=200)["Historical simulation"]
    first = hs.iloc[0]
    assert first["var_99"] == pytest.approx(0.199)   # 99th percentile of losses 0.001..0.200
    assert first["var_975"] == pytest.approx(0.196)
    assert first["es_975"] == pytest.approx(np.mean([0.196, 0.197, 0.198, 0.199, 0.200]))
    assert hs.index[0] == r.index[200]


def test_normal_and_student_formulas():
    r = garch_like(400, 1)
    models = var.forecasts(r, window=100, dof=5.0)
    sigma = np.sqrt(r.pow(2).ewm(alpha=0.06, adjust=False).mean()).shift(1)
    day = r.index[300]
    assert models["Normal"].loc[day, "var_99"] == pytest.approx(stats.norm.ppf(0.99) * sigma[day])
    # ES by simulation from the same distributions.
    rng = np.random.default_rng(0)
    z = rng.normal(size=2_000_000)
    assert models["Normal"].loc[day, "es_975"] / sigma[day] == pytest.approx(z[z > np.quantile(z, 0.975)].mean(), rel=0.01)
    t = rng.standard_t(5, 2_000_000) * np.sqrt(3 / 5)
    assert models["Student-t"].loc[day, "var_99"] / sigma[day] == pytest.approx(np.quantile(t, 0.99), rel=0.01)
    assert models["Student-t"].loc[day, "es_975"] / sigma[day] == pytest.approx(t[t > np.quantile(t, 0.975)].mean(), rel=0.02)


def test_kupiec():
    hits = np.zeros(1000, dtype=bool)
    hits[:10] = True
    assert var.kupiec(hits, 0.99)["p_value"] == pytest.approx(1.0)
    hits[:40] = True
    result = var.kupiec(hits, 0.99)
    assert result["exceptions"] == 40 and result["expected"] == pytest.approx(10) and result["p_value"] < 1e-6
    assert var.kupiec(np.zeros(1000, dtype=bool), 0.99)["p_value"] < 0.01


def test_christoffersen_detects_clustering():
    rng = np.random.default_rng(0)
    # Under independence the p-value is uniform, so about 5% fall below 0.05.
    p_values = [var.christoffersen(rng.random(5000) < 0.03)["p_value"] for _ in range(200)]
    assert 0.01 < np.mean(np.array(p_values) < 0.05) < 0.12
    clustered = np.zeros(5000, dtype=bool)
    for start in rng.integers(0, 4990, 20):
        clustered[start:start + 5] = True
    result = var.christoffersen(clustered)
    assert result["p_value"] < 1e-6 and result["after_exception"] > 10 * result["after_quiet_day"]


def test_shortfall_test_flags_an_es_that_is_too_low():
    rng = np.random.default_rng(1)
    loss = rng.standard_t(4, 20000)
    cut = np.quantile(loss, 0.975)
    right = np.full(len(loss), loss[loss > cut].mean())
    fair = var.shortfall_test(loss, np.full(len(loss), cut), right)
    assert fair["loss_over_es"] == pytest.approx(1.0, abs=1e-9) and fair["p_value"] == pytest.approx(0.5, abs=0.01)
    low = var.shortfall_test(loss, np.full(len(loss), cut), right * 0.8)
    assert low["loss_over_es"] == pytest.approx(1.25) and low["p_value"] < 1e-6
    assert np.isnan(var.shortfall_test(np.array([1.0]), np.array([2.0]), np.array([3.0]))["p_value"])


def test_backtest_prefers_models_that_follow_volatility():
    # Volatility alternates between calm and turbulent stretches of 250 days,
    # with fat-tailed shocks.
    rng = np.random.default_rng(7)
    turbulent = (np.arange(6000) // 250) % 2 == 1
    r = series(rng.standard_t(5, 6000) * np.sqrt(3 / 5) * np.where(turbulent, 0.02, 0.005))
    models = var.forecasts(r)
    table = var.backtest(r, models).set_index("model")
    assert table["days"].nunique() == 1
    # Fat-tailed shocks break the normal model's coverage and its ES.
    assert table.loc["Normal", "exceptions"] > 1.3 * table.loc["Normal", "expected"]
    assert table.loc["Normal", "es_p"] < 0.05
    assert table.loc["Filtered historical", "coverage_p"] > 0.05
    # A fixed window cannot keep up with volatility: all of its exceptions
    # land in the turbulent stretches. A volatility-scaled model spreads them.
    in_turbulent = pd.Series(turbulent, index=r.index)

    def share_in_turbulent(name):
        frame = models[name]
        hits = -r.loc[frame.index] > frame["var_99"]
        return in_turbulent[hits[hits].index].mean()

    assert share_in_turbulent("Historical simulation") > 0.95
    assert share_in_turbulent("Filtered historical") < 0.75
