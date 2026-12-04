import numpy as np
import pandas as pd
import pytest

from ramp.backtest.audit import assert_no_lookahead, lookahead_audit
from ramp.backtest.engine import run_backtest
from ramp.regime.walkforward import refit_dates, walk_forward
from ramp.data.panel import log_returns
from ramp.strategies import (
    BuyAndHold, EqualWeight, FixedMix, InverseVol, RegimeModel, RegimeScale,
    Strategy, Trend, VolTarget, month_starts,
)
from ramp.strategies.regime import risk_scaling

MIX = {"EQ": 0.6, "BOND": 0.4}


def regime_model(market, **kwargs):
    first = market.calendar[40]
    return RegimeModel("INDEX", first_refit=first, refit_months=6, **kwargs)


def all_strategies(market):
    return [
        BuyAndHold("EQ"),
        FixedMix(MIX, "60/40"),
        EqualWeight(),
        InverseVol(lookback=40),
        Trend(lookback=100),
        VolTarget(MIX, target=0.08),
        RegimeScale(MIX, regime_model(market)),
        RegimeScale(MIX, regime_model(market, states=3), name="HMM three regimes"),
    ]


def cuts(market):
    cal = market.calendar
    # Mid-month, on a month start, the day before one, and near the end.
    starts = month_starts(cal)
    before = cal[cal.get_loc(starts[20]) - 1]
    return [cal[333], starts[14], before, cal[-2]]


def test_no_strategy_reads_the_future(market):
    for strategy in all_strategies(market):
        assert_no_lookahead(strategy, market, cuts(market))


def test_the_audit_catches_a_strategy_that_cheats(market):
    class PeeksOneDay(Strategy):
        name = "cheat"

        def targets(self, data):
            tomorrow_up = (data.returns["EQ"].shift(-1) > 0).astype(float)
            return pd.DataFrame({"EQ": tomorrow_up})

    table = lookahead_audit(PeeksOneDay(), market, cuts(market))
    # A one-day peek only shows at a cut where tomorrow's move was up, so a
    # single cut can miss it. Several cuts do not.
    assert (~table["passed"]).sum() >= 2
    with pytest.raises(AssertionError):
        assert_no_lookahead(PeeksOneDay(), market, cuts(market))


def test_the_audit_catches_full_sample_statistics(market):
    class FullSampleVol(Strategy):
        name = "full sample"

        def targets(self, data):
            vol = data.returns.iloc[1:].std()  # uses every row, past and future
            weights = (1 / vol) / (1 / vol).sum()
            dates = month_starts(data.calendar)
            return pd.DataFrame(np.tile(weights.to_numpy(), (len(dates), 1)), index=dates, columns=weights.index)

    assert not lookahead_audit(FullSampleVol(), market, cuts(market))["passed"].any()


def test_every_strategy_runs_through_the_engine(market):
    for strategy in all_strategies(market):
        targets = strategy.targets(market)
        result = run_backtest(targets, market.returns, market.cash, band=strategy.band)
        assert np.isfinite(result.returns).all()
        assert np.allclose(result.weights.sum(axis=1), 1.0)
        assert (result.weights >= -1e-12).all().all()


def test_month_starts(market):
    starts = month_starts(market.calendar)
    cal = market.calendar
    for date in starts:
        previous = cal[cal.get_loc(date) - 1]
        assert previous.month != date.month
    assert len(starts) == len(set(zip(cal.year, cal.month))) - 1


def test_inverse_vol_gives_less_to_volatile_assets(market):
    weights = InverseVol(lookback=40).targets(market)
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert (weights["BOND"] > weights["GOLD"]).mean() > 0.95


def test_trend_holds_cash_below_the_average(market):
    weights = Trend(lookback=100).targets(market)
    average = market.prices.rolling(100).mean()
    for date in weights.index[[0, 5, -1]]:
        for asset in market.assets:
            held = weights.loc[date, asset] > 0
            assert held == (market.prices.loc[date, asset] > average.loc[date, asset])
    assert set(np.unique(weights.to_numpy().round(6))) <= {0.0, round(1 / 3, 6)}


def test_vol_target_cuts_exposure_when_volatility_rises(market):
    strategy = VolTarget(MIX, target=0.08)
    exposure = strategy.exposure(market)
    assert exposure.max() <= 1.0 and exposure.min() > 0
    realised = (market.returns[["EQ", "BOND"]] @ pd.Series(MIX)).rolling(20).std().reindex(exposure.index)
    assert np.corrcoef(exposure.iloc[20:], realised.iloc[20:])[0, 1] < -0.5
    targets = strategy.targets(market)
    np.testing.assert_allclose(targets["EQ"] / targets["BOND"], 1.5)


def test_refit_dates_follow_the_schedule():
    index = pd.bdate_range("2019-11-01", "2022-03-31")
    yearly = refit_dates(index, "2020-01-01", months=12)
    assert [d.strftime("%Y-%m-%d") for d in yearly] == ["2020-01-01", "2021-01-01", "2022-01-03"]
    assert len(refit_dates(index, "2020-01-01", months=3)) == 9
    assert len(refit_dates(index, "2030-01-01")) == 0


def test_walk_forward_fits_only_on_the_past(market):
    returns = log_returns(market.history["INDEX"])
    first = market.calendar[40]
    signal = walk_forward(returns, first_refit=first, refit_months=6, horizon=2)
    assert signal.filtered.index[0] == first
    assert np.allclose(signal.filtered.sum(axis=1), 1.0)
    assert np.allclose(signal.projected.sum(axis=1), 1.0)
    for refit, row in signal.params.iterrows():
        assert row["train_days"] == (returns.index < refit).sum()
    assert (signal.params["vol_1"] > signal.params["vol_0"]).all()
    # Shifting data after a refit date must leave that refit unchanged.
    changed = returns.copy()
    second = signal.params.index[1]
    changed[changed.index >= second] *= 3.0
    again = walk_forward(changed, first_refit=first, refit_months=6, horizon=2)
    before = signal.filtered.index < second
    np.testing.assert_array_equal(again.filtered.to_numpy()[before], signal.filtered.to_numpy()[before])
    np.testing.assert_array_equal(again.params.iloc[1].to_numpy(), signal.params.iloc[1].to_numpy())


def test_regime_exposure_is_lower_in_turbulent_times(market):
    model = regime_model(market)
    signal = model.signal(market)
    exposure = risk_scaling(signal)
    assert exposure.max() <= 1.0 + 1e-12
    floor = (signal.state_vol["regime_0"] / signal.state_vol["regime_1"]).min()
    assert exposure.min() >= floor - 1e-12
    turbulent = signal.filtered["regime_1"] > 0.9
    calm = signal.filtered["regime_1"] < 0.1
    assert exposure[turbulent].mean() < 0.6 < exposure[calm].mean()
    # The forecast volatility sits between the two regime volatilities.
    forecast = signal.forecast_vol()
    assert (forecast >= signal.state_vol["regime_0"] - 1e-12).all()
    assert (forecast <= signal.state_vol["regime_1"] + 1e-12).all()


def test_regime_model_caches_per_data_span(market):
    model = regime_model(market)
    assert model.signal(market) is model.signal(market)
    assert model.signal(market.truncate(market.calendar[500])) is not model.signal(market)
