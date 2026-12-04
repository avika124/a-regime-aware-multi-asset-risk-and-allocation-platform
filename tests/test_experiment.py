import pandas as pd
import pytest

from ramp import experiment, plots
from ramp.backtest.engine import CASH


@pytest.fixture(scope="module")
def config(market):
    cal = market.calendar
    return {
        "backtest": {"start": str(cal[300].date()), "end": str(cal[-1].date()), "cost_bps": 5, "lag": 1},
        "regime": {"series": "INDEX", "train_start": None, "states": 2,
                   "first_refit": str(cal[40].date()), "refit_months": 6, "horizon": 2},
        "strategies": {"base_mix": {"EQ": 0.6, "BOND": 0.4}, "band": 0.05,
                       "vol_target": {"target": 0.08, "decay": 0.94},
                       "inverse_vol": {"lookback": 40}, "trend": {"lookback": 100}},
        "bootstrap": {"block": 20, "reps": 200, "seed": 1},
        "episodes": {"window": [str(cal[400].date()), str(cal[450].date())]},
    }


@pytest.fixture(scope="module")
def run(market, config):
    return experiment.run(market, config)


def test_run_covers_the_study_window(run, config):
    returns = run.returns
    assert returns.shape[1] == 7
    assert returns.index[0] == pd.Timestamp(config["backtest"]["start"])
    assert not returns.isna().any().any()
    table = experiment.performance_table(run)
    assert table.loc["US equities", "turnover_per_year"] == 0
    assert table.loc[experiment.REGIME, "average_invested"] < 1


def test_a_strategy_that_starts_late_is_refused(market, config):
    late = {**config, "backtest": {**config["backtest"], "start": str(market.calendar[0].date())}}
    with pytest.raises(ValueError):
        experiment.run(market, late)


def test_tables(run):
    intervals, differences = experiment.sharpe_tables(run)
    assert (intervals["low"] <= intervals["sharpe"]).all() and (intervals["sharpe"] <= intervals["high"]).all()
    assert len(differences) == 3
    assert len(experiment.episodes(run)) == 7
    tables = experiment.regime_tables(run)
    assert set(tables) == {"regime_parameters", "regime_persistence",
                           "regime_conditional_returns", "volatility_forecast_scores"}


def test_robustness_reports_every_variant(run):
    table = experiment.robustness(run)
    assert len(table) == 28
    base = table[table["change"] == "Base run"].set_index("strategy")
    free = table[(table["change"] == "Cost per unit traded") & (table["value"] == "0 bps")].set_index("strategy")
    assert (free["annual_return"] >= base["annual_return"]).all()
    assert (free["cost_per_year"] == 0).all()


def test_audit_passes_on_every_strategy(run, market):
    table = experiment.audit(run, [market.calendar[500], market.calendar[700]])
    assert table["passed"].all() and len(table) == 14


def test_figures_are_written(run, market, config, tmp_path):
    colors = {experiment.BASE: plots.BLUE, experiment.VOL_TARGET: plots.ORANGE, experiment.REGIME: plots.AQUA}
    plots.overlays(run.returns, colors, config["episodes"], tmp_path / "a.png")
    signal = run.model.signal(market)
    plots.regimes(market.history["INDEX"], signal.filtered.iloc[:, -1], config["episodes"], tmp_path / "b.png")
    invested = {name: 1 - run.results[name].weights[CASH] for name in (experiment.VOL_TARGET, experiment.REGIME)}
    plots.exposures(invested, colors, config["episodes"], tmp_path / "c.png")
    plots.sharpe_intervals(experiment.sharpe_tables(run)[0], tmp_path / "d.png")
    assert all((tmp_path / f"{n}.png").stat().st_size > 10_000 for n in "abcd")
