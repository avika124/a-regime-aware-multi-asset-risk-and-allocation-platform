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
        "phase2": {
            "regime_student": {"emission": "student"},
            "regime_macro": {"emission": "student", "features": ["RATE", "SPREAD"]},
            "allocation": {"decay": 0.97, "target_vol": 0.04, "max_trade": 0.25, "prior_days": 252},
            "risk": {"portfolios": ["60/40", "Risk parity"], "window": 150, "decay": 0.94, "dof": 5},
            "overfitting": {"blocks": 6},
        },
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
    table, returns = experiment.robustness(run)
    assert len(table) == 28 and returns.shape[1] == 25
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


@pytest.fixture(scope="module")
def phase2(run):
    return experiment.run_phase2(run)


def test_phase2_strategies_run_and_pass_the_audit(run, phase2, market):
    assert len(phase2.results) == 7
    for result in phase2.results.values():
        assert result.returns.index.equals(run.returns.index)
    table = experiment.phase2_audit(run, phase2, [market.calendar[500], market.calendar[700]])
    assert table["passed"].all() and len(table) == 14


def test_macro_inputs_respect_the_publication_lag(run, phase2, market):
    frame = phase2.models["macro"].inputs(market)
    assert list(frame.columns) == ["INDEX", "RATE", "SPREAD"]
    day = frame.index[100]
    sessions = market.history["INDEX"].index
    raw = market.history["RATE"]
    # History is stored as known, so the value dated on a day is the level
    # published for the day before. The feature is the change in that.
    previous = sessions[sessions.get_loc(day) - 1]
    assert frame.loc[day, "RATE"] == pytest.approx(raw.loc[day] - raw.loc[previous])


def test_phase2_tables(run, phase2):
    performance, differences = experiment.phase2_performance(run, phase2)
    assert len(performance) == 14 and len(differences) == 7
    tables = experiment.phase2_regimes(run, phase2)
    scores = tables["phase2_volatility_forecast_scores"]
    assert {"GARCH(1,1)", "HMM, fat tails", "EWMA"} <= set(scores["forecast"])
    assert tables["phase2_regime_persistence"]["model"].nunique() == 4
    risk_table, models = experiment.risk_backtests(run, phase2)
    assert len(risk_table) == 8 and set(models) == {"60/40", "Risk parity"}
    _, variant_returns = experiment.robustness(run)
    deflated, summary = experiment.overfitting_tables(run, phase2, variant_returns)
    assert len(deflated) == 39 and summary["trials"].iloc[0] == 39
    assert 0 <= summary["probability_of_overfitting"].iloc[0] <= 1
    assert len(experiment.phase2_episodes(run, phase2)) == 14
    scores = experiment.covariance_forecast_scores(run, phase2)
    assert set(scores["forecast"]) == {"EWMA", "Regime, fat tails", "Regime, fat tails, macro inputs", "Long-run average"}
