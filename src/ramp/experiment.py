"""Assemble a full run from a configuration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ramp.analytics import bootstrap, metrics, regimes
from ramp.backtest.audit import lookahead_audit
from ramp.backtest.engine import BacktestResult, run_backtest
from ramp.data.panel import MarketData, log_returns
from ramp.strategies import (
    BuyAndHold, EqualWeight, FixedMix, InverseVol, RegimeModel, RegimeScale, Strategy, Trend, VolTarget,
)

BASE = "60/40"
VOL_TARGET = "60/40 volatility target"
REGIME = "60/40 HMM regime"


def regime_model(config: dict, **overrides) -> RegimeModel:
    cfg = {**config["regime"], **overrides}
    return RegimeModel(
        series=cfg["series"],
        first_refit=cfg["first_refit"],
        train_start=cfg.get("train_start"),
        states=cfg["states"],
        refit_months=cfg["refit_months"],
        horizon=cfg["horizon"],
        emission=cfg.get("emission", "gaussian"),
        features=tuple(cfg.get("features", ())),
    )


def build_strategies(config: dict, model: RegimeModel) -> list[Strategy]:
    cfg = config["strategies"]
    mix = cfg["base_mix"]
    equity = next(iter(mix))
    return [
        BuyAndHold(equity, name="US equities"),
        FixedMix(mix, name=BASE),
        EqualWeight(),
        InverseVol(lookback=cfg["inverse_vol"]["lookback"]),
        Trend(lookback=cfg["trend"]["lookback"]),
        VolTarget(mix, target=cfg["vol_target"]["target"], decay=cfg["vol_target"]["decay"],
                  band=cfg["band"], name=VOL_TARGET),
        RegimeScale(mix, model, band=cfg["band"], name=REGIME),
    ]


def run_strategy(strategy: Strategy, data: MarketData, config: dict, **overrides) -> BacktestResult:
    """Backtest one strategy and cut the result to the study window."""
    cfg = {**config["backtest"], **overrides}
    result = run_backtest(
        strategy.targets(data),
        data.returns,
        data.cash,
        cost_bps=cfg["cost_bps"],
        lag=cfg["lag"],
        band=cfg.get("band", strategy.band),
        max_trade=cfg.get("max_trade", strategy.max_trade),
    )
    if result.returns.index[0] > pd.Timestamp(cfg["start"]):
        raise ValueError(f"{strategy.name} is not invested by {cfg['start']}")
    return result.window(cfg["start"], cfg["end"])


@dataclass
class Run:
    data: MarketData
    config: dict
    model: RegimeModel
    strategies: list[Strategy]
    results: dict[str, BacktestResult]

    @property
    def returns(self) -> pd.DataFrame:
        return pd.DataFrame({name: r.returns for name, r in self.results.items()})

    @property
    def excess(self) -> pd.DataFrame:
        returns = self.returns
        return returns.sub(self.data.cash.reindex(returns.index), axis=0)


def run(data: MarketData, config: dict) -> Run:
    model = regime_model(config)
    strategies = build_strategies(config, model)
    results = {s.name: run_strategy(s, data, config) for s in strategies}
    return Run(data, config, model, strategies, results)


def performance_table(run: Run) -> pd.DataFrame:
    rows = {name: metrics.summarise(result, run.data.cash) for name, result in run.results.items()}
    table = pd.DataFrame(rows).T
    table.index.name = "strategy"
    return table


def sharpe_tables(run: Run) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sharpe intervals for every strategy and paired differences."""
    cfg = run.config["bootstrap"]
    excess = run.excess
    table, draws = bootstrap.sharpe_intervals(excess, block=cfg["block"], reps=cfg["reps"], seed=cfg["seed"])
    table.index.name = "strategy"
    pairs = [(REGIME, BASE), (VOL_TARGET, BASE), (REGIME, VOL_TARGET)]
    differences = pd.DataFrame([bootstrap.difference(excess, draws, a, b) for a, b in pairs])
    return table, differences


def episodes(run: Run) -> pd.DataFrame:
    windows = {name: tuple(span) for name, span in run.config["episodes"].items()}
    return metrics.episode_table({name: r.returns for name, r in run.results.items()}, windows)


def regime_tables(run: Run) -> dict[str, pd.DataFrame]:
    cfg = run.config
    start, end = cfg["backtest"]["start"], cfg["backtest"]["end"]
    signal = run.model.signal(run.data)
    index_returns = log_returns(run.data.history[cfg["regime"]["series"]])
    horizon = cfg["regime"]["horizon"]
    forecasts = regimes.volatility_forecasts(index_returns, signal, horizon=horizon)
    return {
        "regime_parameters": signal.params.reset_index(),
        "regime_persistence": regimes.persistence(signal, start, end),
        "regime_conditional_returns": regimes.conditional_returns(signal, run.data.returns, start, end, ahead=horizon),
        "volatility_forecast_scores": regimes.forecast_scores(forecasts, start, end),
    }


def robustness(run: Run) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rerun the three overlay strategies under changed assumptions.

    Each row changes one thing from the base run. Every variant that was run
    is reported. The second table holds the daily returns of every variant,
    so they can be counted as trials in the overfitting statistics.
    """
    data, config = run.data, run.config
    cfg = config["strategies"]
    mix = cfg["base_mix"]
    by_name = {s.name: s for s in run.strategies}
    overlays = [by_name[BASE], by_name[VOL_TARGET], by_name[REGIME]]

    variants: list[tuple[str, str, Strategy, dict]] = []
    for cost in (0, 10, 25):
        variants += [("Cost per unit traded", f"{cost} bps", s, {"cost_bps": cost}) for s in overlays]
    for lag in (0, 2):
        variants += [("Execution lag", f"{lag} sessions", s, {"lag": lag}) for s in overlays]
    for band in (0.0, 0.10):
        variants += [("No-trade band", f"{band:.0%}", s, {"band": band}) for s in overlays[1:]]
    for target in (0.08, 0.12):
        strategy = VolTarget(mix, target=target, decay=cfg["vol_target"]["decay"], band=cfg["band"], name=VOL_TARGET)
        variants.append(("Volatility target", f"{target:.0%}", strategy, {}))
    for label, overrides in (
        ("3 regimes", {"states": 3}),
        ("refit every 3 months", {"refit_months": 3}),
        ("projected 1 session", {"horizon": 1}),
        ("trained from 1990", {"train_start": "1990-01-01"}),
    ):
        strategy = RegimeScale(mix, regime_model(config, **overrides), band=cfg["band"], name=REGIME)
        variants.append(("Regime model", label, strategy, {}))

    rows = [{"change": "Base run", "value": "", "strategy": s.name,
             **metrics.summarise(run.results[s.name], data.cash)} for s in overlays]
    returns = {}
    for change, value, strategy, overrides in variants:
        result = run_strategy(strategy, data, config, **overrides)
        rows.append({"change": change, "value": value, "strategy": strategy.name,
                     **metrics.summarise(result, data.cash)})
        returns[f"{strategy.name} | {change}: {value}"] = result.returns
    return pd.DataFrame(rows), pd.DataFrame(returns)


def audit(run: Run, cuts) -> pd.DataFrame:
    """Look-ahead audit of every strategy on the real data."""
    return pd.concat([lookahead_audit(s, run.data, cuts) for s in run.strategies], ignore_index=True)


# ---------------------------------------------------------------------------
# Phase 2
# ---------------------------------------------------------------------------

from ramp.analytics import overfitting  # noqa: E402
from ramp.regime import garch  # noqa: E402
from ramp.risk import var as risk  # noqa: E402
from ramp.strategies import EwmaCovariance, RegimeCovariance, RiskParity  # noqa: E402

STUDENT = "60/40 HMM regime, fat tails"
STUDENT_3 = "60/40 HMM regime, fat tails, 3 regimes"
MACRO = "60/40 HMM regime, fat tails, macro inputs"
PARITY = "Risk parity"
PARITY_TARGET = "Risk parity, volatility target"
PARITY_REGIME = "Risk parity, regime-aware"
PARITY_MACRO = "Risk parity, regime-aware, macro inputs"


@dataclass
class Phase2:
    models: dict[str, RegimeModel]
    strategies: list[Strategy]
    results: dict[str, BacktestResult]


def run_phase2(run: Run) -> Phase2:
    config, data = run.config, run.data
    cfg = config["phase2"]
    mix = config["strategies"]["base_mix"]
    band = config["strategies"]["band"]
    alloc = cfg["allocation"]
    models = {
        "student": regime_model(config, **cfg["regime_student"]),
        "student_3": regime_model(config, **cfg["regime_student"], states=3),
        "macro": regime_model(config, **cfg["regime_macro"]),
    }
    plain = EwmaCovariance(alloc["decay"])
    common = {"target_vol": alloc["target_vol"], "band": band, "max_trade": alloc["max_trade"]}
    strategies = [
        RegimeScale(mix, models["student"], band=band, name=STUDENT),
        RegimeScale(mix, models["student_3"], band=band, name=STUDENT_3),
        RegimeScale(mix, models["macro"], band=band, name=MACRO),
        RiskParity(plain, PARITY),
        RiskParity(plain, PARITY_TARGET, **common),
        RiskParity(RegimeCovariance(models["student"], alloc["prior_days"]), PARITY_REGIME, **common),
        RiskParity(RegimeCovariance(models["macro"], alloc["prior_days"]), PARITY_MACRO, **common),
    ]
    results = {s.name: run_strategy(s, data, config) for s in strategies}
    return Phase2(models, strategies, results)


def phase2_performance(run: Run, phase2: Phase2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Performance of every strategy from both phases, and paired comparisons."""
    results = {**run.results, **phase2.results}
    table = pd.DataFrame({name: metrics.summarise(r, run.data.cash) for name, r in results.items()}).T
    returns = pd.DataFrame({name: r.returns for name, r in results.items()})
    excess = returns.sub(run.data.cash.reindex(returns.index), axis=0)
    cfg = run.config["bootstrap"]
    intervals, draws = bootstrap.sharpe_intervals(excess, block=cfg["block"], reps=cfg["reps"], seed=cfg["seed"])
    table["sharpe_low"], table["sharpe_high"] = intervals["low"], intervals["high"]
    table.index.name = "strategy"
    pairs = [
        (STUDENT, REGIME), (STUDENT, VOL_TARGET), (MACRO, VOL_TARGET),
        (PARITY_TARGET, PARITY), (PARITY_REGIME, PARITY_TARGET), (PARITY_MACRO, PARITY_TARGET),
        (PARITY_TARGET, VOL_TARGET),
    ]
    differences = pd.DataFrame([bootstrap.difference(excess, draws, a, b) for a, b in pairs])
    return table, differences


def phase2_regimes(run: Run, phase2: Phase2) -> dict[str, pd.DataFrame]:
    """Regime behaviour and volatility forecasts of every model."""
    config, data = run.config, run.data
    start, end = config["backtest"]["start"], config["backtest"]["end"]
    regime_cfg = config["regime"]
    horizon = regime_cfg["horizon"]
    models = {"Gaussian": run.model, "Fat tails": phase2.models["student"],
              "Fat tails, 3 regimes": phase2.models["student_3"], "Fat tails, macro inputs": phase2.models["macro"]}
    persistence, conditional, parameters = [], [], []
    for label, model in models.items():
        signal = model.signal(data)
        persistence.append(regimes.persistence(signal, start, end).assign(model=label))
        conditional.append(regimes.conditional_returns(signal, data.returns, start, end, ahead=horizon).assign(model=label))
        parameters.append(signal.params.reset_index().assign(model=label))

    index_returns = log_returns(data.history[regime_cfg["series"]])
    forecasts = regimes.volatility_forecasts(index_returns, run.model.signal(data), horizon=horizon)
    for label in ("Fat tails", "Fat tails, 3 regimes", "Fat tails, macro inputs"):
        forecasts[f"HMM, {label.lower()}"] = models[label].signal(data).forecast_vol() ** 2
    garch_variance, garch_params = garch.walk_forward(
        index_returns, regime_cfg["first_refit"], regime_cfg["refit_months"], horizon, regime_cfg.get("train_start")
    )
    forecasts["GARCH(1,1)"] = garch_variance
    return {
        "phase2_regime_persistence": pd.concat(persistence, ignore_index=True),
        "phase2_regime_conditional_returns": pd.concat(conditional, ignore_index=True),
        "phase2_regime_parameters": pd.concat(parameters, ignore_index=True),
        "phase2_volatility_forecast_scores": regimes.forecast_scores(forecasts.dropna(), start, end),
        "phase2_garch_parameters": garch_params.reset_index(),
    }


def risk_backtests(run: Run, phase2: Phase2) -> tuple[pd.DataFrame, dict[str, dict[str, pd.DataFrame]]]:
    """VaR and expected shortfall backtests on the returns of chosen portfolios."""
    cfg = run.config["phase2"]["risk"]
    results = {**run.results, **phase2.results}
    tables, models = [], {}
    for name in cfg["portfolios"]:
        returns = results[name].returns
        models[name] = risk.forecasts(returns, window=cfg["window"], decay=cfg["decay"], dof=cfg["dof"])
        tables.append(risk.backtest(returns, models[name]).assign(portfolio=name))
    return pd.concat(tables, ignore_index=True), models


def overfitting_tables(run: Run, phase2: Phase2, variant_returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deflated Sharpe ratios and the probability of backtest overfitting.

    Every backtest in the project counts as a trial: the base strategies,
    every robustness variant and every phase 2 strategy.
    """
    results = {**run.results, **phase2.results}
    returns = pd.concat([pd.DataFrame({name: r.returns for name, r in results.items()}), variant_returns], axis=1)
    excess = returns.sub(run.data.cash.reindex(returns.index), axis=0)
    deflated = overfitting.deflated_sharpe(excess)
    summary = overfitting.backtest_overfitting(excess, blocks=run.config["phase2"]["overfitting"]["blocks"])
    summary["sharpe_hurdle_from_luck"] = deflated.attrs["hurdle"]
    return deflated.reset_index(), pd.DataFrame([summary])


def phase2_audit(run: Run, phase2: Phase2, cuts) -> pd.DataFrame:
    return pd.concat([lookahead_audit(s, run.data, cuts) for s in phase2.strategies], ignore_index=True)


def phase2_episodes(run: Run, phase2: Phase2) -> pd.DataFrame:
    windows = {name: tuple(span) for name, span in run.config["episodes"].items()}
    results = {**run.results, **phase2.results}
    return metrics.episode_table({name: r.returns for name, r in results.items()}, windows)


def covariance_forecast_scores(run: Run, phase2: Phase2) -> pd.DataFrame:
    """How well each covariance forecast predicts portfolio risk.

    Each forecast is turned into a variance forecast for an equal-weight
    portfolio of all assets and scored against that portfolio's squared
    return ``horizon`` sessions later.
    """
    config, data = run.config, run.data
    alloc = config["phase2"]["allocation"]
    horizon = config["regime"]["horizon"]
    sources = {
        "EWMA": EwmaCovariance(alloc["decay"]),
        "Regime, fat tails": RegimeCovariance(phase2.models["student"], alloc["prior_days"]),
        "Regime, fat tails, macro inputs": RegimeCovariance(phase2.models["macro"], alloc["prior_days"]),
    }
    weights = np.full(len(data.assets), 1.0 / len(data.assets))
    portfolio = data.returns.iloc[1:] @ weights
    columns = {}
    for name, source in sources.items():
        index, cov = source.forecast(data)
        columns[name] = pd.Series(np.einsum("i,tij,j->t", weights, cov, weights), index=index)
    frame = pd.DataFrame(columns)
    frame["Long-run average"] = portfolio.pow(2).expanding(min_periods=126).mean()
    frame["target"] = portfolio.pow(2).shift(-horizon)
    return regimes.forecast_scores(frame.dropna(), config["backtest"]["start"], config["backtest"]["end"])
