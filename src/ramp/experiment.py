"""Assemble a full run from a configuration."""

from __future__ import annotations

from dataclasses import dataclass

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


def robustness(run: Run) -> pd.DataFrame:
    """Rerun the three overlay strategies under changed assumptions.

    Each row changes one thing from the base run. Every variant that was run
    is reported.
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
    for change, value, strategy, overrides in variants:
        result = run_strategy(strategy, data, config, **overrides)
        rows.append({"change": change, "value": value, "strategy": strategy.name,
                     **metrics.summarise(result, data.cash)})
    return pd.DataFrame(rows)


def audit(run: Run, cuts) -> pd.DataFrame:
    """Look-ahead audit of every strategy on the real data."""
    return pd.concat([lookahead_audit(s, run.data, cuts) for s in run.strategies], ignore_index=True)
