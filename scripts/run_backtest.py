"""Run the full study and write tables and figures to the results folder."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from ramp import experiment, plots
from ramp.backtest.engine import CASH
from ramp.config import load_config
from ramp.data import load


def write(table: pd.DataFrame, path: Path, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=index, float_format="%.6g")
    print(f"wrote {path}")


def phase2(run, config, tables: Path, figures: Path, variant_returns, audit: bool) -> None:
    data = run.data
    second = experiment.run_phase2(run)
    performance, differences = experiment.phase2_performance(run, second)
    write(performance, tables / "phase2_performance.csv", index=True)
    write(differences, tables / "phase2_sharpe_differences.csv")
    write(experiment.phase2_episodes(run, second), tables / "phase2_episodes.csv")
    for name, table in experiment.phase2_regimes(run, second).items():
        write(table, tables / f"{name}.csv")
    write(experiment.covariance_forecast_scores(run, second), tables / "phase2_covariance_forecast_scores.csv")
    risk_table, risk_models = experiment.risk_backtests(run, second)
    write(risk_table, tables / "phase2_risk_backtests.csv")
    if variant_returns is not None:
        deflated, summary = experiment.overfitting_tables(run, second, variant_returns)
        write(deflated, tables / "phase2_deflated_sharpe.csv")
        write(summary, tables / "phase2_overfitting.csv")
    if audit:
        table = experiment.phase2_audit(run, second, config["audit"]["cuts"])
        write(table, tables / "phase2_lookahead_audit.csv")
        if not table["passed"].all():
            raise SystemExit("phase 2 look-ahead audit failed")

    episodes = config["episodes"]
    window = slice(config["backtest"]["start"], config["backtest"]["end"])
    returns = pd.DataFrame({name: r.returns for name, r in second.results.items()})
    colors = {experiment.PARITY: plots.BLUE, experiment.PARITY_TARGET: plots.ORANGE,
              experiment.PARITY_REGIME: plots.AQUA}
    plots.overlays(returns, colors, episodes, figures / "phase2_risk_parity.png")
    turbulent = {
        "Gaussian regimes": run.model.signal(data).filtered.iloc[:, -1].loc[window],
        "Fat-tailed regimes": second.models["student"].signal(data).filtered.iloc[:, -1].loc[window],
    }
    plots.regime_comparison(turbulent, episodes, figures / "phase2_regime_comparison.png")
    portfolio = config["phase2"]["risk"]["portfolios"][0]
    plots.var_chart(run.results[portfolio].returns, risk_models[portfolio]["Filtered historical"]["var_99"],
                    f"{portfolio}: daily losses and the filtered historical 99% VaR", figures / "phase2_var.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--out", default="results")
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--skip-phase2", action="store_true")
    args = parser.parse_args()

    started = time.time()
    config = load_config(args.config)
    out = Path(args.out)
    tables, figures = out / "tables", out / "figures"

    data, issues, summary = load(config)
    write(summary, tables / "data_summary.csv")
    write(issues, tables / "data_quality_issues.csv")

    run = experiment.run(data, config)
    write(experiment.performance_table(run), tables / "performance.csv", index=True)
    intervals, differences = experiment.sharpe_tables(run)
    write(intervals, tables / "sharpe_intervals.csv", index=True)
    write(differences, tables / "sharpe_differences.csv")
    write(experiment.episodes(run), tables / "episodes.csv")
    for name, table in experiment.regime_tables(run).items():
        write(table, tables / f"{name}.csv")
    # Daily returns are close to the vendor's price data, so they stay local.
    write(run.returns.rename_axis("date"), out / "local" / "daily_returns.csv", index=True)

    variant_returns = None
    if not args.skip_robustness:
        robustness, variant_returns = experiment.robustness(run)
        write(robustness, tables / "robustness.csv")
    if not args.skip_audit:
        audit = experiment.audit(run, config["audit"]["cuts"])
        write(audit, tables / "lookahead_audit.csv")
        if not audit["passed"].all():
            raise SystemExit("look-ahead audit failed")

    colors = {experiment.BASE: plots.BLUE, experiment.VOL_TARGET: plots.ORANGE, experiment.REGIME: plots.AQUA}
    episodes = config["episodes"]
    plots.overlays(run.returns, colors, episodes, figures / "overlays.png")
    signal = run.model.signal(data)
    window = slice(config["backtest"]["start"], config["backtest"]["end"])
    turbulent = signal.filtered.iloc[:, -1].loc[window]
    plots.regimes(data.history[config["regime"]["series"]], turbulent, episodes, figures / "regimes.png")
    invested = {name: 1.0 - run.results[name].weights[CASH] for name in (experiment.VOL_TARGET, experiment.REGIME)}
    plots.exposures(invested, colors, episodes, figures / "exposure.png")
    plots.sharpe_intervals(intervals, figures / "sharpe_intervals.png")

    if not args.skip_phase2:
        phase2(run, config, tables, figures, variant_returns, audit=not args.skip_audit)

    meta = {
        "window": [config["backtest"]["start"], config["backtest"]["end"]],
        "sessions": int(len(run.returns)),
        "strategies": list(run.results),
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
