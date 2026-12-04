"""Figures for the results folder."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

from ramp.analytics import metrics

SURFACE = "#ffffff"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e8e8e8"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": TEXT,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": GRID,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "lines.linewidth": 1.2,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
        }
    )


def _years(axis) -> None:
    axis.xaxis.set_major_locator(mdates.YearLocator(2))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200, bbox_inches="tight", metadata={"Software": None})
    plt.close(figure)


def _shade(axis, episodes: dict) -> None:
    for start, end in episodes.values():
        axis.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#000000", alpha=0.06, lw=0)


def overlays(returns: pd.DataFrame, colors: dict[str, str], episodes: dict, path: Path) -> None:
    """Growth and drawdown of the base mix and its two overlays."""
    _style()
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(9.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 2], "hspace": 0.16}
    )
    for name, color in colors.items():
        value = metrics.growth(returns[name])
        top.plot(value.index, value, color=color, label=name)
        top.scatter([value.index[-1]], [value.iloc[-1]], s=28, color=color, edgecolor=SURFACE, linewidth=1.2, zorder=3)
        top.annotate(f"{value.iloc[-1]:.1f}", (value.index[-1], value.iloc[-1]), xytext=(7, 0),
                     textcoords="offset points", va="center", color=TEXT, fontsize=9)
        dd = metrics.drawdown(returns[name])
        bottom.plot(dd.index, dd, color=color, label=name, lw=0.9)
    for axis in (top, bottom):
        _shade(axis, episodes)
    top.set_yscale("log")
    top.set_yticks([1, 2, 3, 4, 5])
    top.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    top.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    top.set_title("Value of 1 invested at the start, after costs (log scale)")
    top.legend(loc="upper left", ncols=3, handlelength=1.4, columnspacing=1.6)
    bottom.set_title("Drawdown from the previous peak")
    bottom.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    bottom.set_ylim(top=0.005)
    bottom.text(1.0, -0.2, "Shaded: stress episodes", transform=bottom.transAxes, ha="right", color=MUTED, fontsize=8.5)
    _years(bottom)
    _save(figure, path)


def regimes(index_prices: pd.Series, turbulent: pd.Series, episodes: dict, path: Path) -> None:
    """The index and the filtered probability of the turbulent regime."""
    _style()
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(9.5, 5.4), sharex=True, gridspec_kw={"height_ratios": [3, 2], "hspace": 0.18}
    )
    prices = index_prices.reindex(turbulent.index)
    top.plot(prices.index, prices, color=BLUE)
    top.set_yscale("log")
    top.set_yticks([1000, 2000, 4000, 8000])
    top.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    top.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    top.set_title("S&P 500 (log scale)")
    bottom.fill_between(turbulent.index, 0, turbulent, color=BLUE, alpha=0.18, lw=0)
    bottom.plot(turbulent.index, turbulent, color=BLUE, lw=0.7)
    bottom.set_ylim(0, 1)
    bottom.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    bottom.set_title("Probability of the turbulent regime, using only data up to each day")
    for axis in (top, bottom):
        _shade(axis, episodes)
    bottom.text(1.0, -0.22, "Shaded: stress episodes", transform=bottom.transAxes, ha="right", color=MUTED, fontsize=8.5)
    _years(bottom)
    _save(figure, path)


def exposures(series: dict[str, pd.Series], colors: dict[str, str], episodes: dict, path: Path) -> None:
    """Share of the portfolio invested, one panel per strategy."""
    _style()
    figure, axes = plt.subplots(len(series), 1, figsize=(9.5, 2.3 * len(series)), sharex=True, sharey=True,
                                gridspec_kw={"hspace": 0.3})
    for axis, (name, values) in zip(np.atleast_1d(axes), series.items()):
        axis.fill_between(values.index, 0, values, color=colors[name], alpha=0.14, lw=0, step="post")
        axis.step(values.index, values, color=colors[name], lw=1.0, where="post")
        axis.set_ylim(0, 1.02)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axis.set_title(f"{name}: share invested (average {values.mean():.0%})")
        _shade(axis, episodes)
        _years(axis)
    _save(figure, path)


def sharpe_intervals(table: pd.DataFrame, path: Path) -> None:
    """Sharpe ratio of each strategy with its bootstrap interval."""
    _style()
    table = table.sort_values("sharpe")
    figure, axis = plt.subplots(figsize=(8.2, 0.48 * len(table) + 1.2))
    y = np.arange(len(table))
    axis.hlines(y, table["low"], table["high"], color=BLUE, alpha=0.35, lw=3, capstyle="round")
    axis.scatter(table["sharpe"], y, s=46, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    for position, (_, row) in zip(y, table.iterrows()):
        axis.annotate(f"{row['sharpe']:.2f}", (row["high"], position), xytext=(8, 0),
                      textcoords="offset points", va="center", color=TEXT, fontsize=9)
    axis.set_yticks(y, table.index)
    axis.tick_params(axis="y", colors=TEXT)
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", visible=True)
    axis.set_xlim(0, max(1.3, table["high"].max() + 0.15))
    axis.set_ylim(-0.6, len(table) - 0.4)
    axis.set_title("Sharpe ratio after costs, with 95% block bootstrap interval")
    _save(figure, path)


def regime_comparison(turbulent: dict[str, pd.Series], episodes: dict, path: Path) -> None:
    """Filtered probability of the most turbulent regime, one panel per model."""
    _style()
    figure, axes = plt.subplots(len(turbulent), 1, figsize=(9.5, 2.2 * len(turbulent)), sharex=True, sharey=True,
                                gridspec_kw={"hspace": 0.32})
    for axis, (name, values) in zip(np.atleast_1d(axes), turbulent.items()):
        switches = int((values.gt(0.5).astype(int).diff().abs() > 0).sum())
        years = len(values) / 252
        axis.fill_between(values.index, 0, values, color=BLUE, alpha=0.18, lw=0)
        axis.plot(values.index, values, color=BLUE, lw=0.7)
        axis.set_ylim(0, 1)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axis.set_title(f"{name}: probability of the turbulent regime ({switches / years:.0f} switches a year)")
        _shade(axis, episodes)
        _years(axis)
    _save(figure, path)


def var_chart(returns: pd.Series, var_99: pd.Series, label: str, path: Path) -> None:
    """Daily losses against the 99% VaR forecast, with exceptions marked."""
    _style()
    index = returns.index.intersection(var_99.index)
    loss = -returns.loc[index]
    limit = var_99.loc[index]
    beyond = loss > limit
    figure, axis = plt.subplots(figsize=(9.5, 3.8))
    axis.vlines(loss.index, 0, loss.clip(lower=0), color="#b8b8b8", lw=0.5, label="Daily loss")
    axis.plot(limit.index, limit, color=BLUE, lw=1.1, label="99% VaR forecast made the day before")
    axis.scatter(loss.index[beyond], loss[beyond], s=20, color="#dc3c3d", edgecolor=SURFACE, linewidth=0.8,
                 zorder=3, label=f"Loss beyond VaR ({int(beyond.sum())} days, {len(loss) * 0.01:.0f} expected)")
    axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axis.set_ylim(bottom=0)
    axis.set_title(label)
    axis.legend(loc="upper center", bbox_to_anchor=(0.36, 1.0), fontsize=9)
    _years(axis)
    _save(figure, path)
