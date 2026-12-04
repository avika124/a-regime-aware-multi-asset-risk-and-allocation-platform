"""Checks that run on every series before it is used.

A check never changes the data. It returns a list of issues, each with a
severity. An ``error`` stops the pipeline, a ``warning`` is written to the
quality report and the run goes on.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Issue:
    series: str
    check: str
    severity: str  # "error" or "warning"
    detail: str


def check_index(name: str, index: pd.DatetimeIndex) -> list[Issue]:
    issues = []
    if index.has_duplicates:
        dupes = index[index.duplicated()].unique()
        issues.append(Issue(name, "duplicate_dates", "error", f"{len(dupes)} dates appear twice"))
    if not index.is_monotonic_increasing:
        issues.append(Issue(name, "unsorted_dates", "error", "dates are not in order"))
    return issues


def check_prices(
    name: str,
    prices: pd.Series,
    calendar: pd.DatetimeIndex | None = None,
    max_abs_return: float = 0.25,
    max_stale_run: int = 5,
) -> list[Issue]:
    """Checks for a daily price series.

    ``calendar`` is the set of trading sessions the series should cover. It is
    only compared from the first date of the series on.
    """
    issues = check_index(name, prices.index)
    if any(i.severity == "error" for i in issues):
        return issues
    missing = int(prices.isna().sum())
    if missing:
        issues.append(Issue(name, "missing_values", "error", f"{missing} missing prices"))
    values = prices.dropna()
    if (values <= 0).any():
        issues.append(Issue(name, "non_positive", "error", f"{int((values <= 0).sum())} prices at or below zero"))
        return issues
    if calendar is not None and len(values):
        expected = calendar[(calendar >= values.index[0]) & (calendar <= values.index[-1])]
        absent = expected.difference(values.index)
        if len(absent):
            issues.append(
                Issue(name, "missing_sessions", "warning",
                      f"{len(absent)} sessions absent, first {absent[0].date()}")
            )
    returns = values.pct_change().dropna()
    jumps = returns[returns.abs() > max_abs_return]
    if len(jumps):
        worst = jumps.abs().idxmax()
        issues.append(
            Issue(name, "large_move", "warning",
                  f"{len(jumps)} daily moves above {max_abs_return:.0%}, largest {jumps[worst]:+.1%} on {worst.date()}")
        )
    unchanged = (returns == 0).astype(int)
    run = unchanged.groupby((unchanged == 0).cumsum()).cumsum()
    if len(run) and run.max() >= max_stale_run:
        issues.append(
            Issue(name, "stale_price", "warning",
                  f"price unchanged for {int(run.max())} sessions ending {run.idxmax().date()}")
        )
    return issues


def check_rate(name: str, rate: pd.Series, max_gap_days: int = 7, bounds: tuple[float, float] = (-5.0, 30.0)) -> list[Issue]:
    """Checks for a daily rate series quoted in percent."""
    issues = check_index(name, rate.index)
    if any(i.severity == "error" for i in issues):
        return issues
    values = rate.dropna()
    low, high = bounds
    outside = values[(values < low) | (values > high)]
    if len(outside):
        issues.append(Issue(name, "out_of_bounds", "error", f"{len(outside)} values outside [{low}, {high}]"))
    gaps = values.index.to_series().diff().dt.days.dropna()
    if len(gaps) and gaps.max() > max_gap_days:
        issues.append(
            Issue(name, "gap", "warning",
                  f"longest gap {int(gaps.max())} days ending {gaps.idxmax().date()}")
        )
    return issues


def check_freshness(name: str, index: pd.DatetimeIndex, end: pd.Timestamp, max_lag_days: int = 7) -> list[Issue]:
    """The series should reach close to the end of the study window."""
    lag = (pd.Timestamp(end) - index[-1]).days
    if lag > max_lag_days:
        return [Issue(name, "stale_series", "error", f"last observation {index[-1].date()} is {lag} days before {pd.Timestamp(end).date()}")]
    return []


def report(issues: list[Issue]) -> pd.DataFrame:
    columns = ["series", "check", "severity", "detail"]
    return pd.DataFrame([asdict(i) for i in issues], columns=columns)


def raise_on_errors(issues: list[Issue]) -> None:
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        lines = "\n".join(f"  {i.series}: {i.check}: {i.detail}" for i in errors)
        raise ValueError(f"data quality errors:\n{lines}")


def summary(name: str, values: pd.Series) -> dict:
    """One row of descriptive facts for the quality report."""
    clean = values.dropna()
    return {
        "series": name,
        "first": clean.index[0].date().isoformat(),
        "last": clean.index[-1].date().isoformat(),
        "rows": int(len(clean)),
        "missing": int(values.isna().sum()),
        "min": float(np.min(clean)),
        "max": float(np.max(clean)),
    }
