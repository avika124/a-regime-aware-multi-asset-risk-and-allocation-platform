"""How much of a backtest result is luck from trying many things?

Test enough strategies and one will look good by chance. Two tools account
for that here.

The deflated Sharpe ratio asks: given how many strategies were tried and how
much their Sharpe ratios varied, how likely is it that the best one has a
true Sharpe ratio above the level luck alone would produce?

The probability of backtest overfitting asks: if I pick the strategy that did
best on one half of the history, how often does it land in the bottom half
of the field on the other half?

References: Bailey and Lopez de Prado (2012, 2014); Bailey, Borwein, Lopez de
Prado and Zhu (2017).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from ramp.data.panel import SESSIONS_PER_YEAR

EULER_GAMMA = 0.5772156649015329


def probabilistic_sharpe(excess, benchmark: float = 0.0) -> float:
    """Probability that the true Sharpe ratio is above ``benchmark``.

    Both Sharpe ratios are annualised. The formula corrects for the length of
    the record and for skewness and fat tails, which make a Sharpe ratio less
    certain than the textbook standard error suggests.
    """
    x = np.asarray(excess, dtype=float)
    n = len(x)
    sr = x.mean() / x.std(ddof=1)
    target = benchmark / np.sqrt(SESSIONS_PER_YEAR)
    skew = stats.skew(x)
    kurt = stats.kurtosis(x, fisher=False)
    spread = np.sqrt(max(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2, 1e-12))
    return float(stats.norm.cdf((sr - target) * np.sqrt(n - 1) / spread))


def expected_max_sharpe(sharpes, trials: int | None = None) -> float:
    """Best annualised Sharpe ratio to expect from luck alone.

    Assumes every trial has a true Sharpe ratio of zero and that the trial
    Sharpe ratios vary as much as the observed ones do.
    """
    sharpes = np.asarray(sharpes, dtype=float)
    n = trials or len(sharpes)
    if n < 2:
        return 0.0
    spread = sharpes.std(ddof=1)
    return float(
        spread
        * ((1.0 - EULER_GAMMA) * stats.norm.ppf(1.0 - 1.0 / n) + EULER_GAMMA * stats.norm.ppf(1.0 - 1.0 / (n * np.e)))
    )


def deflated_sharpe(excess: pd.DataFrame, trials: int | None = None) -> pd.DataFrame:
    """Deflated Sharpe ratio of every column, treating all columns as trials.

    Variants of one strategy are correlated, so the count of columns
    overstates the number of independent trials. That makes the hurdle too
    high and the result conservative.
    """
    annual = excess.mean() / excess.std(ddof=1) * np.sqrt(SESSIONS_PER_YEAR)
    hurdle = expected_max_sharpe(annual.to_numpy(), trials)
    rows = {
        name: {
            "sharpe": float(annual[name]),
            "prob_above_zero": probabilistic_sharpe(excess[name], 0.0),
            "deflated_sharpe": probabilistic_sharpe(excess[name], hurdle),
        }
        for name in excess.columns
    }
    table = pd.DataFrame(rows).T
    table.index.name = "trial"
    table.attrs["hurdle"] = hurdle
    table.attrs["trials"] = trials or excess.shape[1]
    return table.sort_values("sharpe", ascending=False)


def backtest_overfitting(excess: pd.DataFrame, blocks: int = 16) -> dict:
    """Probability of backtest overfitting by combinatorially symmetric
    cross-validation.

    The history is cut into ``blocks`` equal runs of days. Every way of
    choosing half of them is used once as the selection sample, with the other
    half as the test sample. For each split the trial with the best Sharpe
    ratio in selection is located in the test ranking. The probability of
    overfitting is the share of splits where it falls in the bottom half.
    """
    if blocks % 2:
        raise ValueError("blocks must be even")
    x = excess.to_numpy(dtype=float)
    n_trials = x.shape[1]
    size = len(x) // blocks
    x = x[: size * blocks].reshape(blocks, size, n_trials)
    total = x.sum(axis=1)
    squares = (x**2).sum(axis=1)

    picks = np.array(list(combinations(range(blocks), blocks // 2)))
    chosen = np.zeros((len(picks), blocks))
    chosen[np.arange(len(picks))[:, None], picks] = 1.0

    def sharpe(mask: np.ndarray) -> np.ndarray:
        days = mask.sum(axis=1, keepdims=True) * size
        mean = mask @ total / days
        variance = mask @ squares / days - mean**2
        return mean / np.sqrt(np.maximum(variance, 1e-18))

    selection = sharpe(chosen)
    test = sharpe(1.0 - chosen)
    best = selection.argmax(axis=1)
    rows = np.arange(len(picks))
    # Rank 1 is worst, n_trials is best.
    rank = (test <= test[rows, best][:, None]).sum(axis=1)
    relative = rank / (n_trials + 1.0)
    logit = np.log(relative / (1.0 - relative))
    return {
        "probability_of_overfitting": float((logit <= 0).mean()),
        "splits": int(len(picks)),
        "trials": int(n_trials),
        "median_test_rank_of_selected": float(np.median(rank)),
        "selected_test_sharpe": float(np.mean(test[rows, best]) * np.sqrt(SESSIONS_PER_YEAR)),
        "median_test_sharpe": float(np.mean(np.median(test, axis=1)) * np.sqrt(SESSIONS_PER_YEAR)),
        "most_selected": excess.columns[np.bincount(best, minlength=n_trials).argmax()],
    }
