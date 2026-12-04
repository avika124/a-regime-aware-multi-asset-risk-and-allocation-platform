"""Equal risk contribution weights.

A portfolio's variance splits into one piece per asset:
``w_i * (cov @ w)_i``. Risk parity picks long-only weights that make every
piece the same size, so no single asset dominates the risk. A 60/40
portfolio, by contrast, gets nearly all of its risk from equities.
"""

from __future__ import annotations

import numpy as np


def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Share of portfolio variance that comes from each asset. Sums to one."""
    marginal = cov @ weights
    return weights * marginal / float(weights @ marginal)


def equal_risk_weights(cov: np.ndarray, tol: float = 1e-10, max_iter: int = 500) -> np.ndarray:
    """Weights with equal risk contributions, summing to one.

    Solves ``min 0.5 w' cov w - (1/n) sum(log w)`` by updating one weight at
    a time. Each update has a closed form (the positive root of a quadratic),
    and the problem is convex, so the sweep converges to the one solution.
    Rescaling that solution to sum to one gives the risk parity weights.
    """
    cov = np.asarray(cov, dtype=float)
    n = len(cov)
    budget = 1.0 / n
    w = 1.0 / np.sqrt(np.diag(cov))
    w /= w.sum()
    for _ in range(max_iter):
        previous = w.copy()
        for i in range(n):
            cross = cov[i] @ w - cov[i, i] * w[i]
            w[i] = (-cross + np.sqrt(cross**2 + 4.0 * cov[i, i] * budget)) / (2.0 * cov[i, i])
        if np.abs(w / w.sum() - previous / previous.sum()).max() < tol:
            break
    return w / w.sum()
