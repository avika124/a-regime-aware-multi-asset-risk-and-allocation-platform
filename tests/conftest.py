import numpy as np
import pandas as pd
import pytest

from ramp.data.panel import build
from ramp.regime import hmm


def make_market(n=900, seed=0, history_extra=1500):
    """A small synthetic market with two volatility regimes."""
    rng = np.random.default_rng(seed)
    params = hmm.HMMParams(
        start=np.array([0.8, 0.2]),
        trans=np.array([[0.98, 0.02], [0.06, 0.94]]),
        means=np.array([[0.0006], [-0.0010]]),
        covs=np.array([[[0.006**2]], [[0.020**2]]]),
    )
    total = n + history_extra
    _, x = hmm.sample(params, total, rng)
    dates = pd.bdate_range("2010-01-04", periods=total)
    equity = pd.Series(100.0 * np.exp(np.cumsum(x[:, 0])), index=dates)
    recent = dates[history_extra:]
    assets = {
        "EQ": equity.loc[recent],
        "BOND": pd.Series(100.0 * np.cumprod(1 + rng.normal(0.0001, 0.003, n)), index=recent),
        "GOLD": pd.Series(100.0 * np.cumprod(1 + rng.normal(0.0002, 0.009, n)), index=recent),
    }
    rate = pd.Series(2.0 + rng.normal(0, 0.01, total).cumsum(), index=dates).clip(lower=0)
    history = {
        "INDEX": (equity, 0),
        "RATE": (pd.Series(4.0 + rng.normal(0, 0.05, total).cumsum(), index=dates), 1),
        "SPREAD": (pd.Series(2.0 + rng.normal(0, 0.03, total).cumsum(), index=dates), 1),
    }
    return build(assets, rate, history=history)


@pytest.fixture(scope="session")
def market():
    return make_market()
