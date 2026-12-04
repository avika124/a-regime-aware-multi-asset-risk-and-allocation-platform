import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ramp.analytics import overfitting


def noise(n_days=2520, n_trials=40, seed=0, mean=0.0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(mean, 0.01, (n_days, n_trials)), columns=[f"t{i}" for i in range(n_trials)])


def test_probabilistic_sharpe_matches_the_normal_case():
    rng = np.random.default_rng(1)
    x = rng.normal(0.0004, 0.01, 5000)
    sr = x.mean() / x.std(ddof=1)
    simple = stats.norm.cdf(sr * np.sqrt(len(x) - 1) / np.sqrt(1 + 0.5 * sr**2))
    assert overfitting.probabilistic_sharpe(x) == pytest.approx(simple, abs=0.01)
    assert overfitting.probabilistic_sharpe(x, benchmark=5.0) < 0.01
    assert overfitting.probabilistic_sharpe(-x) == pytest.approx(1 - overfitting.probabilistic_sharpe(x), abs=0.01)


def test_fat_tails_lower_the_confidence():
    rng = np.random.default_rng(2)
    normal = rng.normal(0.0005, 0.01, 4000)
    heavy = rng.standard_t(3, 4000)
    heavy = (heavy - heavy.mean()) / heavy.std() * normal.std() + normal.mean()
    assert overfitting.probabilistic_sharpe(heavy) < overfitting.probabilistic_sharpe(normal)


def test_expected_max_sharpe_tracks_simulation():
    draws = np.random.default_rng(3).normal(0, 0.3, (20000, 50))
    simulated = draws.max(axis=1).mean()
    assert overfitting.expected_max_sharpe(draws[0], trials=50) == pytest.approx(simulated, rel=0.15)
    assert overfitting.expected_max_sharpe([0.5]) == 0.0


def test_the_best_of_many_noise_strategies_is_deflated_away():
    frame = noise()
    table = overfitting.deflated_sharpe(frame)
    best = table.iloc[0]
    assert best["sharpe"] > 0.4            # looks good on its own
    assert best["prob_above_zero"] > 0.9
    assert best["deflated_sharpe"] < 0.7   # but not after counting the trials
    assert table.attrs["trials"] == 40


def test_a_real_edge_survives_deflation():
    frame = noise()
    frame["real"] = np.random.default_rng(9).normal(0.0012, 0.01, len(frame))
    table = overfitting.deflated_sharpe(frame)
    assert table.index[0] == "real" and table.loc["real", "deflated_sharpe"] > 0.95


def test_overfitting_probability_is_a_coin_flip_on_noise():
    result = overfitting.backtest_overfitting(noise(seed=4), blocks=10)
    assert result["splits"] == 252
    assert 0.3 < result["probability_of_overfitting"] < 0.7


def test_overfitting_probability_is_low_when_one_trial_is_truly_better():
    frame = noise(seed=5)
    frame["real"] = np.random.default_rng(6).normal(0.0015, 0.01, len(frame))
    result = overfitting.backtest_overfitting(frame, blocks=10)
    assert result["probability_of_overfitting"] < 0.05
    assert result["most_selected"] == "real"
    assert result["selected_test_sharpe"] > result["median_test_sharpe"]


def test_blocks_must_be_even():
    with pytest.raises(ValueError):
        overfitting.backtest_overfitting(noise(), blocks=7)
