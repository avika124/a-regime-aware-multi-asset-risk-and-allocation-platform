import itertools

import numpy as np
import pytest

from ramp.regime import hmm


def two_state():
    return hmm.HMMParams(
        start=np.array([0.7, 0.3]),
        trans=np.array([[0.97, 0.03], [0.08, 0.92]]),
        means=np.array([[0.05], [-0.10]]),
        covs=np.array([[[0.5]], [[4.0]]]),
    )


def brute_force(x, params):
    """Likelihood and posteriors by summing over every regime path."""
    log_b = hmm.log_emission(x, params.means, params.covs, params.dof)
    n, k = log_b.shape
    total = 0.0
    marginal = np.zeros((n, k))
    best, best_path = -np.inf, None
    for path in itertools.product(range(k), repeat=n):
        p = params.start[path[0]] * np.exp(log_b[0, path[0]])
        for t in range(1, n):
            p *= params.trans[path[t - 1], path[t]] * np.exp(log_b[t, path[t]])
        total += p
        for t, s in enumerate(path):
            marginal[t, s] += p
        if p > best:
            best, best_path = p, path
    return np.log(total), marginal / total, np.array(best_path)


def test_matches_brute_force_on_a_short_sequence():
    params = two_state()
    _, x = hmm.sample(params, 9, np.random.default_rng(3))
    log_lik, smoothed, path = brute_force(x, params)
    assert hmm.log_likelihood(x, params) == pytest.approx(log_lik, abs=1e-10)
    np.testing.assert_allclose(hmm.smooth_probs(x, params), smoothed, atol=1e-10)
    np.testing.assert_array_equal(hmm.viterbi(x, params), path)


def test_filter_matches_brute_force_on_every_prefix():
    params = two_state()
    _, x = hmm.sample(params, 8, np.random.default_rng(5))
    filtered = hmm.filter_probs(x, params)
    for t in range(len(x)):
        _, smoothed, _ = brute_force(x[: t + 1], params)
        np.testing.assert_allclose(filtered[t], smoothed[-1], atol=1e-10)


def test_filter_ignores_the_future():
    params = two_state()
    _, x = hmm.sample(params, 300, np.random.default_rng(11))
    full = hmm.filter_probs(x, params)
    np.testing.assert_array_equal(hmm.filter_probs(x[:120], params), full[:120])
    assert np.allclose(full.sum(axis=1), 1.0)


def test_survives_extreme_observations():
    params = two_state()
    x = np.concatenate([np.zeros(50), [500.0], np.zeros(50)])
    assert np.isfinite(hmm.log_likelihood(x, params))
    assert np.isfinite(hmm.filter_probs(x, params)).all()


def test_em_never_lowers_the_likelihood():
    _, x = hmm.sample(two_state(), 1500, np.random.default_rng(2))
    result = hmm.fit(x, 2)
    gains = np.diff(result.log_likelihoods)
    assert (gains >= -1e-8).all()
    assert result.converged


def test_em_recovers_known_parameters():
    truth = two_state()
    states, x = hmm.sample(truth, 20000, np.random.default_rng(7))
    result = hmm.fit(x, 2)
    fitted = result.params
    np.testing.assert_allclose(np.sqrt(fitted.covs[:, 0, 0]), np.sqrt(truth.covs[:, 0, 0]), rtol=0.05)
    np.testing.assert_allclose(np.diag(fitted.trans), np.diag(truth.trans), atol=0.01)
    np.testing.assert_allclose(fitted.means[:, 0], truth.means[:, 0], atol=0.06)
    assert result.log_likelihood >= hmm.log_likelihood(x, truth)
    accuracy = (hmm.viterbi(x, fitted) == states).mean()
    assert accuracy > 0.93


def test_em_recovers_a_two_feature_model():
    truth = hmm.HMMParams(
        start=np.array([0.5, 0.5]),
        trans=np.array([[0.98, 0.02], [0.05, 0.95]]),
        means=np.array([[0.1, 0.0], [-0.2, 0.3]]),
        covs=np.array([[[1.0, 0.3], [0.3, 1.0]], [[6.0, -2.0], [-2.0, 5.0]]]),
    )
    _, x = hmm.sample(truth, 15000, np.random.default_rng(13))
    fitted = hmm.fit(x, 2).params
    np.testing.assert_allclose(fitted.covs, truth.covs, atol=0.35)
    np.testing.assert_allclose(fitted.trans, truth.trans, atol=0.01)


def test_states_are_ordered_calm_to_turbulent():
    flipped = hmm.HMMParams(
        start=np.array([0.3, 0.7]),
        trans=np.array([[0.92, 0.08], [0.03, 0.97]]),
        means=np.array([[-0.10], [0.05]]),
        covs=np.array([[[4.0]], [[0.5]]]),
    )
    ordered = hmm.sort_states(flipped)
    truth = two_state()
    np.testing.assert_array_equal(ordered.trans, truth.trans)
    np.testing.assert_array_equal(ordered.covs, truth.covs)
    np.testing.assert_array_equal(ordered.start, truth.start)


def test_stationary_distribution_and_prediction():
    params = two_state()
    pi = params.stationary()
    np.testing.assert_allclose(pi @ params.trans, pi, atol=1e-12)
    np.testing.assert_allclose(pi, [0.08 / 0.11, 0.03 / 0.11], atol=1e-12)
    start = np.array([[1.0, 0.0]])
    np.testing.assert_allclose(hmm.predict_probs(start, params.trans, 2), start @ params.trans @ params.trans)
    np.testing.assert_allclose(hmm.predict_probs(start, params.trans, 5000), [pi], atol=1e-9)


def test_variance_floor_stops_a_regime_collapsing():
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    x[::40] = 0.0  # repeated identical values invite a zero-variance regime
    result = hmm.fit(x, 3)
    assert (result.params.covs[:, 0, 0] >= 1e-4 * x.var() - 1e-15).all()
    assert np.isfinite(result.log_likelihood)


def student_truth():
    return hmm.HMMParams(
        start=np.array([0.7, 0.3]),
        trans=np.array([[0.985, 0.015], [0.04, 0.96]]),
        means=np.array([[0.05], [-0.10]]),
        covs=np.array([[[0.5]], [[4.0]]]),
        dof=4.0,
    )


def test_student_density_matches_scipy():
    from scipy import stats

    x = np.array([-3.0, 0.2, 7.5])
    got = hmm.log_emission(x, np.array([[0.5]]), np.array([[[2.0]]]), dof=5.0)[:, 0]
    want = stats.t.logpdf(x, df=5.0, loc=0.5, scale=np.sqrt(2.0))
    np.testing.assert_allclose(got, want, atol=1e-12)
    cov = np.array([[2.0, 0.6], [0.6, 1.0]])
    points = np.array([[0.3, -1.0], [4.0, 2.0]])
    got = hmm.log_emission(points, np.array([[0.1, 0.2]]), cov[None], dof=6.0)[:, 0]
    want = stats.multivariate_t.logpdf(points, loc=[0.1, 0.2], shape=cov, df=6.0)
    np.testing.assert_allclose(got, want, atol=1e-10)


def test_student_matches_brute_force():
    params = student_truth()
    _, x = hmm.sample(params, 9, np.random.default_rng(3))
    log_lik, smoothed, path = brute_force(x, params)
    assert hmm.log_likelihood(x, params) == pytest.approx(log_lik, abs=1e-10)
    np.testing.assert_allclose(hmm.smooth_probs(x, params), smoothed, atol=1e-10)
    np.testing.assert_array_equal(hmm.viterbi(x, params), path)


def test_student_em_is_monotone_and_recovers_parameters():
    truth = student_truth()
    _, x = hmm.sample(truth, 30000, np.random.default_rng(21))
    result = hmm.fit(x, 2, emission="student")
    assert (np.diff(result.log_likelihoods) >= -1e-6).all()
    fitted = result.params
    assert fitted.dof == pytest.approx(truth.dof, abs=0.6)
    np.testing.assert_allclose(np.sqrt(fitted.covs[:, 0, 0]), np.sqrt(truth.covs[:, 0, 0]), rtol=0.08)
    np.testing.assert_allclose(np.diag(fitted.trans), np.diag(truth.trans), atol=0.01)
    np.testing.assert_allclose(fitted.covariances(), fitted.covs * fitted.dof / (fitted.dof - 2))
    assert result.log_likelihood > hmm.fit(x, 2).log_likelihood


def test_student_regimes_flip_less_on_fat_tailed_data():
    truth = student_truth()
    states, x = hmm.sample(truth, 20000, np.random.default_rng(22))
    switches = lambda path: int((np.diff(path) != 0).sum())
    gaussian = hmm.fit(x, 2).params
    student = hmm.fit(x, 2, emission="student").params
    true_switches = switches(states)
    gaussian_switches = switches(hmm.filter_probs(x, gaussian).argmax(axis=1))
    student_switches = switches(hmm.filter_probs(x, student).argmax(axis=1))
    assert student_switches < 0.6 * gaussian_switches
    assert abs(student_switches - true_switches) < abs(gaussian_switches - true_switches)


def test_unknown_emission_is_refused():
    with pytest.raises(ValueError):
        hmm.fit(np.zeros(10), 2, emission="laplace")
