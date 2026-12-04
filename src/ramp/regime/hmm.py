"""Hidden Markov model with Gaussian or Student-t regimes, written from scratch.

The market is assumed to be in one of ``K`` hidden regimes each day. A regime
has its own mean and covariance of the observed features, and the regime
follows a Markov chain. With ``dof`` set, each regime is a Student-t
distribution with that many degrees of freedom. Its fat tails let a calm
regime absorb an occasional large move without the model switching regime.
The module gives

  filter_probs    P(regime today | data up to today), the only quantity a
                  trading rule may use
  smooth_probs    P(regime on day t | all data), for looking back
  viterbi         the single most likely regime path
  fit             maximum likelihood by Baum-Welch (EM)

The recursions use scaling: the forward vector is normalised to sum to one
at every step, and the logs of the normalisers add up to the log likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

LOG_2PI = np.log(2.0 * np.pi)
DOF_BOUNDS = (2.1, 200.0)


@dataclass(frozen=True)
class HMMParams:
    start: np.ndarray  # (K,) regime probabilities before the first observation
    trans: np.ndarray  # (K, K) trans[i, j] = P(next = j | now = i)
    means: np.ndarray  # (K, D)
    covs: np.ndarray   # (K, D, D) covariance, or the scale matrix when dof is set
    dof: float | None = None  # degrees of freedom shared by all regimes

    @property
    def n_states(self) -> int:
        return len(self.start)

    def covariances(self) -> np.ndarray:
        """Covariance of each regime. For a t regime this is wider than the scale."""
        if self.dof is None:
            return self.covs
        return self.covs * self.dof / (self.dof - 2.0)

    def stationary(self) -> np.ndarray:
        """Long-run share of time spent in each regime."""
        values, vectors = np.linalg.eig(self.trans.T)
        vector = np.real(vectors[:, np.argmax(np.real(values))])
        return vector / vector.sum()


def _as_2d(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[:, None] if x.ndim == 1 else x


def _distances(x: np.ndarray, means: np.ndarray, covs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Squared Mahalanobis distance to every regime, and each log determinant."""
    n = len(x)
    squared = np.empty((n, len(means)))
    log_det = np.empty(len(means))
    for k, (mean, cov) in enumerate(zip(means, covs)):
        chol = np.linalg.cholesky(cov)
        z = np.linalg.solve(chol, (x - mean).T)
        squared[:, k] = (z * z).sum(axis=0)
        log_det[k] = 2.0 * np.log(np.diag(chol)).sum()
    return squared, log_det


def _log_density(squared: np.ndarray, log_det: np.ndarray, d: int, dof: float | None) -> np.ndarray:
    if dof is None:
        return -0.5 * (d * LOG_2PI + log_det + squared)
    constant = gammaln((dof + d) / 2.0) - gammaln(dof / 2.0) - 0.5 * d * np.log(dof * np.pi)
    return constant - 0.5 * log_det - 0.5 * (dof + d) * np.log1p(squared / dof)


def log_emission(x, means: np.ndarray, covs: np.ndarray, dof: float | None = None) -> np.ndarray:
    """Log density of every observation under every regime, shape (T, K)."""
    x = _as_2d(x)
    squared, log_det = _distances(x, means, covs)
    return _log_density(squared, log_det, x.shape[1], dof)


def _scaled_emission(log_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Emission densities divided by their row maximum, to avoid underflow."""
    offset = log_b.max(axis=1)
    return np.exp(log_b - offset[:, None]), offset


def _forward(b: np.ndarray, start: np.ndarray, trans: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scaled forward pass. Returns filtered probabilities and normalisers."""
    n, k = b.shape
    alpha = np.empty((n, k))
    scale = np.empty(n)
    prior = start
    for t in range(n):
        a = prior * b[t]
        s = a.sum()
        a /= s
        alpha[t] = a
        scale[t] = s
        prior = a @ trans
    return alpha, scale


def _backward(b: np.ndarray, trans: np.ndarray, scale: np.ndarray) -> np.ndarray:
    n, k = b.shape
    beta = np.empty((n, k))
    beta[-1] = 1.0
    for t in range(n - 2, -1, -1):
        beta[t] = trans @ (b[t + 1] * beta[t + 1]) / scale[t + 1]
    return beta


def log_likelihood(x, params: HMMParams) -> float:
    b, offset = _scaled_emission(log_emission(x, params.means, params.covs, params.dof))
    _, scale = _forward(b, params.start, params.trans)
    return float(np.log(scale).sum() + offset.sum())


def filter_probs(x, params: HMMParams) -> np.ndarray:
    """P(regime at t | observations up to and including t), shape (T, K)."""
    b, _ = _scaled_emission(log_emission(x, params.means, params.covs, params.dof))
    alpha, _ = _forward(b, params.start, params.trans)
    return alpha


def smooth_probs(x, params: HMMParams) -> np.ndarray:
    """P(regime at t | every observation), shape (T, K)."""
    b, _ = _scaled_emission(log_emission(x, params.means, params.covs, params.dof))
    alpha, scale = _forward(b, params.start, params.trans)
    return alpha * _backward(b, params.trans, scale)


def predict_probs(filtered: np.ndarray, trans: np.ndarray, horizon: int = 1) -> np.ndarray:
    """Regime probabilities ``horizon`` steps after each filtered row."""
    return filtered @ np.linalg.matrix_power(trans, horizon)


def viterbi(x, params: HMMParams) -> np.ndarray:
    """Most likely regime path."""
    log_b = log_emission(x, params.means, params.covs, params.dof)
    with np.errstate(divide="ignore"):
        log_trans = np.log(params.trans)
        score = np.log(params.start) + log_b[0]
    n, k = log_b.shape
    back = np.zeros((n, k), dtype=int)
    for t in range(1, n):
        step = score[:, None] + log_trans
        back[t] = step.argmax(axis=0)
        score = step.max(axis=0) + log_b[t]
    path = np.empty(n, dtype=int)
    path[-1] = score.argmax()
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def sort_states(params: HMMParams) -> HMMParams:
    """Order regimes from calm to turbulent by total variance.

    EM can return the regimes in any order. Fixing the order makes regime 0
    mean the same thing after every refit.
    """
    order = np.argsort([np.trace(c) for c in params.covs], kind="stable")
    return HMMParams(
        start=params.start[order],
        trans=params.trans[np.ix_(order, order)],
        means=params.means[order],
        covs=params.covs[order],
        dof=params.dof,
    )


def initial_params(x, n_states: int, stay: float = 0.98, window: int = 21) -> HMMParams:
    """A deterministic starting point for EM.

    Days are ranked by how volatile the surrounding ``window`` days were and
    cut into ``n_states`` equal groups. Each group gives one regime's mean and
    covariance. Regimes start out persistent.
    """
    x = _as_2d(x)
    n, d = x.shape
    centred = x - x.mean(axis=0)
    energy = (centred / x.std(axis=0)) ** 2
    energy = energy.sum(axis=1)
    kernel = np.ones(window) / window
    local = np.convolve(energy, kernel, mode="same")
    edges = np.quantile(local, np.linspace(0, 1, n_states + 1))
    group = np.clip(np.searchsorted(edges, local, side="right") - 1, 0, n_states - 1)
    means = np.empty((n_states, d))
    covs = np.empty((n_states, d, d))
    for k in range(n_states):
        members = x[group == k]
        means[k] = members.mean(axis=0)
        covs[k] = np.atleast_2d(np.cov(members.T))
    trans = np.full((n_states, n_states), (1.0 - stay) / max(n_states - 1, 1))
    np.fill_diagonal(trans, stay)
    return HMMParams(np.full(n_states, 1.0 / n_states), trans, means, covs)


@dataclass(frozen=True)
class FitResult:
    params: HMMParams
    log_likelihoods: list[float]
    converged: bool

    @property
    def log_likelihood(self) -> float:
        return self.log_likelihoods[-1]

    @property
    def iterations(self) -> int:
        return len(self.log_likelihoods)


def fit(
    x,
    n_states: int = 2,
    init: HMMParams | None = None,
    max_iter: int = 500,
    tol: float = 1e-7,
    min_var_ratio: float = 1e-4,
    emission: str = "gaussian",
    dof_init: float = 8.0,
) -> FitResult:
    """Baum-Welch.

    Each pass computes the regime probabilities given the current parameters
    (E step) and then re-estimates the parameters as weighted averages
    (M step). The log likelihood never falls from one pass to the next.
    Passes stop when its relative gain drops below ``tol``.

    ``min_var_ratio`` puts a floor under every regime variance, as a fraction
    of the overall variance. Without it a regime can collapse onto a single
    observation and the likelihood runs off to infinity.

    With ``emission="student"`` each regime is a Student-t distribution. A t
    variable is a Gaussian whose variance is itself random, so the M step
    stays a weighted average: observations far from a regime's centre get a
    lower weight ``u``. The degrees of freedom are shared by all regimes and
    are updated by a one-dimensional search each pass.
    """
    if emission not in ("gaussian", "student"):
        raise ValueError("emission must be 'gaussian' or 'student'")
    x = _as_2d(x)
    n, d = x.shape
    params = init if init is not None else initial_params(x, n_states)
    if emission == "student" and params.dof is None:
        params = HMMParams(params.start, params.trans, params.means, params.covs, dof_init)
    floor = min_var_ratio * np.var(x, axis=0)
    history: list[float] = []
    converged = False
    for _ in range(max_iter):
        squared, log_det = _distances(x, params.means, params.covs)
        b, offset = _scaled_emission(_log_density(squared, log_det, d, params.dof))
        alpha, scale = _forward(b, params.start, params.trans)
        beta = _backward(b, params.trans, scale)
        history.append(float(np.log(scale).sum() + offset.sum()))
        if len(history) > 1 and history[-1] - history[-2] <= tol * abs(history[-2]):
            converged = True
            break

        gamma = alpha * beta
        # Expected number of moves from regime i to regime j.
        xi = (alpha[:-1].T @ (b[1:] * beta[1:] / scale[1:, None])) * params.trans

        weight = gamma.sum(axis=0)
        dof = params.dof
        # Down-weight outliers under a t regime. All ones for a Gaussian.
        pull = gamma if dof is None else gamma * (dof + d) / (dof + squared)
        means = (pull.T @ x) / pull.sum(axis=0)[:, None]
        covs = np.empty((n_states, d, d))
        for k in range(n_states):
            centred = x - means[k]
            cov = (centred * pull[:, k, None]).T @ centred / weight[k]
            cov[np.diag_indices(d)] = np.maximum(np.diag(cov), floor)
            covs[k] = cov
        if dof is not None:
            new_squared, new_log_det = _distances(x, means, covs)

            def loss(value: float) -> float:
                return -float((gamma * _log_density(new_squared, new_log_det, d, value)).sum())

            dof = float(minimize_scalar(loss, bounds=DOF_BOUNDS, method="bounded", options={"xatol": 1e-3}).x)
        params = HMMParams(
            start=gamma[0] / gamma[0].sum(),
            trans=xi / xi.sum(axis=1, keepdims=True),
            means=means,
            covs=covs,
            dof=dof,
        )
    return FitResult(sort_states(params), history, converged)


def sample(params: HMMParams, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw a regime path and observations from the model."""
    k, d = params.means.shape
    states = np.empty(n, dtype=int)
    x = np.empty((n, d))
    state = rng.choice(k, p=params.start)
    for t in range(n):
        if t:
            state = rng.choice(k, p=params.trans[state])
        states[t] = state
        x[t] = rng.multivariate_normal(np.zeros(d), params.covs[state])
    if params.dof is not None:
        # A t draw is a Gaussian draw divided by the root of a scaled chi-square.
        x /= np.sqrt(rng.chisquare(params.dof, n) / params.dof)[:, None]
    return states, x + params.means[states]
