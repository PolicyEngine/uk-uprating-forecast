"""Synthetic targets for REGISTRATION.md, Fitting and Checks before any fit."""

import numpy as np
import pytest
from scipy.stats import norm, t

from uprating_model.diagnostics import convergence_gate, diagnostics, quantile_mcse
from uprating_model.sampler import extend, fit_streams, run


def test_fit_streams():
    seed = [101, 202, 303]
    expected = np.random.SeedSequence(seed).spawn(5)
    for rng, child in zip(fit_streams(seed), expected, strict=True):
        np.testing.assert_array_equal(rng.random(10), np.random.default_rng(child).random(10))


def _check_target(fit, mu, scale, marginal, correlation):
    """Check the registered gate and symmetric targets' known marginal moments."""
    draws = fit.draws
    assert fit.kept == 100_000 and fit.thin == 40
    assert draws.shape == (4, 2500, len(mu))
    names = [f"x{j}" for j in range(len(mu))]
    diag = diagnostics(draws, names)
    assert convergence_gate(diag, fit.accept), (diag, fit.accept)

    for j, name in enumerate(names):
        x = draws[:, :, j]
        for p in (0.05, 0.5, 0.95):
            expected = mu[j] + scale[j] * marginal.ppf(p)
            error = abs(np.quantile(x, p) - expected)
            key = "ess_bulk" if p == 0.5 else "ess_tail"
            for se in (quantile_mcse(x, p), quantile_mcse(x, p, ess=diag[name][key])):
                assert error <= 4 * se, (name, p, error, se)
                if p == 0.5:  # Both targets have mean equal to median.
                    assert abs(x.mean() - mu[j]) <= 4 * se, (name, x.mean(), se)

    # Check cross-moments too, in units of the marginal standard deviations.
    z = (draws.reshape(-1, len(mu)) - mu) / (scale * marginal.std())
    np.testing.assert_allclose(np.cov(z.T), correlation, atol=0.12, rtol=0)


def test_correlated_gaussian_and_exact_continuation():
    d = 10
    mu = np.linspace(-1, 1, d)
    scale = np.linspace(0.75, 1.25, d)
    correlation = 0.65 ** np.abs(np.subtract.outer(np.arange(d), np.arange(d)))
    precision = np.linalg.inv(correlation)

    def logpost(x):
        z = (x - mu) / scale
        return -0.5 * ((z @ precision) * z).sum(axis=1)

    start_rng, *rngs = fit_streams([d])
    starts = mu + 2 * scale * start_rng.standard_normal((4, d))
    fit = run(logpost, starts, rngs)
    _check_target(fit, mu, scale, norm, correlation)

    # Split between stored draws and inside a block of random numbers.
    start_rng, *rngs = fit_streams([d])
    repeat_starts = mu + 2 * scale * start_rng.standard_normal((4, d))
    np.testing.assert_array_equal(repeat_starts, starts)
    repeat = run(logpost, repeat_starts, rngs, kept=49_973)
    np.testing.assert_array_equal(repeat.draws, fit.draws[:, :49_973 // 40])
    repeat = extend(repeat, 50_027)
    np.testing.assert_array_equal(repeat.draws, fit.draws)
    np.testing.assert_array_equal(repeat.accept, fit.accept)


def test_multivariate_student_t():
    d = 17
    mu = np.linspace(-1, 1, d)
    scale = np.linspace(0.75, 1.25, d)

    def logpost(x):
        z = (x - mu) / scale
        return -0.5 * (5 + d) * np.log1p((z * z).sum(axis=1) / 5)

    start_rng, *rngs = fit_streams([d])
    starts = mu + 2 * scale * start_rng.standard_normal((4, d))
    fit = run(logpost, starts, rngs)
    _check_target(fit, mu, scale, t(5), np.eye(d))


def test_batched_calls_and_kept_acceptance():
    calls = 0

    def logpost(x):
        nonlocal calls
        calls += 1
        assert x.shape == (4, 3)
        return np.where(np.abs(x).max(axis=1) <= 0.005, 0.0, -np.inf)

    _, *rngs = fit_streams([30])
    starts = np.zeros((4, 3))
    fit = run(logpost, starts, rngs, adapt=0, kept=50, thin=1)
    extend(fit, 70)
    assert calls == 1 + 120
    assert np.all(np.abs(fit.draws) <= 0.005)
    moved = np.diff(fit.draws, axis=1, prepend=starts[:, None]) != 0
    np.testing.assert_array_equal(fit.accept, moved.any(axis=2).mean(axis=1))


def test_chains_share_one_pooled_covariance():
    from uprating_model import sampler

    cov = np.array([[1.0, 0.8, 0.0], [0.8, 1.0, 0.3], [0.0, 0.3, 2.0]])
    precision = np.linalg.inv(cov)

    def logpost(x):
        return -0.5 * np.einsum("ci,ij,cj->c", x, precision, x)

    theta = np.zeros((4, 3))
    rngs = fit_streams([33])[1:]
    factors = sampler._adapt(logpost, theta, logpost(theta), rngs, 20000, 0.234)
    shapes = factors / factors[:, :1, :1]
    np.testing.assert_allclose(shapes, np.broadcast_to(shapes[0], shapes.shape))
    learned = factors[0] @ factors[0].T
    learned *= cov[0, 0] / learned[0, 0]
    np.testing.assert_allclose(learned, cov, atol=0.25)


def test_adaptation_drops_a_distant_start():
    from uprating_model import diagnostics

    def logpost(x):
        return -0.5 * (x * x).sum(axis=1)

    starts = np.zeros((4, 6))
    starts[0] = 40.0
    fit = run(logpost, starts, fit_streams([34])[1:], adapt=3000, kept=6000, thin=1)
    worst = max(d["rhat"] for d in diagnostics.diagnostics(fit.draws, list("abcdef")).values())
    assert worst < 1.02
    assert np.all((fit.accept > 0.15) & (fit.accept < 0.4))


def test_frozen_scale_is_the_mean_over_the_last_twentieth(monkeypatch):
    from uprating_model import sampler

    factors = []
    cholesky = np.linalg.cholesky

    def record(matrix):
        factors.append(cholesky(matrix))
        return factors[-1]

    monkeypatch.setattr(sampler.np.linalg, "cholesky", record)
    theta = np.zeros((4, 2))
    rngs = fit_streams([35])[1:]
    flat = lambda x: np.zeros(len(x))  # every proposal is accepted
    frozen = sampler._adapt(flat, theta, flat(theta), rngs, 60, 0.234)
    # One covariance update, at proposal 50 (the last allowed is 60 - 6 = 54);
    # the log scale is averaged after proposals 58, 59 and 60.
    assert len(factors) == 1
    log_scales = [np.log(2.38 / np.sqrt(2)) + (1 - 0.234) * sum(k ** -0.6 for k in range(1, t + 1))
                  for t in (58, 59, 60)]
    expected = np.exp(np.mean(log_scales))
    np.testing.assert_allclose(frozen, expected * factors[0][None].repeat(4, axis=0), rtol=1e-12)


@pytest.mark.parametrize("adapt, updates", [(54, 0), (55, 1)])
def test_each_chain_freezes_its_own_mean_scale(monkeypatch, adapt, updates):
    """Item 5: own log scales, step t^-0.6, mean over the last floor(A/10) - floor(A/20)."""
    from uprating_model import sampler

    factors = []
    cholesky = np.linalg.cholesky

    def record(matrix):
        factors.append(cholesky(matrix))
        return factors[-1]

    probability = np.array([0.1, 0.2, 0.3, 0.5])
    monkeypatch.setattr(sampler.np.linalg, "cholesky", record)
    monkeypatch.setattr(sampler, "_step", lambda logpost, theta, logp, jump, log_u:
                        (np.zeros(len(theta), bool), np.log(probability)))
    theta = np.zeros((4, 2))
    frozen = sampler._adapt(None, theta, np.zeros(4), fit_streams([36])[1:], adapt, 0.234)
    # A = 54: the last update would be at 49, so none; A = 55: one, at 50.
    # Either way the last floor(A/10) - floor(A/20) = 3 proposals are averaged.
    assert len(factors) == updates
    factor = factors[-1] if updates else 0.002 * np.eye(2)
    for c, p in enumerate(probability):
        log_scales = [np.log(2.38 / np.sqrt(2)) + (p - 0.234) * sum(k ** -0.6 for k in range(1, t + 1))
                      for t in range(adapt - 2, adapt + 1)]
        np.testing.assert_allclose(frozen[c], np.exp(np.mean(log_scales)) * factor, rtol=1e-12)


def test_chains_after_the_freeze_run_on_their_own_streams():
    def logpost(x):
        return -0.5 * (x * x).sum(axis=1)

    starts = np.zeros((4, 5))
    a = run(logpost, starts, fit_streams([31])[1:], adapt=10, kept=300, thin=1)
    starts[0] = 2
    b = run(logpost, starts, fit_streams([31])[1:], adapt=10, kept=300, thin=1)
    # The first covariance update, which pools the chains, comes at proposal 50, after these 10.
    assert not np.array_equal(a.draws[0], b.draws[0])
    np.testing.assert_array_equal(a.draws[1:], b.draws[1:])
    np.testing.assert_array_equal(a.accept[1:], b.accept[1:])


def test_invalid_starts():
    _, *rngs = fit_streams([32])
    with pytest.raises(ValueError, match="finite"):
        run(lambda x: np.full(len(x), -np.inf), np.zeros((4, 3)), rngs)
    with pytest.raises(ValueError, match="per chain"):
        run(lambda x: np.zeros(len(x)), np.zeros((3, 3)), rngs)
