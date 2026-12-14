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


def test_chains_adapt_independently():
    def logpost(x):
        return -0.5 * (x * x).sum(axis=1)

    starts = np.zeros((4, 5))
    a = run(logpost, starts, fit_streams([31])[1:], adapt=500, kept=300, thin=1)
    starts[0] = 2
    b = run(logpost, starts, fit_streams([31])[1:], adapt=500, kept=300, thin=1)
    assert not np.array_equal(a.draws[0], b.draws[0])
    np.testing.assert_array_equal(a.draws[1:], b.draws[1:])
    np.testing.assert_array_equal(a.accept[1:], b.accept[1:])


def test_invalid_starts():
    _, *rngs = fit_streams([32])
    with pytest.raises(ValueError, match="finite"):
        run(lambda x: np.full(len(x), -np.inf), np.zeros((4, 3)), rngs)
    with pytest.raises(ValueError, match="per chain"):
        run(lambda x: np.zeros(len(x)), np.zeros((3, 3)), rngs)
