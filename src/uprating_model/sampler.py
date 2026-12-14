"""Adaptive random-walk Metropolis for REGISTRATION.md, Fitting."""

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np


def fit_streams(seed_ints):
    """Spawn one start stream then four chain streams (REGISTRATION.md, Software and seeds)."""
    return [np.random.default_rng(seed) for seed in np.random.SeedSequence(seed_ints).spawn(5)]


@dataclass
class Result:
    """Thinned draws and a live continuation for REGISTRATION.md, Checks before any fit."""

    draws: np.ndarray
    kept: int
    thin: int
    _accepted: np.ndarray = field(repr=False)
    _samples: Iterator[tuple[np.ndarray, np.ndarray]] = field(repr=False)

    @property
    def accept(self):
        """Per-chain acceptance over all kept iterations (REGISTRATION.md, Fitting)."""
        return self._accepted / self.kept


def _noise(chain_rngs, n, d):
    """Draw independent innovations per chain (REGISTRATION.md, Software and seeds)."""
    epsilon = np.stack([rng.standard_normal((n, d)) for rng in chain_rngs], axis=1)
    u = np.stack([rng.random(n) for rng in chain_rngs], axis=1)
    return epsilon, np.log1p(-u)


def _step(logpost, theta, logp, jump, log_u):
    """Update all chains in place with one density call (REGISTRATION.md, Fitting)."""
    proposal = theta + jump
    proposed_logp = logpost(proposal)
    log_ratio = proposed_logp - logp
    moved = log_u < log_ratio
    np.copyto(theta, proposal, where=moved[:, None])
    np.copyto(logp, proposed_logp, where=moved)
    return moved, log_ratio


def _adapt(logpost, theta, logp, chain_rngs, adapt, target):
    """Tune each chain and return its frozen scaled factor (REGISTRATION.md, Fitting).

    Start with factor 0.002 I on the unconstrained scale so early proposals
    can span all directions before the switch. From proposal 2d onwards
    use the sample covariance of the initial state and all preceding
    adaptation states, including repeats. The ridge only enters the factorisation.
    """
    chains, d = theta.shape
    mean = theta.copy()
    scatter = np.zeros((chains, d, d))
    ridge = 1e-10 * np.eye(d)
    factor = np.broadcast_to(0.002 * np.eye(d), scatter.shape)
    log_scale = np.full(chains, np.log(2.38 / np.sqrt(d)))
    epsilon, log_u = _noise(chain_rngs, adapt, d)
    for t in range(1, adapt + 1):
        jump = np.einsum("cij,cj->ci", factor, epsilon[t - 1])
        jump *= np.exp(log_scale)[:, None]
        _, log_ratio = _step(logpost, theta, logp, jump, log_u[t - 1])
        probability = np.exp(np.minimum(0.0, log_ratio))
        log_scale += t ** -0.6 * (probability - target)

        delta = theta - mean
        mean += delta / (t + 1)
        scatter += delta[:, :, None] * (theta - mean)[:, None, :]
        if t + 1 >= 2 * d:
            factor = np.linalg.cholesky(scatter / t + ridge)
    return factor * np.exp(log_scale)[:, None, None]


def _frozen_samples(logpost, theta, logp, chain_rngs, factor):
    """Keep the unused part of a block across extensions (REGISTRATION.md, Checks before any fit)."""
    while True:
        epsilon, log_u = _noise(chain_rngs, 1000, theta.shape[1])
        jumps = np.einsum("cij,tcj->tci", factor, epsilon)
        for jump, u in zip(jumps, log_u):
            moved, _ = _step(logpost, theta, logp, jump, u)
            yield theta, moved


def run(logpost, starts, chain_rngs, adapt=20_000, kept=100_000, thin=40, target=0.234):
    """Run all chains together on the untruncated target (REGISTRATION.md, Fitting).

    logpost maps (chains, parameters) to one log density per chain. The returned
    Result has draws of shape (chains, kept // thin, parameters) and accept rates.
    The fit owns its chain streams for the duration of any extensions.
    """
    theta = np.array(starts, dtype=np.float64, copy=True)
    chain_rngs = tuple(chain_rngs)
    if theta.ndim != 2 or not theta.size or theta.shape[0] != len(chain_rngs):
        raise ValueError("expected one start vector per chain stream")
    if adapt < 0 or kept < 1 or thin < 1 or not 0 < target < 1:
        raise ValueError("invalid adaptation length, kept length, thinning interval or target")
    chains, d = theta.shape
    logp = np.array(logpost(theta), dtype=np.float64, copy=True)
    if logp.shape != (chains,) or not np.isfinite(logp).all():
        raise ValueError("expected one finite log density per starting point")
    factor = _adapt(logpost, theta, logp, chain_rngs, adapt, target)
    samples = _frozen_samples(logpost, theta, logp, chain_rngs, factor)
    result = Result(np.empty((chains, 0, d)), 0, thin, np.zeros(chains, dtype=np.int64), samples)
    return extend(result, kept)


def extend(result, extra_kept):
    """Append iterations in place and return the fit (REGISTRATION.md, Checks before any fit).

    Continue from the actual last states, even if the last iteration was not saved.
    """
    if extra_kept <= 0:
        raise ValueError("extra_kept must be positive")
    total = result.kept + extra_kept
    chains, saved, d = result.draws.shape
    draws = np.empty((chains, total // result.thin, d))
    draws[:, :saved] = result.draws
    for t in range(result.kept + 1, total + 1):
        theta, moved = next(result._samples)
        result._accepted += moved
        if t % result.thin == 0:
            draws[:, t // result.thin - 1] = theta
    result.draws = draws
    result.kept = total
    return result
