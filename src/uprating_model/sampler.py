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


BLOCK = 50
"""Proposals between updates of the shared adaptive covariance."""


def _adapt(logpost, theta, logp, chain_rngs, adapt, target):
    """Tune the chains and return their frozen scaled factors (REGISTRATION.md, Fitting).

    Start with factor 0.002 I on the unconstrained scale. From proposal 2d
    onwards, after every BLOCK proposals up to proposal adapt - floor(adapt/10),
    replace the factor that all chains share with the Cholesky factor of the
    sample covariance of every chain's states, pooled, over the latest quarter
    of the adaptation so far (states floor(3t/4) to t, repeats included),
    shrunk towards 1e-3 I with weight 5/(n + 5) for n pooled states. Each chain
    tunes its own log scale by Robbins-Monro with step t^-0.6, so the final
    tenth tunes it to the frozen covariance alone, and freezes it at its mean
    over the second half of that final tenth. Pooling the chains (inter-chain
    adaptation, Craiu, Rosenthal and Yang 2009) and the recent window keep the
    starting transient out of the frozen proposal. The ridge only enters the
    factorisation.
    """
    chains, d = theta.shape
    history = np.empty((adapt + 1, chains, d))
    history[0] = theta
    ridge = 1e-10 * np.eye(d)
    factor = 0.002 * np.eye(d)
    log_scale = np.full(chains, np.log(2.38 / np.sqrt(d)))
    epsilon, log_u = _noise(chain_rngs, adapt, d)
    last_update = adapt - adapt // 10
    average_after = last_update + (adapt - last_update) // 2
    total = np.zeros(chains)
    for t in range(1, adapt + 1):
        jump = (epsilon[t - 1] @ factor.T) * np.exp(log_scale)[:, None]
        _, log_ratio = _step(logpost, theta, logp, jump, log_u[t - 1])
        probability = np.exp(np.minimum(0.0, log_ratio))
        log_scale += t ** -0.6 * (probability - target)
        history[t] = theta
        if t > average_after:
            total += log_scale
        if t >= 2 * d and t % BLOCK == 0 and t <= last_update:
            pooled = history[3 * t // 4:t + 1].reshape(-1, d)
            n = len(pooled)
            covariance = np.atleast_2d(np.cov(pooled, rowvar=False))
            shrunk = n / (n + 5) * covariance + 1e-3 * 5 / (n + 5) * np.eye(d)
            factor = np.linalg.cholesky(shrunk + ridge)
    if adapt > average_after:
        log_scale = total / (adapt - average_after)
    return factor[None] * np.exp(log_scale)[:, None, None]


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
