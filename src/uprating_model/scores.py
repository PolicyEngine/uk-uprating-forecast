"""Proper scores (REGISTRATION.md, Scores)."""

import numpy as np

from . import seeds

N_PERMUTATIONS = 10


def permutations(n):
    """The power simulation's ten fixed permutations of n draws (REGISTRATION.md, Scores).

    Row j is permutation j from SeedSequence([20261130, j]) (Software and seeds).
    """
    return np.stack([
        np.random.default_rng(np.random.SeedSequence(seeds.permutation(j))).permutation(n)
        for j in range(N_PERMUTATIONS)
    ])


def energy_score(X, y, perms):
    """Bivariate energy score with the permutation second term (REGISTRATION.md, Scores).

    X is (..., N, 2) draws, y (..., 2) the outturn and perms (J, N). Return
    (...,): the mean of |X_i - y| less half the mean over permutations of the
    mean of |X_i - X_perm(i)|.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    perms = np.asarray(perms)
    if X.ndim < 2 or X.shape[-1] != 2 or y.shape != X.shape[:-2] + (2,):
        raise ValueError("expected X (..., N, 2) and y (..., 2)")
    if perms.ndim != 2 or perms.shape[1] != X.shape[-2]:
        raise ValueError("expected perms (J, N) over the draw axis")
    first = np.linalg.norm(X - y[..., None, :], axis=-1).mean(axis=-1)
    second = np.mean(
        [np.linalg.norm(X - X[..., p, :], axis=-1).mean(axis=-1) for p in perms], axis=0)
    return first - 0.5 * second
