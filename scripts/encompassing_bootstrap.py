#!/usr/bin/env python3
"""Compare bootstraps for the encompassing regression on synthetic data (REGISTRATION.md, A2 and A2M).

No outturn or forecast is read, and the covariance is stylised. docs/score_choices.md cites the output.

Each resample draws circular blocks of three target years, the last cut to length.
A: yearwise estimating equations with multiplicities and W = inv(C) fixed (can be singular).
B: refit on the resampled blocks; C kept inside a block, blocks independent.
W: refit with precision sqrt(c) W sqrt(c) (positive semi-definite; counts of one give the estimate).
S: score bootstrap, full information matrix fixed.
"""
import numpy as np

from uprating_model.inference import CELLS

T = CELLS.sum(1); YEARS = np.unique(T); n = len(YEARS)
P0 = np.linalg.inv(0.25 + 0.0625 * np.eye(4)); b0 = P0 @ np.full(4, 0.5)
D = np.eye(4)[CELLS[:, 1] - 1]
REPS, B = 300, 2000

X = np.array([1., 4.]); V = np.array([[1, -.45], [-.45, 1]])
print("two-cell counterexample, scheme A's precision:", 3.2 + sum(c * X @ V[:, t] * X[t] for t, c in enumerate((4, 0))))

def cov(phi, own):
    """Shared calendar-year AR errors, as in the registered C."""
    C = np.array([[(phi ** (T[i] + T[j] - 2 * np.arange(max(CELLS[i, 0], CELLS[j, 0]), min(T[i], T[j]) + 1))).sum()
                   for j in range(52)] for i in range(52)])
    return C + own * np.eye(52)

def solve(M, m):
    return np.linalg.solve(M, m[..., None])[..., 0]

def study(phi, own, tau, flat, rng):
    C = cov(phi, own); L = np.linalg.cholesky(C); W = np.linalg.inv(C)
    prior, rhs = (P0 * 1e-6, b0 * 1e-6) if flat else (P0, b0)
    hit = dict.fromkeys("ABWS", 0.); width = dict.fromkeys("ABWS", 0.); bad = 0
    blocks = [[np.flatnonzero(np.isin(T, YEARS[(s + np.arange(k)) % n])) for s in range(n)] for k in (3, n - 15)]
    inv = [[np.linalg.inv(C[np.ix_(r, r)]) for r in row] for row in blocks]
    year = np.searchsorted(YEARS, T)
    for _ in range(REPS):
        beta = 0.5 + 0.5 * rng.normal() + 0.25 * rng.normal(size=4)
        delta = tau * rng.normal(size=52) * np.where(np.isin(T, (2021, 2022, 2023)), 4, 1)
        X = D * delta[:, None]; r = X @ beta + L @ rng.normal(size=52)
        starts = rng.integers(0, n, size=(B, 6))
        seq = ((starts[..., None] + np.arange(3)) % n).reshape(B, -1)[:, :n]
        c = (seq[..., None] == np.arange(n)).sum(1)
        A = np.array([X.T @ W[:, year == y] @ X[year == y] for y in range(n)])
        a = np.array([X.T @ W[:, year == y] @ r[year == y] for y in range(n)])
        M = prior + np.einsum("bt,tij->bij", c, A)
        bad += (np.linalg.eigvalsh((M + M.swapaxes(1, 2)) / 2)[:, 0] <= 0).mean() / REPS
        draws = {"A": solve(M, rhs + c @ a)}
        F = [np.array([X[q].T @ v @ X[q] for q, v in zip(*z)]) for z in zip(blocks, inv)]
        f = [np.array([X[q].T @ v @ r[q] for q, v in zip(*z)]) for z in zip(blocks, inv)]
        draws["B"] = solve(prior + F[0][starts[:, :5]].sum(1) + F[1][starts[:, 5]],
                           rhs + f[0][starts[:, :5]].sum(1) + f[1][starts[:, 5]])
        # Pairs of target years: precision sum_{s,t} sqrt(c_s c_t) X_s' W_st X_t.
        P = np.array([[X[year == s].T @ W[np.ix_(year == s, year == t)] @ X[year == t] for t in range(n)] for s in range(n)])
        p = np.array([[X[year == s].T @ W[np.ix_(year == s, year == t)] @ r[year == t] for t in range(n)] for s in range(n)])
        g = np.sqrt(c); G = g[:, :, None] * g[:, None]
        draws["W"] = solve(prior + np.einsum("bst,stij->bij", G, P), rhs + np.einsum("bst,sti->bi", G, p))
        full = prior + X.T @ W @ X; point = np.linalg.solve(full, rhs + X.T @ W @ r)
        draws["S"] = point + solve(np.broadcast_to(full, (B, 4, 4)), (c - 1) @ (a - A @ point))
        for key, d in draws.items():
            lo, hi = np.percentile(d, [5, 95], axis=0)
            hit[key] += ((lo <= beta) & (beta <= hi)).mean() / REPS; width[key] += (hi - lo).mean() / REPS
    print(f"phi {phi} own {own} tau {tau} {'flat ' if flat else ''}prior | indefinite A {bad:.4f} | 90% coverage (width) "
          + "  ".join(f"{k} {hit[k]:.3f} ({width[k]:.2f})" for k in "ABWS"), flush=True)

rng = np.random.default_rng(7)
for setting in ((.6, .3, 1, 0), (.6, .3, 1, 1), (.3, .3, 1, 0), (.85, .1, 1, 0), (.6, .3, .4, 0), (.6, .3, 2.5, 0)):
    study(*setting, rng)
