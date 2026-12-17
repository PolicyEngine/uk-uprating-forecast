"""Convergence, Monte Carlo error and draw selection for REGISTRATION.md.

The four convergence helpers follow PolicyEngine/uk-triple-lock at 87bb389,
src/triple_lock/b1_bayes.py.
"""

import numpy as np
from scipy.special import betaincinv, ndtr
from scipy.stats import norm, rankdata


def _split(x):
    """Split chains into equal halves (REGISTRATION.md, Fitting)."""
    n = x.shape[1] // 2
    return np.concatenate([x[:, :n], x[:, n:2 * n]])


def _rank_normal(x):
    """Rank-normalise the pooled draws (REGISTRATION.md, Fitting)."""
    r = rankdata(x, method="average").reshape(x.shape)
    return norm.ppf((r - 0.375) / (x.size + 0.25))


def _rhat(x):
    """Compare within- and between-chain variation (REGISTRATION.md, Fitting)."""
    n = x.shape[1]
    w = x.var(axis=1, ddof=1).mean()
    b = n * x.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * w + b / n) / w)) if w > 0 else float("nan")


def _ess(x):
    """Estimate ESS using the initial positive, monotone sequence (REGISTRATION.md, Fitting)."""
    m, n = x.shape
    c = x - x.mean(axis=1, keepdims=True)
    f = np.fft.rfft(c, 2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), 2 * n, axis=1)[:, :n] / n
    w = (acov[:, 0] * n / (n - 1)).mean()
    var_plus = w * (n - 1) / n + (x.mean(axis=1).var(ddof=1) if m > 1 else 0.0)
    if not var_plus > 0:
        return float("nan")
    rho = 1 - (w - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0
    pairs = rho[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1)
    stop = np.flatnonzero(pairs <= 0)
    pairs = pairs[: stop[0]] if len(stop) else pairs
    pairs = np.minimum.accumulate(pairs)
    tau = max(-1 + 2 * pairs.sum(), 1 / np.log10(m * n))
    return float(m * n / tau)


def diagnostics(draws, names):
    """Return split R-hat and bulk and tail ESS by parameter (REGISTRATION.md, Fitting)."""
    draws = np.asarray(draws, dtype=np.float64)
    if draws.ndim != 3 or draws.shape[-1] != len(names):
        raise ValueError("expected (chains, draws, parameters) with one column per name")
    if len(set(names)) != len(names):
        raise ValueError("parameter names must be unique")
    out = {}
    for j, name in enumerate(names):
        x = _split(draws[:, :, j])
        z = _rank_normal(x)
        folded = np.abs(x - np.median(x))
        q05, q95 = np.quantile(x, [0.05, 0.95])
        out[name] = {
            "rhat": max(_rhat(z), _rhat(_rank_normal(folded))),
            "ess_bulk": _ess(z),
            "ess_tail": min(_ess((x <= q05).astype(float)), _ess((x <= q95).astype(float))),
        }
    return out


def convergence_gate(diag, accept):
    """Check every parameter and post-adaptation chain rate (REGISTRATION.md, Fitting)."""
    rates = np.asarray(accept, dtype=np.float64)
    if rates.ndim != 1 or not rates.size or not np.all((0.15 <= rates) & (rates <= 0.40)):
        return False
    return bool(diag) and all(
        np.isfinite([v["rhat"], v["ess_bulk"], v["ess_tail"]]).all()
        and v["rhat"] <= 1.01 and v["ess_bulk"] >= 1000 and v["ess_tail"] >= 1000
        for v in diag.values()
    )


def quantile_mcse(x, p, *, ess=None):
    """Quantile MCSE for (chains, draws) via a one-SD beta interval.

    By default use split ESS of the quantile indicator. For the validation
    comparisons in REGISTRATION.md, Checks before any fit, pass ess_bulk for
    a median and ess_tail for the 5th and 95th percentiles via the ess keyword.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not 0 < p < 1:
        raise ValueError("expected (chains, draws) and a probability between 0 and 1")
    if ess is None:
        indicator = (x <= np.quantile(x, p)).astype(float)
        ess = _ess(_split(indicator))
    if not np.isfinite(ess) or ess <= 0:
        return float("nan")
    bounds = betaincinv(p * ess + 1, (1 - p) * ess + 1, ndtr([-1.0, 1.0]))
    # Round outwards in one-based order statistics, then convert to array indices.
    lo = max(0, int(np.floor(x.size * bounds[0])) - 1)
    hi = min(x.size - 1, int(np.ceil(x.size * bounds[1])) - 1)
    ordered = np.partition(x.ravel(), [lo, hi])
    return float((ordered[hi] - ordered[lo]) / 2)


def spectral_radius(Phi):
    """Largest absolute eigenvalue of each lag matrix (REGISTRATION.md, Models)."""
    return np.abs(np.linalg.eigvals(np.asarray(Phi, dtype=np.float64))).max(axis=-1)


def phi_from_names(draws, names):
    """Build lag matrices from named columns, preserving leading axes (REGISTRATION.md, Models)."""
    draws = np.asarray(draws, dtype=np.float64)
    names = tuple(names)
    if draws.shape[-1] != len(names) or len(set(names)) != len(names):
        raise ValueError("expected one unique name per column")
    cols = [names.index(key) for key in ("phi_cc", "phi_ce", "phi_ec", "phi_ee")]
    return draws[..., cols].reshape(*draws.shape[:-1], 2, 2)


def retained(draws, arm=None, *, names=None):
    """Pool stable draws and zero-based chain indices (REGISTRATION.md, Models).

    Supply an arm for the common four-column prefix or names for a custom layout.
    """
    draws = np.asarray(draws, dtype=np.float64)
    if draws.ndim != 3 or (arm is None) == (names is None):
        raise ValueError("expected (chains, draws, parameters) and either arm or names")
    theta = draws.reshape(-1, draws.shape[-1])
    if names is None:
        if arm not in ("A0", "A0M", "S5", "B1"):
            raise ValueError(f"unknown arm {arm!r}")
        phi = theta[:, :4].reshape(len(theta), 2, 2)
    else:
        phi = phi_from_names(theta, names)
    keep = spectral_radius(phi) < 0.98
    chain = np.repeat(np.arange(draws.shape[0]), draws.shape[1])
    return theta[keep], chain[keep]


def pick(R, N):
    """Evenly spaced indices with repeats if R < N (REGISTRATION.md, Forecast draws)."""
    if R <= 0 or N <= 0:
        raise ValueError("retained and requested draw counts must be positive")
    return np.arange(N) * R // N
