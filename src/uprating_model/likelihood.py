"""Vectorised Student t likelihoods (REGISTRATION.md, Models)."""

from functools import lru_cache

import numpy as np
from scipy.special import betaln, gammaln

from .params import _bridge_params, _dynamics, _lower, _rows, _tril


_LOG_2PI = np.log(2 * np.pi)
_LOG_PI = np.log(np.pi)
_LOG_GAMMA = gammaln(np.arange(1, 6) / 2)


def _pairs(residual, lower, nu, weights=None):
    """Annual or weighted B1 transitions (REGISTRATION.md, Models)."""
    # Two-dimensional triangular solve. The t normaliser simplifies by
    # Gamma(nu/2 + 1) = (nu/2) Gamma(nu/2).
    l11, l21, l22 = lower
    c = residual[:, :, 0] / l11[:, None]
    e = (residual[:, :, 1] - l21[:, None] * c) / l22[:, None]
    tail = np.log1p((c * c + e * e) / nu[:, None])
    log_norm = -_LOG_2PI - np.log(l11) - np.log(l22)
    if weights is None:
        return tail.shape[1] * log_norm - (1 + nu * 0.5) * tail.sum(axis=1)
    return (log_norm[:, None] - (1 + nu[:, None] * 0.5) * tail) @ weights


def _b1(t, phi_t, m, nu, data):
    """Both factors in PolicyEngine/uk-triple-lock at 87bb389, src/triple_lock/b1_bayes.py.

    See REGISTRATION.md, Models, A1 and A1′.
    """
    errors = data["a"] - data["a_lag"] @ phi_t
    levels = data["s"] - m - (data["s_lag"] - m) @ phi_t
    lower_f = _tril(t[:, 4:6], t[:, 6])
    lower_o = _tril(t[:, 4:6] + t[:, 8:10], t[:, 6] + t[:, 7])
    return (_pairs(errors, lower_f, nu, data["w_f"])
            + _pairs(levels, lower_o, nu, data["w_o"]))


@lru_cache(maxsize=64)
def _groups(k, missing):
    """Group years by observed coordinates (REGISTRATION.md, Models, A0M)."""
    # Cache just the mask. Mutating any reading or reusing a dict is safe.
    visible = ~np.frombuffer(missing, dtype=bool).reshape(-1, k)
    observed = np.ones((len(visible), k + 2), dtype=bool)
    observed[:, :k] = visible
    observed[-1, k:] = False  # Only readings at the origin.
    patterns, index = np.unique(observed, axis=0, return_inverse=True)
    return tuple((np.flatnonzero(index == i), np.flatnonzero(mask))
                 for i, mask in enumerate(patterns) if mask.any())


def _joint_factor(p, k):
    """Map independent normals to (v, Gv + u) given unit w (REGISTRATION.md, Models)."""
    n = len(p["nu"])
    factor = np.zeros((n, k + 2, k + 2))
    factor[:, :2, :2] = p["Lv"]
    factor[:, k:, :2] = p["G"][:, :, None] * p["Lv"]
    factor[:, k:, k:] = p["L"]
    if k == 3:
        factor[:, 2, 2] = p["sigma_vS"]
        factor[:, -1, 2] = p["g_S"] * p["sigma_vS"]
    return factor


def _marginal(factor, cols):
    """Marginal scale factor after deleting readings (REGISTRATION.md, Models, A0M)."""
    d = len(cols)
    if cols[-1] == d - 1:
        return factor[:, :d, :d]
    if d == 3 and cols[0] == 0:
        # CPI alone before 2002. Missing earnings innovations load only
        # on the final equation, so add their variances to its last pivot.
        lower = factor[:, cols[:, None], cols]
        lower[:, -1, -1] = np.hypot(lower[:, -1, -1], factor[:, -1, 1])
        if factor.shape[1] == 5:
            lower[:, -1, -1] = np.hypot(lower[:, -1, -1], factor[:, -1, 2])
        return lower
    # For retained rows A of the full factor, A.T = QR implies AA.T = R.T R.
    # This keeps missing innovations in the levels even if no readings remain.
    r = np.linalg.qr(factor[:, cols].swapaxes(1, 2), mode="r")
    return r.swapaxes(1, 2)


def _joint_terms(residual, lower, nu):
    """One t per year, sharing the scale across years (REGISTRATION.md, Models)."""
    _, years, d = residual.shape
    diag = lower.diagonal(axis1=1, axis2=2)
    # Forward substitution across at most five coordinates keeps even
    # numerically singular proposals local to their own chain.
    y = np.empty_like(residual)
    for j in range(d):
        v = residual[:, :, j]
        if j:
            v = v - np.vecdot(lower[:, None, j, :j], y[:, :, :j])
        y[:, :, j] = v / diag[:, j, None]
    q = np.vecdot(y, y)
    # Express the log gamma ratio via beta to avoid subtracting large values.
    log_norm = (_LOG_GAMMA[d - 1] - betaln(nu / 2, d / 2)
                - d / 2 * (_LOG_PI + np.log(nu)) - np.log(np.abs(diag)).sum(axis=1))
    return years * log_norm - ((nu + d) / 2) * np.log1p(q / nu[:, None]).sum(axis=1)


def _bridge(p, data, x, levels, k):
    """Historical joint t terms and the readings at o (REGISTRATION.md, Models)."""
    n, length, _ = x.shape
    z = np.empty((length, k))
    z[:-1, :2] = data["z"]
    z[-1, :2] = data["z_o"] if data["z_o"] is not None else np.nan
    r = np.empty((n, length, k + 2))
    r[:, :-1, k:] = levels
    r[:, -1, k:] = np.nan
    r[:, :, :2] = z[:, :2] - p["m"][:, None, :] - p["Psi"][:, None, :] * x
    if k == 3:
        z[:-1, 2] = data["zS"]
        z[-1, 2] = data["zS_o"] if data["zS_o"] is not None else np.nan
        r[:, :, 2] = z[:, 2] - p["m_S"][:, None] - p["psi_S"][:, None] * x[:, :, 1]

    factor = _joint_factor(p, k)
    valid = np.isfinite(factor).all(axis=(1, 2)) & (factor.diagonal(axis1=1, axis2=2) > 0).all(axis=1)
    if not valid.all():
        factor[~valid] = np.eye(k + 2)
    total = np.zeros(n)
    for years, cols in _groups(k, np.isnan(z).tobytes()):
        lower = _marginal(factor, cols)
        residual = r[:, years[:, None], cols]
        if len(cols) == 2 and cols[-1] == 1:
            entries = lower[:, 0, 0], lower[:, 1, 0], lower[:, 1, 1]
            total += _pairs(residual, entries, p["nu"])
        else:
            total += _joint_terms(residual, lower, p["nu"])
    return np.where(valid, total, -np.inf)


def _log_likelihood(arm, t, data, nu_fixed):
    """Evaluate checked rows without building unused scales (REGISTRATION.md, Models)."""
    phi, m, nu = _dynamics(arm, t, nu_fixed)
    phi_t = phi.swapaxes(1, 2)
    if arm == "B1":
        ll = _b1(t, phi_t, m[:, None, :], nu, data)
    else:
        x = data["s"] - m[:, None, :]
        levels = x[:, 1:] - x[:, :-1] @ phi_t
        if arm == "A0":
            ll = _pairs(levels, _tril(t[:, 4:6], t[:, 6]), nu)
        else:
            p = _bridge_params(arm, t, m, nu_fixed)
            p.update(m=m, nu=nu, L=_lower(t[:, 4:6], t[:, 6]))
            ll = _bridge(p, data, x, levels, 3 if arm == "S5" else 2)
    return ll, nu


def loglik(arm, theta_u, data, nu_fixed=None):
    """Log likelihood per sampled row (REGISTRATION.md, Models and Fitting)."""
    t = _rows(arm, theta_u, nu_fixed)
    with np.errstate(all="ignore"):
        ll, nu = _log_likelihood(arm, t, data, nu_fixed)
        valid = np.isfinite(t).all(axis=1) & (nu > 2) & np.isfinite(ll)
        return np.where(valid, ll, -np.inf)
