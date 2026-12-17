"""Sampled parameters and priors (REGISTRATION.md, Models and Fitting).

B1 follows PolicyEngine/uk-triple-lock at 87bb389, src/triple_lock/b1_bayes.py.
"""

from functools import lru_cache
from math import lgamma, log
from typing import NamedTuple

import numpy as np


_COMMON = ("phi_cc", "phi_ce", "phi_ec", "phi_ee", "log_sigma_c", "log_sigma_e", "z_rho")
_LEVELS = ("log_nu_m2", "m_c", "m_e")
_MONTHLY = ("psi_c", "psi_e", "g_c", "g_e", "log_sigma_vc", "log_sigma_ve", "z_rho_v")
_SURVEY = ("delta_S", "psi_S", "g_S", "log_sigma_vS")
_LAYOUTS = {
    "A0": _COMMON + _LEVELS,
    "A0M": _COMMON + _LEVELS + _MONTHLY,
    "S5": _COMMON + _LEVELS + _MONTHLY + _SURVEY,
    "B1": _COMMON + ("zeta", "log_kappa_c", "log_kappa_e") + _LEVELS,
}
_FIXED = {arm: tuple(x for x in cols if x != "log_nu_m2") for arm, cols in _LAYOUTS.items()}


def names(arm, nu_fixed=None):
    """Column order on the sampled scale (REGISTRATION.md, Fitting)."""
    if arm not in _LAYOUTS:
        raise ValueError(f"Unknown arm {arm!r}")
    if nu_fixed is None:
        return _LAYOUTS[arm]
    if not np.isfinite(nu_fixed) or nu_fixed <= 2:
        raise ValueError("Fixed degrees of freedom must be finite and exceed two")
    return _FIXED[arm]


def _rows(arm, theta_u, nu_fixed):
    """Check the sampled layout (REGISTRATION.md, Fitting)."""
    d = len(names(arm, nu_fixed))
    rows = np.asarray(theta_u, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != d:
        raise ValueError(f"{arm} expects (n, {d}) parameter rows, got {rows.shape}")
    return rows


def _tril(log_sigma, z):
    """Three lower triangular entries of a shock factor (REGISTRATION.md, Models)."""
    sc, se = np.exp(log_sigma).T
    rho = np.tanh(z)
    return sc, rho * se, se * np.sqrt(1 - rho * rho)


def _lower(log_sigma, z):
    """Lower factor of a shock pair (REGISTRATION.md, Models)."""
    lower = np.zeros((len(z), 2, 2))
    lower[:, 0, 0], lower[:, 1, 0], lower[:, 1, 1] = _tril(log_sigma, z)
    return lower


def _dynamics(arm, t, nu_fixed):
    """Persistence, levels and degrees of freedom (REGISTRATION.md, Models)."""
    n = len(t)
    j = 10 if arm == "B1" else 7
    if nu_fixed is None:
        nu = 2 + np.exp(t[:, j])
        j += 1
    else:
        nu = np.full(n, nu_fixed, dtype=np.float64)
    return t[:, :4].reshape(n, 2, 2), t[:, j:j + 2], nu


def _bridge_params(arm, t, m, nu_fixed):
    """Reading equations and factors (REGISTRATION.md, Models, A0M and S5)."""
    j = len(_LAYOUTS["A0"]) - (nu_fixed is not None)
    p = {
        "Psi": t[:, j:j + 2],
        "G": t[:, j + 2:j + 4],
        "Lv": _lower(t[:, j + 4:j + 6], t[:, j + 6]),
    }
    if arm == "S5":
        p["m_S"] = m[:, 1] + t[:, -4]
        p["psi_S"], p["g_S"] = t[:, -3], t[:, -2]
        p["sigma_vS"] = np.exp(t[:, -1])
    return p


def unpack(arm, theta_u, nu_fixed=None):
    """Transform rows to the model matrices and levels (REGISTRATION.md, Models)."""
    t = _rows(arm, theta_u, nu_fixed)
    phi, m, nu = _dynamics(arm, t, nu_fixed)
    p = {"Phi": phi, "nu": nu, "m": m}
    lower = _lower(t[:, 4:6], t[:, 6])
    if arm == "B1":
        p["L_F"] = lower
        p["L_O"] = _lower(t[:, 4:6] + t[:, 8:10], t[:, 6] + t[:, 7])
        factors = (("L_F", "Sigma_F"), ("L_O", "Sigma_O"))
    else:
        p["L"] = lower
        factors = (("L", "Sigma"),)
    if arm in ("A0M", "S5"):
        p.update(_bridge_params(arm, t, m, nu_fixed))
        factors += (("Lv", "Sigma_v"),)
    for key, scale in factors:
        p[scale] = p[key] @ p[key].swapaxes(1, 2)
    return p


class _Prior(NamedTuple):
    """Normal columns and the optional log-gamma column (REGISTRATION.md, Models)."""

    mu: np.ndarray
    sd: np.ndarray
    inv_sd: np.ndarray
    constant: float
    gamma_col: int | None
    shape: float
    rate: float
    widths: tuple[int, ...]


def _fixed_nu(priors, nu_fixed):
    """Also accept the B1 prior dictionary's nu_fixed (REGISTRATION.md, Fitting)."""
    fixed = priors.get("nu_fixed") if priors else None
    if fixed in (None, 0):
        return nu_fixed
    if nu_fixed is not None and nu_fixed != fixed:
        raise ValueError("Conflicting nu_fixed values")
    return fixed


def _prior(arm, priors, nu_fixed):
    """Cache by hyperparameter values, including vector overrides (REGISTRATION.md, Models)."""
    if not priors:
        return _build_prior(arm, nu_fixed is not None)
    values = tuple((k, tuple(v) if np.ndim(v) else v) for k, v in sorted(priors.items()))
    return _build_prior(arm, nu_fixed is not None, values)


@lru_cache(maxsize=64)
def _build_prior(arm, fixed, values=()):
    """Prepare normalisation and draw order once per prior (REGISTRATION.md, Models)."""
    hp = dict(values)
    hp.pop("nu_fixed", None)
    shape, rate = hp.pop("nu_shape", 2.0), hp.pop("nu_rate", 0.1)
    mu = [*hp.pop("phi_mu", (0.5, 0.1, 0.2, 0.5))]
    sd = [*hp.pop("phi_sd", (0.25, 0.2, 0.2, 0.25))]
    widths = [4, 2, 1]
    if arm == "B1":
        # delta_sd belongs to B1's forward paths only.
        hp.pop("delta_sd", None)
        mu += [hp.pop("log_sigma_mu", log(1.5))] * 2 + [hp.pop("z_mu", 0.4), 0, 0, 0]
        sd += [hp.pop("log_sigma_sd", 0.5)] * 2 + [hp.pop("z_sd", 0.5), hp.pop("zeta_sd", 0.5)]
        sd += [hp.pop("log_kappa_sd", 0.5)] * 2
        widths += [1, 2]
        m_mu, m_sd = hp.pop("m_mu", (2, 4)), hp.pop("m_sd", (0.5, 1))
    else:
        mu += [log(hp.pop("sigma_median", 1.5))] * 2 + [hp.pop("z_rho_mu", 0)]
        sd += [1, 1, 0.5]
        m_mu, m_sd = (2, hp.pop("m_e_mu", 4)), (0.5, hp.pop("m_e_sd", 1))
    if hp:
        raise ValueError(f"Unknown {arm} prior keys {sorted(hp)}")

    j = None
    if not fixed:
        j = len(mu)
        mu.append(0)
        sd.append(1)
        widths.append(1)
    mu.extend(m_mu)
    sd.extend(m_sd)
    widths.append(2)
    if arm in ("A0M", "S5"):
        mu += [0.7, 0.7, 0.5, 0.5, 0, 0, 0]
        sd += [0.2, 0.2, 0.3, 0.3, 1, 1, 0.5]
        widths += [2, 2, 2, 1]
    if arm == "S5":
        mu += [0, 0.5, 0.5, 0]
        sd += [1.5, 0.3, 0.3, 1]
        widths += [1] * 4

    mu, sd = np.asarray(mu, dtype=np.float64), np.asarray(sd, dtype=np.float64)
    if len(mu) != sum(widths) or len(sd) != len(mu) or not np.isfinite(mu).all():
        raise ValueError("Invalid prior means or dimensions")
    if not np.isfinite(sd).all() or np.any(sd <= 0) or not (0 < shape < np.inf and 0 < rate < np.inf):
        raise ValueError("Prior scales, shape and rate must be positive and finite")
    inv_sd = 1 / sd
    constant = -0.5 * (len(mu) - (j is not None)) * log(2 * np.pi) - np.log(sd).sum()
    if j is not None:
        inv_sd[j] = 0
        constant += shape * log(rate) - lgamma(shape)
    return _Prior(mu, sd, inv_sd, constant, j, shape, rate, tuple(widths))


def _log_prior(t, pr):
    """Evaluate the prepared sampled-scale prior (REGISTRATION.md, Fitting)."""
    z = (t - pr.mu) * pr.inv_sd
    lp = pr.constant - 0.5 * np.vecdot(z, z)
    if pr.gamma_col is not None:
        y = t[:, pr.gamma_col]
        lp += pr.shape * y - pr.rate * np.exp(y)
    return lp


def prior_logpdf(arm, theta_u, priors=None, nu_fixed=None):
    """Untruncated log prior with Jacobians (REGISTRATION.md, Models and Fitting).

    Each log-normal's 1/sigma cancels the log-scale Jacobian. The correlation
    priors are already on z. For y = log(nu - 2), the Jacobian adds y.
    """
    nu_fixed = _fixed_nu(priors, nu_fixed)
    t = _rows(arm, theta_u, nu_fixed)
    pr = _prior(arm, priors, nu_fixed)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        lp = _log_prior(t, pr)
    return np.where(np.isfinite(lp), lp, -np.inf)


def prior_draw(arm, rng, n, priors=None, nu_fixed=None):
    """Draw starts or calibration truths by rejection (REGISTRATION.md, Checks before any fit)."""
    nu_fixed = _fixed_nu(priors, nu_fixed)
    d = len(names(arm, nu_fixed))
    pr = _prior(arm, priors, nu_fixed)
    out = np.empty((n, d))
    count = 0
    while count < n:
        # Preserve B1's block order and 2*n proposals per batch.
        t = np.empty((2 * n, d))
        j = 0
        for width in pr.widths:
            block = slice(j, j + width)
            if j == pr.gamma_col:
                t[:, j] = np.log(rng.gamma(pr.shape, 1 / pr.rate, 2 * n))
            else:
                t[:, block] = rng.normal(pr.mu[block], pr.sd[block], (2 * n, width))
            j += width
        radius = np.abs(np.linalg.eigvals(t[:, :4].reshape(-1, 2, 2))).max(axis=1)
        accepted = t[radius < 0.98][:n - count]
        out[count:count + len(accepted)] = accepted
        count += len(accepted)
    return out
