"""Posterior on the sampled scale (REGISTRATION.md, Fitting)."""

import numpy as np

from .likelihood import _log_likelihood
from .params import _fixed_nu, _log_prior, _prior, _rows


def logpost(arm, theta_u, data, priors=None, nu_fixed=None):
    """Add prior and likelihood with one batch check (REGISTRATION.md, Fitting)."""
    nu_fixed = _fixed_nu(priors, nu_fixed)
    t = _rows(arm, theta_u, nu_fixed)
    pr = _prior(arm, priors, nu_fixed)
    with np.errstate(all="ignore"):
        ll, nu = _log_likelihood(arm, t, data, nu_fixed)
        lp = ll + _log_prior(t, pr)
        return np.where((nu > 2) & np.isfinite(lp), lp, -np.inf)
