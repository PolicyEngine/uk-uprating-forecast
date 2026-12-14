"""Synthetic four-chain checks (REGISTRATION.md, Fitting)."""

import numpy as np
import pytest

from uprating_model.likelihood import loglik
from uprating_model.params import names, prior_draw, prior_logpdf
from uprating_model.posterior import logpost


def _data(arm):
    """Construct synthetic transitions and monthly readings (REGISTRATION.md, Models)."""
    rng = np.random.default_rng(82)
    years = np.arange(1993, 2022)
    s = rng.normal([2, 4], 1.3, (len(years), 2))
    if arm == "B1":
        return dict(a=rng.normal(size=(55, 2)), a_lag=rng.normal(size=(55, 2)),
                    w_f=1 / rng.integers(1, 5, 55), s=s[1:], s_lag=s[:-1], w_o=np.ones(len(s) - 1))
    z = rng.normal([2.0, 4.0], 0.8, (len(years) - 1, 2))
    z[years[1:] < 2002, 1] = np.nan
    survey = rng.normal(3.5, 1.0, len(z))
    survey[years[1:] < 2007] = np.nan
    return dict(s=s, years=years, z=z, z_o=np.array([2.2, 4.1]), zS=survey, zS_o=3.8)


@pytest.mark.parametrize("arm", ["A0", "A0M", "S5", "B1"])
@pytest.mark.parametrize("fixed", [None, 30.0])
def test_posterior(arm, fixed):
    """The sampler targets the unrestricted posterior (REGISTRATION.md, Fitting)."""
    data, rng = _data(arm), np.random.default_rng(388)
    hp = {"z_mu": 0.1} if arm == "B1" else {"m_e_mu": 4.5, "sigma_median": 0.75}
    t = prior_draw(arm, rng, 4, hp, fixed)
    t[0, :4] = [1.1, 0.0, 0.0, 1.1]
    ll = loglik(arm, t, data, fixed)
    expected = ll + prior_logpdf(arm, t, hp, fixed)
    actual = logpost(arm, t, data, hp, fixed)
    assert actual.shape == (4,) and np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(logpost(arm, t, data, nu_fixed=fixed),
                               ll + prior_logpdf(arm, t, nu_fixed=fixed))
    if fixed:
        hp["nu_fixed"] = fixed
        np.testing.assert_allclose(logpost(arm, t, data, hp), expected)
        with pytest.raises(ValueError):
            logpost(arm, t, data, hp, nu_fixed=31)


@pytest.mark.parametrize("arm", ["A0", "A0M", "S5", "B1"])
def test_bad_chains(arm):
    """One invalid proposal cannot poison the other chains (REGISTRATION.md, Fitting)."""
    data = _data(arm)
    t = prior_draw(arm, np.random.default_rng(11), 4)
    expected = logpost(arm, t, data)
    for key, value in (("m_e", np.nan), ("phi_ce", np.inf), ("z_rho", -1000.0),
                       ("log_sigma_c", -1000.0), ("log_nu_m2", 1000.0), ("log_nu_m2", -1000.0)):
        mixed = t.copy()
        mixed[1, names(arm).index(key)] = value
        with np.errstate(all="raise"):
            actual = logpost(arm, mixed, data)
        assert np.isneginf(actual[1])
        np.testing.assert_allclose(actual[[0, 2, 3]], expected[[0, 2, 3]])
