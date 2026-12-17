"""Tests of unit gates 1, 3 and 4's reference side, written with it and apart from the library."""
import types

import numpy as np
import pytest
from scipy import integrate, stats

from uprating_model.gates import reference as R

BASE = dict(phi_cc=.5, phi_ce=.1, phi_ec=.2, phi_ee=.45, log_sigma_c=.1, log_sigma_e=.3, z_rho=.2,
            log_nu_m2=np.log(5.), m_c=2.1, m_e=3.9, psi_c=.7, psi_e=.65, g_c=.4, g_e=.6, log_sigma_vc=-.2,
            log_sigma_ve=.1, z_rho_v=-.1, delta_S=.3, psi_S=.5, g_S=.35, log_sigma_vS=-.3, zeta=.15,
            log_kappa_c=.2, log_kappa_e=-.1)


def theta(arm, **kw):
    p = {**BASE, **kw}
    return np.array([p[n] for n in R.NAMES[arm]])


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    L = 17  # levels 1993-2009, as at the 2010 origin
    s = rng.normal([2, 4], [1, 1.5], size=(L, 2))
    z = s[1:] + rng.normal(0, 0.7, size=(L - 1, 2))
    z[:8, 1] = np.nan  # no earnings reading before 2002
    zS = s[1:, 1] + rng.normal(0.5, 0.8, size=L - 1)
    zS[:13] = np.nan  # survey from 2007
    return {"years": np.arange(1993, 1993 + L), "s": s, "z": z, "z_o": np.array([2.3, 3.9]), "zS": zS, "zS_o": 4.4}


def test_a0m_with_g_zero_and_no_readings_is_a0(data):
    d0 = {**data, "z": np.full_like(data["z"], np.nan), "z_o": None}
    assert R.loglik_bridge("A0M", theta("A0M", g_c=0., g_e=0.), d0) == pytest.approx(R.loglik_a0(theta("A0"), data), abs=1e-12)


def test_a0_is_b1s_outturn_factor_with_kappa_and_zeta_zero(data):
    s = data["s"]
    b1 = {"a": np.zeros((0, 2)), "a_lag": np.zeros((0, 2)), "w_f": np.zeros(0), "s": s[1:], "s_lag": s[:-1],
          "w_o": np.ones(len(s) - 1)}
    tb = theta("B1", zeta=0., log_kappa_c=0., log_kappa_e=0.)
    assert R.loglik_a0(theta("A0"), data) == pytest.approx(R.loglik_b1(tb, b1), abs=1e-12)


def test_a0m_joint_equals_its_sequential_factorisation(data):
    """p(z, s | s_lag) = p(z | s_lag) p(s | z, s_lag), the second a t with nu + k df (conditional t)."""
    th = theta("A0M")
    Phi, m, nu, psi, V, J = R._bridge("A0M", dict(zip(R.A0M, th)))
    s, z, tot = data["s"], data["z"], 0.0
    for t in range(1, len(s)):
        x = s[t - 1] - m
        ok = ~np.isnan(z[t - 1])
        d = z[t - 1][ok] - (m + psi * x)[ok]
        S22, S12 = V[np.ix_(ok, ok)], J[2:, :2][:, ok]
        S22i = np.linalg.inv(S22)
        q = d @ S22i @ d
        tot += stats.multivariate_t(np.zeros(ok.sum()), S22, df=nu).logpdf(d)
        mu = m + Phi @ x + S12 @ S22i @ d
        Sc = (nu + q) / (nu + ok.sum()) * (J[2:, 2:] - S12 @ S22i @ S12.T)
        tot += stats.multivariate_t(mu, Sc, df=nu + ok.sum()).logpdf(s[t])
    tot += stats.multivariate_t(np.zeros(2), V, df=nu).logpdf(data["z_o"] - m - psi * (s[-1] - m))
    assert R.loglik_bridge("A0M", th, data) == pytest.approx(tot, abs=1e-10)


def test_s5_without_survey_and_g_s_zero_is_a0m(data):
    d5 = {**data, "zS": np.full(len(data["s"]) - 1, np.nan), "zS_o": None}
    assert R.loglik_bridge("S5", theta("S5", g_S=0.), d5) == pytest.approx(R.loglik_bridge("A0M", theta("A0M"), data), abs=1e-12)


def test_s5_without_survey_keeps_g_s_v_s_in_earnings(data):
    """Years without a wave are marginalised, as for a missing earnings reading: g_S v_S stays in s_e."""
    d5 = {**data, "zS": np.full(len(data["s"]) - 1, np.nan), "zS_o": None}
    assert R.loglik_bridge("S5", theta("S5"), d5) != pytest.approx(R.loglik_bridge("A0M", theta("A0M"), data))


@pytest.mark.parametrize("arm", ["A0", "A0M", "S5", "B1"])
def test_prior_integrates_to_one_on_the_sampled_scale(arm):
    """The prior factorises, so its integral is exp(lp(theta)) times the product of each coordinate's slice
    integral relative to theta; a missing Jacobian or constant moves it away from 1."""
    th = theta(arm)
    lp0 = R.logprior(arm, th)
    total = lp0
    for j in range(len(th)):
        def f(y, j=j):
            t = th.copy()
            t[j] = y
            return np.exp(R.logprior(arm, t) - lp0)
        val, err = integrate.quad(f, th[j] - 40, th[j] + 40, points=[th[j]], limit=400)
        total += np.log(val)
    assert total == pytest.approx(0.0, abs=1e-7)


def test_sigma_prior_95_range_matches_the_registration():
    """Registration, A0 table: sigma log-normal, median 1.5, log-sd 1.0, '95% range 0.21 to 10.6 points'."""
    th, j = theta("A0"), R.A0.index("log_sigma_c")
    lp0 = R.logprior("A0", th)

    def dens(y):
        t = th.copy()
        t[j] = y
        return np.exp(R.logprior("A0", t) - lp0)

    Z = integrate.quad(dens, -15, 15, limit=400)[0]
    cdf = lambda y: integrate.quad(dens, -15, y, limit=400)[0] / Z
    from scipy.optimize import brentq
    lo, hi = np.exp(brentq(lambda y: cdf(y) - 0.025, -10, 10)), np.exp(brentq(lambda y: cdf(y) - 0.975, -10, 10))
    assert round(lo, 2) == 0.21 and round(hi, 1) == 10.6


def test_gates_pass_on_agreement_and_fail_on_a_small_offset(data):
    class P:
        @staticmethod
        def prior_draw(arm, rng, n):
            mu = theta(arm)
            return mu + 0.1 * rng.standard_normal((n, len(mu)))

    def lib(eps):
        L = types.SimpleNamespace(loglik=lambda arm, th, d: np.array([R.loglik(arm, t, d) for t in th]) + eps)
        Q = types.SimpleNamespace(logpost=lambda arm, th, d: np.array([R.logprior(arm, t) + R.loglik(arm, t, d)
                                                                         for t in th]) + eps)
        return {"params": P, "likelihood": L, "posterior": Q}

    s = data["s"]
    b1 = {"a": np.ones((3, 2)), "a_lag": np.zeros((3, 2)), "w_f": np.full(3, .5), "s": s[1:], "s_lag": s[:-1],
          "w_o": np.ones(len(s) - 1)}
    d = {k: v for k, v in data.items() if k not in ("zS", "zS_o")}
    for eps, want in ((0.0, True), (1e-6, False)):
        assert R.gate1(lib(eps), d, 2010)["passed"] is want
        assert R.gate3(lib(eps), d, 2010)["passed"] is want
        assert R.gate4(lib(eps), d, data, b1, 2010)["passed"] is want
