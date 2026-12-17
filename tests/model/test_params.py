"""Reference calculations for REGISTRATION.md, Models and Fitting."""

import numpy as np
import pytest
from scipy.stats import gamma, lognorm, norm

from uprating_model.params import names, prior_draw, prior_logpdf, unpack


ARMS = ("A0", "A0M", "S5", "B1")
BASE = "phi_cc phi_ce phi_ec phi_ee log_sigma_c log_sigma_e z_rho"
LEVELS = "log_nu_m2 m_c m_e"
BRIDGE = "psi_c psi_e g_c g_e log_sigma_vc log_sigma_ve z_rho_v"
SURVEY = "delta_S psi_S g_S log_sigma_vS"


@pytest.mark.parametrize("arm,layout", [
    ("A0", [BASE, LEVELS]),
    ("A0M", [BASE, LEVELS, BRIDGE]),
    ("S5", [BASE, LEVELS, BRIDGE, SURVEY]),
    ("B1", [BASE, "zeta log_kappa_c log_kappa_e", LEVELS]),
])
@pytest.mark.parametrize("fixed", [None, 30.0])
def test_layout_and_transforms(arm, layout, fixed):
    """Verify every returned column and scale (REGISTRATION.md, Models)."""
    cols = " ".join(layout).split()
    if fixed:
        cols.remove("log_nu_m2")
    assert tuple(cols) == names(arm, fixed)
    rows = np.random.default_rng(12).normal(size=(6, len(cols)))
    t = dict(zip(cols, rows.T, strict=True))
    p = unpack(arm, rows, fixed)
    expected = {"Phi": rows[:, :4].reshape(6, 2, 2), "m": np.c_[t["m_c"], t["m_e"]]}
    expected["nu"] = np.full(6, fixed) if fixed else 2 + np.exp(t["log_nu_m2"])
    pairs = {"": (rows[:, 4:6], t["z_rho"])}
    if arm == "B1":
        pairs = {"_F": pairs[""], "_O": (rows[:, 4:6] + rows[:, 8:10], t["z_rho"] + t["zeta"])}
    if arm in ("A0M", "S5"):
        expected.update(Psi=np.c_[t["psi_c"], t["psi_e"]], G=np.c_[t["g_c"], t["g_e"]])
        pairs["_v"] = (np.c_[t["log_sigma_vc"], t["log_sigma_ve"]], t["z_rho_v"])
    if arm == "S5":
        expected.update(m_S=t["m_e"] + t["delta_S"], psi_S=t["psi_S"], g_S=t["g_S"],
                        sigma_vS=np.exp(t["log_sigma_vS"]))
    for suffix, (logs, z) in pairs.items():
        corr = np.tile(np.eye(2), (6, 1, 1))
        corr[:, 0, 1] = corr[:, 1, 0] = np.tanh(z)
        scale = corr * np.exp(logs[:, :, None] + logs[:, None, :])
        expected["Sigma" + suffix] = scale
        expected["Lv" if suffix == "_v" else "L" + suffix] = np.linalg.cholesky(scale)
    assert p.keys() == expected.keys()
    for key, value in expected.items():
        assert p[key].shape == value.shape and p[key].dtype == np.float64
        np.testing.assert_allclose(p[key], value, rtol=1e-12, atol=1e-12)


def _reference(arm, rows, fixed, hp):
    """Sum stated-scale densities plus log-Jacobians (REGISTRATION.md, Fitting)."""
    p = dict(zip(names(arm, fixed), rows.T, strict=True))
    lp = norm.logpdf(rows[:, :4], hp.get("phi_mu", [0.5, 0.1, 0.2, 0.5]),
                     hp.get("phi_sd", [0.25, 0.2, 0.2, 0.25])).sum(axis=1)
    if fixed is None:
        y = p["log_nu_m2"]
        lp += gamma.logpdf(np.exp(y), hp.get("nu_shape", 2), scale=1 / hp.get("nu_rate", 0.1)) + y
    if arm == "B1":
        lp += norm.logpdf(rows[:, 4:6], hp.get("log_sigma_mu", np.log(1.5)),
                          hp.get("log_sigma_sd", 0.5)).sum(axis=1)
        lp += norm.logpdf(p["z_rho"], hp.get("z_mu", 0.4), hp.get("z_sd", 0.5))
        lp += norm.logpdf(p["zeta"], 0, hp.get("zeta_sd", 0.5))
        lp += norm.logpdf(rows[:, 8:10], 0, hp.get("log_kappa_sd", 0.5)).sum(axis=1)
        return lp + norm.logpdf(rows[:, -2:], hp.get("m_mu", [2, 4]),
                                hp.get("m_sd", [0.5, 1])).sum(axis=1)
    for y in rows[:, 4:6].T:
        lp += lognorm.logpdf(np.exp(y), 1, scale=hp.get("sigma_median", 1.5)) + y
    lp += norm.logpdf(p["z_rho"], hp.get("z_rho_mu", 0), 0.5)
    lp += norm.logpdf(p["m_c"], 2, 0.5)
    lp += norm.logpdf(p["m_e"], hp.get("m_e_mu", 4), hp.get("m_e_sd", 1))
    if arm in ("A0M", "S5"):
        for k in ("c", "e"):
            lp += norm.logpdf(p["psi_" + k], 0.7, 0.2)
            lp += norm.logpdf(p["g_" + k], 0.5, 0.3)
            y = p["log_sigma_v" + k]
            lp += lognorm.logpdf(np.exp(y), 1) + y
        lp += norm.logpdf(p["z_rho_v"], 0, 0.5)
    if arm == "S5":
        lp += norm.logpdf(p["delta_S"], 0, 1.5)
        lp += norm.logpdf(p["psi_S"], 0.5, 0.3) + norm.logpdf(p["g_S"], 0.5, 0.3)
        y = p["log_sigma_vS"]
        lp += lognorm.logpdf(np.exp(y), 1) + y
    return lp


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("fixed", [None, 30.0])
def test_prior_and_overrides(arm, fixed):
    """Check densities and draws for prior sensitivities (REGISTRATION.md, Models)."""
    if arm == "B1":
        overrides = [dict(phi_mu=[0.4, 0.1, 0.3, 0.4], phi_sd=[0.2] * 4,
                          log_sigma_mu=0.1, log_sigma_sd=0.8, z_mu=-0.1, z_sd=0.6,
                          zeta_sd=0.3, log_kappa_sd=0.7, nu_rate=0.2, nu_shape=3,
                          m_mu=np.array([1.8, 4.5]), m_sd=[0.4, 0.7])]
    else:
        overrides = [dict(sigma_median=x, z_rho_mu=0.4, m_e_mu=y, m_e_sd=1.5)
                     for x, y in ((0.75, 3.5), (3.0, 4.5))]
    for hp in [{}, *overrides]:
        rows = prior_draw(arm, np.random.default_rng(41), 1500, hp, fixed)
        assert rows.shape == (1500, len(names(arm, fixed))) and rows.dtype == np.float64
        assert np.abs(np.linalg.eigvals(rows[:, :4].reshape(-1, 2, 2))).max() < 0.98
        sample = rows[:30].copy()
        sample[0, :4] = [1.1, 0.0, 0.0, 1.1]  # No rejection in the density.
        actual = prior_logpdf(arm, sample, hp, fixed)
        np.testing.assert_allclose(actual, _reference(arm, sample, fixed, hp), atol=1e-12, rtol=1e-13)
        if arm != "B1" and hp:
            base = prior_draw(arm, np.random.default_rng(41), 1500, nu_fixed=fixed)
            np.testing.assert_allclose(rows[:, 4:6], base[:, 4:6] + np.log(hp["sigma_median"] / 1.5))
            np.testing.assert_allclose(rows[:, 6], base[:, 6] + 0.4)
            j = names(arm, fixed).index("m_e")
            np.testing.assert_allclose(rows[:, j], hp["m_e_mu"] + 1.5 * (base[:, j] - 4))


def test_b1_batch_order():
    """Check B1's stream consumption (REGISTRATION.md, Checks before any fit)."""
    # PolicyEngine/uk-triple-lock at 87bb389, src/triple_lock/b1_bayes.py
    rng = np.random.default_rng(23)
    k = 200
    t = np.column_stack([
        rng.normal([0.5, 0.1, 0.2, 0.5], [0.25, 0.2, 0.2, 0.25], (k, 4)),
        rng.normal(np.log(1.5), 0.5, (k, 2)), rng.normal(0.4, 0.5, k),
        rng.normal(0, 0.5, k), rng.normal(0, 0.5, (k, 2)),
        np.log(rng.gamma(2, 10, k)), rng.normal([2, 4], [0.5, 1], (k, 2)),
    ])
    keep = np.abs(np.linalg.eigvals(t[:, :4].reshape(k, 2, 2))).max(axis=1) < 0.98
    stream = np.random.default_rng(23)
    np.testing.assert_allclose(prior_draw("B1", stream, 100), t[keep][:100], atol=1e-15)
    assert stream.random() == rng.random()


@pytest.mark.parametrize("arm", ARMS)
def test_invalid_prior_rows_and_options(arm):
    """Reject malformed layouts and isolate invalid draws (REGISTRATION.md, Fitting)."""
    rows = prior_draw(arm, np.random.default_rng(9), 4)
    rows[1, 0], rows[2, 4], rows[3, -1] = np.nan, np.inf, -np.inf
    lp = prior_logpdf(arm, rows)
    assert np.isfinite(lp[0]) and np.isneginf(lp[1:]).all()
    with pytest.raises(ValueError):
        unpack(arm, rows, nu_fixed=30)
    with pytest.raises(ValueError):
        prior_logpdf(arm, rows, {"typo": 0.5})
    with pytest.raises(ValueError):
        names(arm, np.nan)
