"""Independent t densities for synthetic histories (REGISTRATION.md, Models)."""

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.stats import multivariate_t

from uprating_model.likelihood import loglik
from uprating_model.params import names, prior_draw


def _history(arm):
    """Synthetic levels and readings for REGISTRATION.md, Models."""
    rng = np.random.default_rng(47)
    years = np.arange(1993, 2022)
    s = rng.normal([2.0, 4.0], 1.2, (len(years), 2))
    if arm == "B1":
        return dict(a=rng.normal(size=(5, 2)), a_lag=rng.normal(size=(5, 2)),
                    w_f=np.array([1.0, 0.0, 0.5, 0.5, 0.25]),
                    s=s[1:], s_lag=s[:-1], w_o=rng.choice([0.0, 0.5, 1.0], len(s) - 1))

    z = rng.normal([2.0, 4.0], 0.8, (len(years) - 1, 2))
    z[years[1:] < 2002, 1] = np.nan
    # Exercise all four monthly masks both before and after the survey starts.
    z[0] = z[-4] = np.nan
    z[9, 0] = z[-3, 0] = z[-2, 1] = np.nan
    data = dict(years=years, s=s, z=z, z_o=np.array([2.7, 3.1]))
    if arm == "S5":
        survey = rng.normal(3.5, 1.0, len(years) - 1)
        survey[years[1:] < 2007] = np.nan
        data.update(zS=survey, zS_o=4.2)
    return data


def _scale(log_sd, z):
    """Build the 2-by-2 scale directly (REGISTRATION.md, Models)."""
    sd, rho = np.exp(log_sd), np.tanh(z)
    return np.outer(sd, sd) * [[1.0, rho], [rho, 1.0]]


def _reference(arm, row, data, nu_fixed):
    """Evaluate each year's marginal on observed coordinates (REGISTRATION.md, Models)."""
    p = dict(zip(names(arm, nu_fixed), row, strict=True))
    nu = 2 + np.exp(p["log_nu_m2"]) if nu_fixed is None else nu_fixed
    phi = row[:4].reshape(2, 2)
    m = np.array([p["m_c"], p["m_e"]])
    sigma = _scale(row[4:6], p["z_rho"])
    s = data["s"]

    if arm == "B1":
        # PolicyEngine/uk-triple-lock at 87bb389, src/triple_lock/b1_bayes.py
        err = data["a"] - data["a_lag"] @ phi.T
        out = s - m - (data["s_lag"] - m) @ phi.T
        sigma_o = _scale(row[4:6] + row[8:10], p["z_rho"] + p["zeta"])
        return (data["w_f"] @ multivariate_t.logpdf(err, shape=sigma, df=nu)
                + data["w_o"] @ multivariate_t.logpdf(out, shape=sigma_o, df=nu))

    x = s - m
    residual = x[1:] - x[:-1] @ phi.T
    if arm == "A0":
        return multivariate_t.logpdf(residual, shape=sigma, df=nu).sum()

    last = data["z_o"] if data["z_o"] is not None else [np.nan, np.nan]
    v = np.vstack((data["z"], last)) - m - x * [p["psi_c"], p["psi_e"]]
    V = _scale([p["log_sigma_vc"], p["log_sigma_ve"]], p["z_rho_v"])
    G = np.diag([p["g_c"], p["g_e"]])
    if arm == "S5":
        last_s = data["zS_o"] if data["zS_o"] is not None else np.nan
        v_s = np.r_[data["zS"], last_s] - m[1] - p["delta_S"] - p["psi_S"] * x[:, 1]
        v = np.column_stack((v, v_s))
        V = block_diag(V, np.exp(2 * p["log_sigma_vS"]))
        G = np.column_stack((G, [0.0, p["g_S"]]))

    joint = np.block([[V, V @ G.T], [G @ V, G @ V @ G.T + sigma]])
    # The origin contributes readings alone, with neither statutory level observed.
    rows = np.column_stack((v, np.vstack((residual, [np.nan, np.nan]))))
    total = 0.0
    for r in rows:
        keep = ~np.isnan(r)
        if keep.any():
            total += multivariate_t.logpdf(r[keep], shape=joint[np.ix_(keep, keep)], df=nu)
    return total


@pytest.mark.parametrize("arm", ["A0", "A0M", "S5", "B1"])
@pytest.mark.parametrize("nu_fixed", [None, 30.0])
def test_loglik_against_scipy(arm, nu_fixed):
    """Check dimensions, scales and weights (REGISTRATION.md, Models and Fitting)."""
    data = _history(arm)
    rows = prior_draw(arm, np.random.default_rng(11), 5, nu_fixed=nu_fixed)
    expected = [_reference(arm, row, data, nu_fixed) for row in rows]
    actual = loglik(arm, rows, data, nu_fixed=nu_fixed)
    assert actual.shape == (len(rows),) and actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("arm", ["A0M", "S5"])
@pytest.mark.parametrize("last", [None, [1.5, np.nan], [np.nan, 2.5], [np.nan, np.nan]])
def test_missing_origin_readings(arm, last):
    """Marginalise partial or absent origin readings (REGISTRATION.md, Models)."""
    data = _history(arm)
    data["z_o"] = None if last is None else np.array(last)
    if arm == "S5" and last is None:
        data["zS_o"] = None
    rows = prior_draw(arm, np.random.default_rng(54), 2)
    expected = [_reference(arm, row, data, None) for row in rows]
    np.testing.assert_allclose(loglik(arm, rows, data), expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("weight,cur,lag", [("w_f", "a", "a_lag"), ("w_o", "s", "s_lag")])
def test_b1_single_factor(weight, cur, lag):
    """Check each weighted B1 factor in isolation (REGISTRATION.md, Checks before any fit)."""
    data = _history("B1")
    data[weight].fill(0.0)
    rows = prior_draw("B1", np.random.default_rng(62), 3)
    expected = [_reference("B1", row, data, None) for row in rows]
    np.testing.assert_allclose(loglik("B1", rows, data), expected, rtol=1e-10)
    empty = {**data, weight: data[weight][:0], cur: data[cur][:0], lag: data[lag][:0]}
    np.testing.assert_allclose(loglik("B1", rows, empty), expected, rtol=1e-10)


@pytest.mark.parametrize("arm", ["A0", "A0M", "S5", "B1"])
def test_invalid_proposals_are_isolated(arm):
    """Keep valid chains usable beside invalid proposals (REGISTRATION.md, Fitting)."""
    data = _history(arm)
    bad = [("phi_cc", np.nan), ("m_e", np.inf), ("log_sigma_c", -1000.0),
           ("log_sigma_e", 1000.0), ("z_rho", 1000.0), ("log_nu_m2", 1000.0)]
    if arm in ("A0M", "S5"):
        bad.append(("z_rho_v", -1000.0))
    if arm == "S5":
        bad.append(("log_sigma_vS", 1000.0))
    if arm == "B1":
        bad.append(("zeta", 1000.0))
    rows = prior_draw(arm, np.random.default_rng(77), 1 + len(bad))
    for row, (name, value) in zip(rows[1:], bad, strict=True):
        row[names(arm).index(name)] = value
    result = loglik(arm, rows, data)
    assert np.isneginf(result[1:]).all()
    assert result[0] == pytest.approx(_reference(arm, rows[0], data, None), rel=1e-10)


@pytest.mark.parametrize("origin", [2010, 2022])
def test_gate2(origin):
    """The reduction gate leaves the supplied data alone (REGISTRATION.md, Checks before any fit)."""
    import json
    from uprating_model.gates.models import gate2

    data = _history("A0M")
    length = origin - 1993
    data.update(origin=origin, years=data["years"][:length], s=data["s"][:length],
                z=data["z"][:length - 1])
    z, z_o = data["z"].copy(), data["z_o"].copy()
    result = gate2(data)
    assert result == gate2(data, origin) == json.loads(json.dumps(result, allow_nan=False))
    assert result["gate"] == 2 and result["passed"] and result["draws"] == 100
    assert result["seed"] == [20261207, 2, origin]
    assert result["worst"] <= max(1e-8, 1e-9 * abs(result["a0"]))
    np.testing.assert_array_equal(data["z"], z)
    np.testing.assert_array_equal(data["z_o"], z_o)
    data["s"][0, 0] = np.nan
    failure = gate2(data)
    assert not failure["passed"] and failure["nonfinite_draws"] == 100
    json.dumps(failure, allow_nan=False)


@pytest.mark.parametrize("arm", ["A0M", "S5"])
def test_extreme_scale_separation(arm):
    """An ill-conditioned factor affects only its own chain (REGISTRATION.md, Fitting)."""
    data = _history(arm)
    t = prior_draw(arm, np.random.default_rng(3), 4)
    baseline = loglik(arm, t, data)
    for key, value in (("log_sigma_vc", -700), ("log_sigma_ve", 100), ("z_rho_v", 0.5)):
        t[0, names(arm).index(key)] = value
    result = loglik(arm, t, data)
    assert np.isneginf(result[0])
    np.testing.assert_allclose(result[1:], baseline[1:])
