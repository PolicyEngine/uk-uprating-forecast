"""Synthetic checks of REGISTRATION.md, Forecast draws and Forward distributions."""

import json
import tracemalloc

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import chi2

from uprating_model import generator
from uprating_model.gates import generator as generator_gate


ARMS = ("A0", "A0M", "S5", "B1")
F = np.array([[2.5, 5.0], [2.6, 5.4], [2.7, 5.2], [2.8, 5.1]])


def _data(origin=2010):
    return {
        "origin": origin,
        "years": np.arange(origin - 2, origin),
        "s": np.array([[1.0, 4.5], [2.95, 5.625]]),
        "z": np.array([[2.1, 5.2]]),
        "z_o": np.array([3.05, 5.35]),
        "zS": np.array([5.6]),
        "zS_o": 5.9,
    }


def _params(arm, draws):
    t = np.linspace(0.0, 1.0, draws)
    params = {
        "Phi": np.array([[0.45, 0.11], [0.16, 0.5]]) + t[:, None, None] * 0.05,
        "m": np.array([2.625, 5.375]) + t[:, None] * 0.2,
        "nu": 5.5 + 9 * t,
    }
    L = np.array([[1.1, 0.0], [-0.45, 1.5]]) * (1 + t[:, None, None] / 3)
    if arm == "B1":
        params.update(L_F=L, L_O=2 * L, Sigma_F=L @ L.transpose(0, 2, 1))
        params["Sigma_O"] = 4 * params["Sigma_F"]
        return params

    params.update(L=L, Sigma=L @ L.transpose(0, 2, 1))
    if arm in ("A0M", "S5"):
        Lv = np.array([[0.6, 0.0], [0.3, 1.2]]) * (1 + t[:, None, None] / 4)
        params.update(
            Psi=np.array([0.65, 0.75]) - t[:, None] / 10,
            G=np.array([0.8, 0.55]) + t[:, None] / 5,
            Lv=Lv,
            Sigma_v=Lv @ Lv.transpose(0, 2, 1),
        )
    if arm == "S5":
        params.update(
            m_S=params["m"][:, 1] + 0.18,
            psi_S=0.52 + 0.2 * t,
            g_S=0.7 + 0.1 * t,
            sigma_vS=1.35 - 0.25 * t,
        )
    return params


def test_crn_shapes_and_stream_order():
    children = np.random.SeedSequence([20261205, 2018, 3]).spawn(4)
    streams = generator.crn(2018, 3, n_draws=7)
    shapes = ((7, 5), (7, 5, 5), (7, 2, 4), (7, 200, 5))
    for j, (child, stream, shape) in enumerate(zip(children, streams, shapes, strict=True)):
        rng = np.random.default_rng(child)
        expected = rng.random(shape) if j in (0, 3) else rng.standard_normal(shape)
        assert stream.dtype == np.float64
        assert_array_equal(stream, expected)


def test_scales_fall_as_uniforms_rise():
    U = np.linspace(0.001, 0.999, 100)[None, :]
    nu, q = np.array([5.5, 12.0]), np.array([0.25, 5.0])
    for k in (0, 2, 3):
        w = (generator.w_conditional(nu, q, k, U) if k else generator.w_from_u(nu, U))
        assert np.all(np.diff(w, axis=1) < 0)
        expected = (nu + (q if k else 0))[:, None] / chi2.ppf(U, nu[:, None] + k)
        assert_allclose(w, expected, rtol=1e-14)


@pytest.mark.parametrize("arm", ARMS)
def test_exact_antithetic_midpoints(arm):
    # Small nonzero shocks keep both members on the same float64 grid as the mean.
    U, Z, _, _ = generator.crn(2010, 0, 9)
    pairs, mean = generator.paths(arm, _params(arm, 9), _data(), U, Z * 0.01, f=F)
    assert pairs.shape == (9, 2, 4, 2)
    assert mean.shape == (9, 4, 2)
    assert pairs.dtype == mean.dtype == np.float64
    assert np.all(pairs[:, 0] != pairs[:, 1])
    assert_array_equal(pairs.mean(axis=1), mean)
    if arm == "B1":
        assert_array_equal(mean, np.broadcast_to(F, mean.shape))


@pytest.mark.parametrize("arm", ARMS)
def test_paths_and_origin_scales_against_individual_draws(arm):
    data = _data()
    params = _params(arm, 5)
    U, Z, _, mixture = generator.crn(2010, 2, 5)
    # Unused columns and B1's unused year must have no effect.
    Z[:, 0, 2:] = np.nan
    if arm != "S5":
        Z[:, :, 4] = np.nan
    if arm in ("B1", "A0"):
        Z[:, :, 2:] = np.nan
    if arm == "B1":
        U[:, 0] = Z[:, 0, 0] = np.nan
    pairs, mean = generator.paths(arm, params, data, U, Z, f=F)
    weights = generator.forecast_weights(arm, params, data, mixture)
    # Full-size shocks can cross exponent boundaries, incurring final rounding.
    bound = np.spacing(np.abs(pairs).max(axis=1))
    assert np.all(np.abs(pairs.mean(axis=1) - mean) <= bound)

    for i in range(5):
        p = {key: value[i] for key, value in params.items()}
        nu, phi = p["nu"], p["Phi"]
        k, q = 0, 0.0
        lag = data["s"][-1] - p["m"]
        x = phi @ lag
        if arm in ("A0M", "S5"):
            v = data["z_o"] - p["m"] - p["Psi"] * lag
            x += p["G"] * v
            k = 2
            q = v @ np.linalg.solve(p["Sigma_v"], v)
            if arm == "S5":
                survey = data["zS_o"] - p["m_S"] - p["psi_S"] * lag[1]
                k = 3
                q += survey**2 / p["sigma_vS"]**2
                x[1] += p["g_S"] * survey
        expected = nu / chi2.ppf(mixture[i], nu)
        expected[:, 0] = (nu + q) / chi2.ppf(mixture[i, :, 0], nu + k)
        assert_allclose(weights[i], expected, rtol=1e-14)

        if arm == "B1":
            dev = np.zeros(2)
        else:
            w0 = (nu + q) / chi2.ppf(U[i, 0], nu + k)
            dev = p["L"] @ Z[i, 0, :2] * np.sqrt(w0)
        for h in range(4):
            z = Z[i, h + 1]
            w = nu / chi2.ppf(U[i, h + 1], nu)
            shock = (p["L_F"] if arm == "B1" else p["L"]) @ z[:2]
            if arm in ("A0M", "S5"):
                shock += p["G"] * (p["Lv"] @ z[2:4])
            if arm == "S5":
                shock[1] += p["g_S"] * p["sigma_vS"] * z[4]
            dev = phi @ dev + np.sqrt(w) * shock
            centre = F[h] if arm == "B1" else p["m"] + np.linalg.matrix_power(phi, h + 1) @ x
            assert_allclose(mean[i, h], centre, atol=1e-14, rtol=0)
            assert_allclose(pairs[i, :, h], [centre + dev, centre - dev], atol=1e-14, rtol=0)


def test_b1_requires_f():
    U, Z, _, _ = generator.crn(2010, 0, 2)
    with pytest.raises(ValueError, match="requires f"):
        generator.paths("B1", _params("B1", 2), {}, U, Z)


def test_combination_shares_beta_and_integrates_it_in_gaussians():
    params, data = _params("A0M", 7), _data()
    U, Z, Z_beta, mixture = generator.crn(2010, 2, 7)
    base, means = generator.paths("A0M", params, data, U, Z)
    mu_B = means.mean(axis=0)
    beta_mean = np.arange(8.0).reshape(2, 4) / 8
    chol = np.tril(np.arange(1.0, 33.0).reshape(2, 4, 4) / 30)
    combined = generator.combine(base, mu_B, F, beta_mean, chol, Z_beta)
    for d in range(7):
        beta = beta_mean + np.stack([chol[k] @ Z_beta[d, k] for k in range(2)])
        shift = beta.T * (F - mu_B)
        assert_allclose(combined[d], base[d] + shift, atol=1e-14, rtol=0)

    w = generator.forecast_weights("A0M", params, data, mixture)
    mu, cov = generator.gaussian_components("A0M", params, data, w)
    moved, wider = generator.gaussian_components(
        "A0M", params, data, w, f=F, mu_B=mu_B, beta_mean=beta_mean, beta_chol=chol
    )
    assert_allclose(moved, mu + beta_mean.T * (F - mu_B))
    extra = np.zeros((4, 2, 2))
    for k in range(2):
        extra[:, k, k] = np.diag(chol[k] @ chol[k].T) * (F[:, k] - mu_B[:, k]) ** 2
    assert_allclose(wider, cov + extra)


@pytest.mark.parametrize("arm", ARMS)
def test_gaussian_components_against_paths_at_fixed_scales(arm):
    params, data = _params(arm, 2), _data()
    rng = np.random.default_rng(139)
    U = rng.uniform(0.05, 0.95, (2, 3, 5))
    w = generator.forecast_weights(arm, params, data, U)
    mean, cov = generator.gaussian_components(arm, params, data, w, f=F)
    assert mean.shape == (2, 3, 4, 2)
    assert cov.shape == (2, 3, 4, 2, 2)

    # Hold each of six (parameter, w) combinations fixed across independent Z.
    n = 10_000
    repeated = {key: np.repeat(a, 3 * n, axis=0) for key, a in params.items()}
    uniforms = np.repeat(U.reshape(-1, 5), n, axis=0)
    Z = rng.standard_normal((6 * n, 5, 5))
    pairs, _ = generator.paths(arm, repeated, data, uniforms, Z, f=F)
    residual = pairs[:, 0].reshape(2, 3, n, 4, 2) - mean[:, :, None]
    moment = np.einsum("dpnhi,dpnhj->dphij", residual, residual) / n
    # Six Gaussian standard errors for each mean and centred second moment.
    var = cov.diagonal(axis1=-2, axis2=-1)
    se = np.sqrt((cov**2 + var[..., :, None] * var[..., None, :]) / n)
    assert np.all(abs(residual.mean(axis=2)) < 6 * np.sqrt(var / n))
    assert np.all(abs(moment - cov) < 6 * se)


@pytest.mark.parametrize("arm", ("A0", "A0M"))
def test_forward_streams_and_unconditional_scales(arm):
    params = _params(arm, 3)
    data = _data(2027)
    data.update(origin=2026, z_o=None)
    pairs, Z_beta = generator.forward(arm, params, data, seed_k=2, return_z_beta=True)
    assert pairs.shape == (3, 2, 20, 12, 2)
    assert pairs.dtype == np.float64
    assert_array_equal(generator.forward(arm, params, data, 2), pairs)
    u, z, beta, _ = np.random.SeedSequence([20261205, 2026, 2]).spawn(4)
    U = np.random.default_rng(u).random((3, 20, 12))
    Z = np.random.default_rng(z).standard_normal((3, 20, 12, 4))
    assert_array_equal(Z_beta, np.random.default_rng(beta).standard_normal((3, 20, 2, 4)))

    for d in range(3):
        p = {key: value[d] for key, value in params.items()}
        w = p["nu"] / chi2.ppf(U[d], p["nu"])
        shocks = Z[d, ..., :2] @ p["L"].T
        if arm == "A0M":
            shocks += (Z[d, ..., 2:] @ p["Lv"].T) * p["G"]
        shocks *= np.sqrt(w)[..., None]
        for member, sign in enumerate((1, -1)):
            s = data["s"][-1]
            for h in range(12):
                s = p["m"] + (s - p["m"]) @ p["Phi"].T + sign * shocks[:, h]
                assert_allclose(pairs[d, member, :, h], s, rtol=0, atol=1e-14)


def test_full_mixture_memory():
    tracemalloc.start()
    try:
        params, data = _params("S5", 2500), _data()
        *_, U = generator.crn(2010, 0)
        assert U.shape == (2500, 200, 5)
        w = generator.forecast_weights("S5", params, data, U)
        mean, cov = generator.gaussian_components("S5", params, data, w)
        assert mean.shape == (2500, 200, 4, 2)
        assert cov.shape == (2500, 200, 4, 2, 2)
        assert np.isfinite(mean).all() and np.isfinite(cov).all()
        _, peak = tracemalloc.get_traced_memory()
        print(f"Peak traced mixture allocation {peak / 2**20:.1f} MiB")
        assert cov.nbytes <= peak < 2**30
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("origin", (2010, 2022))
def test_gate6_on_synthetic_readings(origin):
    data = _data(origin)
    del data["zS_o"], data["zS"]
    if origin == 2022:
        data["s"][-1] = [1.75, 3.1]
        data["z_o"] = np.array([0.5, 6.8])
    result = generator_gate.gate6(data)
    json.dumps(result, allow_nan=False)
    assert "zS_o" not in data
    assert result["zS_o"] == 5.25 and result["zS_o_source"] == "synthetic"
    assert result["gate"] == 6
    assert result["seed"] == [20261207, 6, origin]
    assert result["draws_per_arm"] == 100_000
    assert result["tolerance"] == 0.001
    pvalues = []
    for arm, k in (("A0M", 2), ("S5", 3)):
        record = result["arms"][arm]
        assert record["k"] == k
        assert record["df"] == result["theta"]["nu"] + k
        assert set(record["ks"]) == {"w", "cpi", "earnings"}
        pvalues.extend(test["pvalue"] for test in record["ks"].values())
    assert result["arms"]["S5"]["q"] > result["arms"]["A0M"]["q"]
    assert result["worst"] == min(pvalues)
    assert result["passed"] and result["worst"] >= 0.001


def test_gate6_rejects_a_biased_survey_margin(monkeypatch):
    def biased_draw(arm, params, data, U, Z):
        x, w, dev = generator._origin_draw(arm, params, data, U, Z)
        if arm == "S5":
            x[:, 1] += 1.0
        return x, w, dev

    monkeypatch.setattr(generator_gate, "_origin_draw", biased_draw)
    result = generator_gate.gate6(_data())
    assert result["zS_o"] == 5.9 and result["zS_o_source"] == "data"
    assert not result["passed"]
    assert result["arms"]["S5"]["ks"]["earnings"]["pvalue"] < result["tolerance"]
