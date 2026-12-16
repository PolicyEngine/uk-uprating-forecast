"""Synthetic CPI-only forecasts (REGISTRATION.md, A0M and Sensitivities)."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import chi2

from tests.model import synthetic_run
from uprating_model import beta, combos, configs, forecasts, generator, one_reading, params, records


def _fixed():
    """A correlated bridge with cross lags (REGISTRATION.md, A0M)."""
    theta = np.array([[
        0.55, -0.2, 0.35, 0.6, np.log(0.8), np.log(1.1), 0.3, np.log(10), 2, 4,
        0.6, 0.8, 0.75, 0.9, np.log(1.2), np.log(1.4), -0.6,
    ]])
    return params.unpack("A0M", theta)


def _data():
    """Invent a history with no earnings readings (REGISTRATION.md, Data)."""
    data = synthetic_run._arm_data(2016, "as_published", start=2001)
    data["z"][:, 1] = np.nan
    data["z_o"][1] = np.nan
    return data


def _combination():
    """Use non-diagonal weight factors (REGISTRATION.md, A2 and A2M)."""
    rng = np.random.default_rng(311)
    return dict(f=rng.normal(size=(4, 2)), mu_B=rng.normal(size=(4, 2)),
                beta_mean=rng.normal(size=(2, 4)),
                beta_chol=np.linalg.cholesky(0.3 + np.array([0.1, 0.2])[:, None, None] * np.eye(4)))


def _error_info(p, data, years, var_mu):
    """Rebuild each year's CPI surprise apart from combos (REGISTRATION.md, A2 and A2M)."""
    years = np.asarray(years, dtype=np.int64)
    i = years - data["start"] - 1
    m = p["m"][:, :1]
    v = data["z"][i, 0] - m - p["Psi"][:, :1] * (data["s"][i, 0] - m)
    q = v**2 / p["Sigma_v"][:, None, 0, 0]
    return {"years": years, "q": q, "var_mu": var_mu}


def test_origin_against_three_dimensional_t():
    """Recover the origin law from paths with basis shocks (REGISTRATION.md, A0M)."""
    rng = np.random.default_rng(312)
    n = 100
    p = params.unpack("A0M", params.prior_draw("A0M", rng, n))
    data = _data()
    # Construct the joint scale of (z_c, s_c, s_e) before conditioning.
    V, g, m = p["Sigma_v"], p["G"], p["m"]
    joint = np.empty((n, 3, 3))
    joint[:, 0, 0] = V[:, 0, 0]
    joint[:, 0, 1:] = joint[:, 1:, 0] = g * V[:, :, 0]
    joint[:, 1:, 1:] = p["Sigma"] + g[:, :, None] * V * g[:, None, :]
    lag = data["s"][-1] - m
    r = data["z_o"][0] - (m[:, 0] + p["Psi"][:, 0] * lag[:, 0])
    slope = joint[:, 1:, 0] / joint[:, :1, 0]
    loc = m + (p["Phi"] @ lag[..., None])[..., 0] + slope * r[:, None]
    schur = joint[:, 1:, 1:] - slope[:, :, None] * joint[:, :1, 1:]
    df = p["nu"] + 1
    numerator = p["nu"] + r**2 / joint[:, 0, 0]
    scale = schur * (numerator / df)[:, None, None]

    # Check the conditional degrees of freedom through nine scale
    # quantiles per draw, including the ones used below for the paths.
    U = rng.uniform(0.01, 0.99, (n, 9, 5))
    w = one_reading.forecast_weights("A0M", p, data, U)
    quantile = chi2.ppf(U[..., 0], df[:, None])
    assert_allclose(w[..., 0], numerator[:, None] / quantile, rtol=1e-10, atol=0)
    nu = p["nu"][:, None, None]
    assert_allclose(w[..., 1:], nu / chi2.ppf(U[..., 1:], nu), rtol=1e-10, atol=0)

    # Turn off every future innovation and undo the one transition to h=1.
    # The three independent unit shocks recover the conditional scale factor.
    shocks = []
    for column in (0, 1, 3):
        Z = np.zeros((n, 5, 5))
        Z[:, 0, 2] = Z[:, :, 4] = np.nan
        Z[:, 0, column] = 1
        pairs, means = one_reading.paths("A0M", p, data, U[:, 0], Z)
        shocks.append((pairs[:, 0, 0] - pairs[:, 1, 0]) / 2)
    x = np.linalg.solve(p["Phi"], (means[:, 0] - m)[..., None])[..., 0]
    factor = np.linalg.solve(p["Phi"], np.stack(shocks, axis=-1))
    recovered = (factor @ factor.swapaxes(1, 2)) * (quantile[:, 0] / df)[:, None, None]
    assert_allclose(m + x, loc, rtol=1e-10, atol=0)
    assert_allclose(recovered, scale, rtol=1e-10, atol=0)
    assert_allclose(factor[:, 0, 2], 0, atol=1e-11)
    assert_allclose(factor[:, 1, 2], g[:, 1] * p["Lv"][:, 1, 1] * np.sqrt(w[:, 0, 0]),
                    rtol=1e-10, atol=0)


def test_mixture_moments_against_200000_pairs():
    """Condition Monte Carlo errors on the sampled scales (REGISTRATION.md, Forecast draws)."""
    rng = np.random.default_rng(313)
    p, data, n = _fixed(), _data(), 200_000
    U = rng.random((n, 5))
    expanded = {k: np.broadcast_to(v, (n, *v.shape[1:])) for k, v in p.items()}
    pairs, means = one_reading.paths("A0M", expanded, data, U, rng.normal(size=(n, 5, 5)))
    w = one_reading.forecast_weights("A0M", p, data, U[None])
    mu, cov = one_reading.gaussian_components("A0M", p, data, w)
    assert pairs.shape == (n, 2, 4, 2)
    assert mu.shape == (1, n, 4, 2) and cov.shape == (1, n, 4, 2, 2)
    assert_allclose(pairs.mean(axis=1), means, atol=1e-13, rtol=0)
    assert_allclose(means, mu[0], atol=1e-13, rtol=0)
    # Mirrors have identical centred products. Use one independent
    # observation per pair for both the location and the second moments.
    dev = pairs[:, 0] - mu[0]
    V = cov[0]
    var = V.diagonal(axis1=-2, axis2=-1)
    second = np.einsum("nhi,nhj->hij", dev, dev) / n
    se = np.sqrt((V**2 + var[..., :, None] * var[..., None, :]).mean(axis=0) / n)
    assert np.all(abs(dev.mean(axis=0)) < 5 * np.sqrt(var.mean(axis=0) / n))
    assert np.all(abs(second - V.mean(axis=0)) < 5 * se)


def test_shared_calendar_shocks():
    """Simulate 500,000 Gaussian error vectors (REGISTRATION.md, A2 and A2M)."""
    p, data = _fixed(), _data()
    years = np.arange(2010, 2016)
    cells = [(o, h) for o in years for h in range(1, 5) if o + h <= years[-1]]
    n = len(cells)
    info = _error_info(p, data, years[::-1], np.zeros((n, 2)))
    expected = combos._readings(p, data, years[-1], cpi_only=True)
    assert_array_equal(info["years"], years[::-1])
    assert_array_equal(info["q"], expected["q"][:, ::-1])
    C = np.array(one_reading.error_covariance("A0M", p, cells, info))

    rng = np.random.default_rng(314)
    phi, G, V, nu = (p[k][0] for k in ("Phi", "G", "Sigma_v", "nu"))
    sd = np.sqrt((nu + expected["q"][0]) / (nu - 1))[:, None, None]
    total = np.zeros_like(C)
    batches, size = 25, 20_000
    for _ in range(batches):
        u = sd * (rng.normal(size=(len(years), size, 2)) @ p["L"][0].T)
        v = sd * (rng.normal(size=u.shape) @ p["Lv"][0].T)
        # Subtract the linear prediction from CPI at each cell's own origin.
        # The same earnings residual also reaches cells from earlier origins.
        start = u + G * (v - v[..., :1] * (V[:, 0] / V[0, 0]))
        full = u + G * v
        errors = np.empty((2, size, n))
        for j, (o, h) in enumerate(cells):
            t = o - years[0]
            x = start[t]
            for step in range(1, h + 1):
                x = x @ phi.T + full[t + step]
            errors[:, :, j] = x.T
        total += errors.swapaxes(1, 2) @ errors
    s = np.sqrt(C.diagonal(axis1=1, axis2=2))
    assert np.all(abs(total / (batches * size) - C) < 0.01 * s[:, :, None] * s[:, None, :])
    info["var_mu"] = rng.uniform(0.01, 0.5, (n, 2))
    for k, matrix in enumerate(one_reading.error_covariance("A0M", p, cells, info)):
        assert_allclose(matrix, C[k] + np.diag(info["var_mu"][:, k]))
        assert np.linalg.eigvalsh(matrix).min() > 0


def test_missing_reading_persistence_drops_out():
    """Changing psi_e cannot change any prediction (REGISTRATION.md, A0M)."""
    p, data = _fixed(), _data()
    rng = np.random.default_rng(317)
    U, Z = rng.random((1, 5)), rng.normal(size=(1, 5, 5))

    def predictions():
        w = one_reading.forecast_weights("A0M", p, data, U)
        paths = one_reading.paths("A0M", p, data, U, Z)
        components = one_reading.gaussian_components("A0M", p, data, w[:, None])
        return w, *paths, *components

    original = predictions()
    p["Psi"][:, 1] = np.nan
    for before, after in zip(original, predictions(), strict=True):
        assert np.isfinite(after).all()
        assert_array_equal(after, before)


def test_no_earlier_cells():
    """The first two origins take the prior (REGISTRATION.md, A2 and A2M)."""
    info = {"var_mu": np.empty((0, 2))}
    cells = np.empty((0, 2), dtype=int)
    cpi, earnings = one_reading.error_covariance("A0M", {}, cells, info)
    assert cpi.shape == earnings.shape == (0, 0)
    assert _error_info(_fixed(), _data(), [], info["var_mu"])["q"].shape == (1, 0)


def test_uninformative_earnings_reading_in_gaussian_limit():
    """At fixed w and g_e=0 the extra surprise cannot enter s (REGISTRATION.md, A0M)."""
    rng = np.random.default_rng(315)
    n = 11
    p = params.unpack("A0M", params.prior_draw("A0M", rng, n))
    p["G"][:, 1] = 0
    one = _data()
    both = synthetic_run._arm_data(2016, "as_published", start=2001)
    U, Z = rng.random((n, 5)), rng.normal(size=(n, 5, 5))
    # At finite nu the second reading still updates the shared scale,
    # even though u is independent of v conditional on w.
    w1 = one_reading.forecast_weights("A0M", p, one, U)
    w2 = generator.forecast_weights("A0M", p, both, U)
    assert np.all(w1[:, 0] != w2[:, 0])
    assert_array_equal(w1[:, 1:], w2[:, 1:])

    # Use the Gaussian limit to float64 precision. Check that every
    # realised scale is exactly one, including the conditional scales.
    p["nu"][:] = 2.0**128
    w1 = one_reading.forecast_weights("A0M", p, one, U)
    w2 = generator.forecast_weights("A0M", p, both, U)
    assert_array_equal(w1, np.ones_like(U))
    assert_array_equal(w1, w2)
    for left, right in zip(one_reading.paths("A0M", p, one, U, Z),
                           generator.paths("A0M", p, both, U, Z), strict=True):
        assert_array_equal(left, right)
    for options in ({}, _combination()):
        left = one_reading.gaussian_components("A0M", p, one, w1[:, None], **options)
        right = generator.gaussian_components("A0M", p, both, w2[:, None], **options)
        for a, b in zip(left, right, strict=True):
            assert_array_equal(a, b)
    cells = [(2010, 3), (2011, 2), (2012, 1), (2014, 1)]
    var_mu = rng.random((len(cells), 2))
    info = _error_info(p, one, np.arange(2010, 2016), var_mu)
    full = dict(combos._readings(p, both, 2015), var_mu=var_mu)
    assert_array_equal(one_reading.error_covariance("A0M", p, cells, info),
                       beta.error_covariance("A0M", p, cells, full))


def test_bitwise_block_invariance_and_combinations():
    """Check both base and shifted mixtures (REGISTRATION.md, Forecast draws and Scores)."""
    rng = np.random.default_rng(316)
    n = 128
    p = params.unpack("A0M", params.prior_draw("A0M", rng, n))
    data = _data()
    U = rng.random((n, 200, 5))
    options = _combination()

    def components(block):
        rows = {k: v[block] for k, v in p.items()}
        w = one_reading.forecast_weights("A0M", rows, data, U[block])
        base = one_reading.gaussian_components("A0M", rows, data, w)
        shifted = one_reading.gaussian_components("A0M", rows, data, w, **options)
        return w, *base, *shifted

    whole = components(slice(None))
    for a in whole:
        assert a.dtype == np.float64 and np.isfinite(a).all()
    for size in (1, 7):
        for start in range(0, n, size):
            block = slice(start, start + size)
            for full, part in zip(whole, components(block), strict=True):
                assert full[block].tobytes() == part.tobytes()

    _, mu, V, shifted, wider = whole
    delta = options["f"] - options["mu_B"]
    assert_allclose(shifted, mu + delta * options["beta_mean"].T)
    extra = np.zeros((4, 2, 2))
    for k, L in enumerate(options["beta_chol"]):
        extra[:, k, k] = np.diag(L @ L.T) * delta[:, k]**2
    assert_allclose(wider, V + extra)


def test_synthetic_arm_run(monkeypatch, tmp_path):
    """Seal A0M, A2M and S4 under both treatments (REGISTRATION.md, Outputs)."""
    fit = replace(next(f for f in configs.fits() if f.s == 24), origins=(2019, 2022))
    shifts = tuple(c for c in configs.combinations()
                   if c.base_cfg == fit.cfg and c.arm in ("A2M", "S4"))
    monkeypatch.setattr(synthetic_run, "schedule", lambda origins, sets: ((fit,), shifts))
    # Give the invented signal the first two horizons of each origin.
    mask = np.tile([[1., 1.], [1., 1.], [np.nan, np.nan], [np.nan, np.nan]], (13, 1))
    monkeypatch.setattr(forecasts, "signal_matrix", lambda name, variant=None: mask)
    with TemporaryDirectory(dir=tmp_path) as directory:
        job = synthetic_run.install(monkeypatch, Path(directory))
        job.run("--stage", "sensitivities")
        index = records.load(job.out / "arms.json")
        assert index["failed_fits"] == []
        assert index["counts"] == {"fits": 2, "paths": 2, "uniforms": 2, "combos": 8}
        for origin in fit.origins:
            data = configs.data(fit, origin)
            assert np.isnan(data["z"][:, 1]).all() and np.isnan(data["z_o"][1])
            root = job.out / "paths" / fit.cfg / fit.arm
            base = np.load(root / f"{origin}.pairs.npy")
            assert base.shape == (job.draws, 2, 4, 2) and np.isfinite(base).all()
            for shift in shifts:
                path = job.out / "combos" / fit.cfg / shift.treatment / shift.arm
                row = records.load(path / f"{origin}.json")
                pairs = np.load(path / f"{origin}.npy")
                assert pairs.shape == base.shape and np.isfinite(pairs).all()
                assert row["base_cfg"] == fit.cfg
                # Rows 36 and 37 are 2019's first two horizons. Only the
                # second earnings observation is suspended (target 2021).
                pay = [36, 37] if shift.treatment == "measured" else [36]
                assert row["used"] == ([[], []] if origin == 2019 else [[36, 37], pay])
                assert not np.array_equal(pairs[:, :, :2], base[:, :, :2])
                if shift.arm == "S4":
                    assert_array_equal(pairs[:, :, 2:], base[:, :, 2:])
