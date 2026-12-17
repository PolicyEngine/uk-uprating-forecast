"""Synthetic checks of REGISTRATION.md, Power simulation."""

import json

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from uprating_model import (
    arms, beta, generator, inference, params, posterior, power, sbc, scores, seeds,
)


THETA = np.array([
    0.55, 0.1, -0.2, 0.45, 0.2, -0.1, 0.32, np.log(8), 1.9, 4.2,
    0.8, 0.65, 0.7, 0.55, -0.35, 0.2, -0.45,
])
S0 = np.array([1.5, 3.5])
SEED = [95, 3, 7]


@pytest.fixture
def pool(monkeypatch):
    """Use small synthetic fits and unregistered streams (REGISTRATION.md, Software and seeds)."""
    monkeypatch.setattr(power, "N_DRAWS", 200)
    monkeypatch.setattr(seeds, "permutation", lambda j: [96, j])
    rows = THETA + np.random.default_rng(97).normal(0, 0.04, (8, 17))
    rows[3, :4] = [0.98, 0, 0, 0.5]
    stable = power.pool(rows.reshape(4, 2, 17))
    assert_array_equal(stable, np.delete(rows, 3, axis=0))
    return stable


def test_predictive_moments():
    """Check A0M's conditional mean and covariance (REGISTRATION.md, Forecast draws)."""
    rng = np.random.default_rng(98)
    data = sbc.simulate("A0M", THETA, 2010, S0, rng)
    data["z_o"] = np.array([4.9, 2.6])
    p = params.unpack("A0M", THETA[None])
    mean, cov = power.moments(p, data)
    assert mean.shape == (4, 2) and cov.shape == (4, 2, 2)

    # Keep just the positive path so all 200,000 draws are independent.
    n, batch = 200_000, 20_000
    repeated = {key: np.repeat(value, batch, axis=0) for key, value in p.items()}
    paths = np.empty((n, 4, 2))
    for start in range(0, n, batch):
        U, Z = rng.random((batch, 5)), rng.standard_normal((batch, 5, 5))
        pairs, _ = generator.paths("A0M", repeated, data, U, Z)
        paths[start:start + batch] = pairs[:, 0]
    centred = paths - paths.mean(axis=0)
    products = centred[..., :, None] * centred[..., None, :]
    assert np.all(abs(paths.mean(axis=0) - mean) < 6 * paths.std(axis=0) / np.sqrt(n))
    assert np.all(abs(products.mean(axis=0) - cov) < 6 * products.std(axis=0) / np.sqrt(n))


def test_errors_and_iid_sensitivity():
    """Check all 8 margins and cross-correlations (REGISTRATION.md, The synthetic forecaster)."""
    n = 100_000
    tau = np.tile(np.arange(1.0, 9.0).reshape(4, 2), (n, 1))
    e, iid = power._errors(np.random.default_rng(99), tau)
    lag = np.abs(np.subtract.outer(np.arange(4), np.arange(4)))
    within = 0.3 + 0.7 * 0.7**lag
    corr = np.kron([[1, 0.5], [0.5, 1]], within)
    for errors, target in ((e, corr), (iid, np.eye(8))):
        x = (errors / tau).reshape(n, 4, 2).transpose(0, 2, 1).reshape(n, 8)
        assert_allclose(x.mean(axis=0), 0, atol=0.009)
        assert_allclose(x.var(axis=0), 0.25, atol=0.006)
        assert_allclose(np.corrcoef(x.T), target, atol=0.016)
    raw = np.random.default_rng(99).standard_normal((n, 10))
    expected = raw[:, 2:].reshape(n, 2, 4).transpose(0, 2, 1).reshape(-1, 2)
    assert_array_equal(iid, 0.5 * tau * expected)


def test_replication_streams_and_replay(pool, monkeypatch):
    """Rebuild a replication from seeds and from JSON (REGISTRATION.md, Power simulation)."""
    truth, history, errors, plugin, _ = np.random.SeedSequence(SEED).spawn(5)
    starts, draws, weights = plugin.spawn(3)
    expected_starts = params.prior_draw("A0M", np.random.default_rng(starts), 4)
    mode = power._mode
    calls = []

    def fit(data, starts):
        calls.append(data["years"][-1] + 1)
        assert_array_equal(starts, expected_starts)
        return mode(data, starts)

    monkeypatch.setattr(power, "_mode", fit)
    rep = power.Replication(SEED, pool, S0)
    other = power.Replication(SEED, pool, S0)
    assert calls == list(inference.ORIGINS) * 2
    record = json.loads(json.dumps(rep.record(), allow_nan=False))
    assert record["seed"] == SEED and len(record["mode_info"]) == 13
    assert rep.index == record["index"] == np.random.default_rng(truth).integers(len(pool))
    assert_array_equal(rep.theta, pool[rep.index])
    assert rep.modes.shape == (13, 17)
    full = sbc.simulate("A0M", rep.theta, 2027, S0, np.random.default_rng(history))
    assert_array_equal(rep.y, full["s"][inference.CELLS.sum(axis=1) - 1993])
    for i, o in enumerate(inference.ORIGINS):
        data = rep.data[o]
        for key in ("years", "s", "z"):
            assert_array_equal(data[key], full[key][:o - (1994 if key == "z" else 1993)])
        assert_array_equal(data["z_o"], full["z"][o - 1994])
        logp = posterior.logpost("A0M", rep.modes[i:i + 1], data)[0]
        assert rep.mode_info[o]["logpost"] == pytest.approx(logp)
    expected = power._errors(np.random.default_rng(errors), rep.tau)
    assert_array_equal(rep.e, expected[0])
    assert_array_equal(rep.e_iid, expected[1])
    Z = np.random.default_rng(draws).standard_normal((52, 200, 2))
    Z_beta = np.random.default_rng(weights).standard_normal((13, 200, 2, 4))
    assert_array_equal(rep.Z_beta, Z_beta)
    mean, cov = power.moments(params.unpack("A0M", rep.modes[:1]), rep.data[2010])
    assert_array_equal(rep.mu_B[:4], mean)
    expected = mean[:, None] + Z[:4] @ np.linalg.cholesky(cov).swapaxes(-1, -2)
    assert_allclose(rep.base_draws[:4], expected)

    monkeypatch.setattr(power, "_mode", lambda *a: pytest.fail("unexpected refit"))
    saved = power.Replication(SEED, pool, S0, modes=record["modes"])
    for key in ("theta", "y", "mu_star", "tau", "e", "e_iid", "modes", "mu_B",
                "base_draws", "Z_beta", "base_score"):
        for rebuilt in (other, saved):
            assert_array_equal(getattr(rebuilt, key), getattr(rep, key))
    for form, iid in (("base", True), ("oracle", False)):
        result = rep.evaluate(form, 0.25, iid=iid)
        for rebuilt in (rep, other, saved):
            again = rebuilt.evaluate(form, 0.25, iid=iid)
            for key in ("base", "delta"):
                assert again[key].shape == (52,) and np.isfinite(again[key]).all()
                assert again[key].tobytes() == result[key].tobytes()


def test_plugin_weights_and_scores(pool):
    """Check real-time beta and per-draw shifts (REGISTRATION.md, A2 and A2M)."""
    modes = pool[np.arange(13) % len(pool)]
    rep = power.Replication(SEED, pool, S0, modes=modes)
    assert_allclose(rep.forecast("base", 0, iid=True), rep.mu_B + rep.e_iid)
    rep.e.fill(0)
    assert_allclose(rep.forecast("oracle", 1), rep.y, atol=1e-14)
    f = rep.forecast("oracle", 0.25)
    assert_allclose(f, 0.75 * rep.mu_star + 0.25 * rep.y)
    result = rep.evaluate("oracle", 0.25)
    perms = scores.permutations(200)
    base = scores.energy_score(rep.base_draws, rep.y, perms)
    assert_array_equal(result["base"], base)

    laplace = np.random.SeedSequence(SEED).spawn(5)[3].spawn(4)[3].spawn(13)
    var_mu = np.zeros_like(rep.y)
    for i, o in enumerate(inference.ORIGINS):
        kept, var_mu[4 * i:4 * i + 4], info = power._laplace(rep.data[o], modes[i], laplace[i])
        assert rep.mode_info[o]["laplace_kept"] == info["laplace_kept"] == len(kept["m"]) > 1
    assert_array_equal(rep.var_mu, var_mu)
    assert (var_mu > 0).all()
    for i, count in ((0, 0), (1, 0), (2, 1), (3, 3), (4, 6), (5, 10), (12, 38)):
        o = 2010 + i
        previous = inference.CELLS.sum(axis=1) < o
        cells = inference.CELLS[previous]
        assert len(cells) == count
        # C is the registered mean of C_d over the Laplace draws plus var mu.
        p, _, _ = power._laplace(rep.data[o], modes[i], laplace[i])
        years = np.arange(2010, o)
        lag = rep.full["s"][years - 1994][None] - p["m"][:, None]
        v = rep.full["z"][years - 1994][None] - p["m"][:, None] - lag * p["Psi"][:, None]
        q = np.einsum("dti,dij,dtj->dt", v, np.linalg.inv(p["Sigma_v"]), v)
        info = {"years": years, "q": q, "var_mu": var_mu[previous]}
        C = beta.error_covariance("A0M", p, cells, info)
        group = slice(4 * i, 4 * i + 4)
        assert_allclose(rep.C[o], C, rtol=1e-12, atol=1e-14)
        shifted = rep.base_draws[group].copy()
        for k in range(2):
            r, gap = (rep.y - rep.mu_B)[:, k], (f - rep.mu_B)[:, k]
            matrix = rep.C[o][k]
            if count:
                assert np.linalg.eigvalsh(matrix)[0] > 1e-6 * np.linalg.eigvalsh(matrix)[-1]
            mean, cov, L = beta.posterior(r[previous], gap[previous], cells[:, 1], matrix)
            if not count:
                assert_allclose(mean, 0.5)
                assert_allclose(cov, 0.25 + np.eye(4) * 0.0625)
            weights = mean[:, None] + L @ rep.Z_beta[i, :, k].T
            shifted[:, :, k] += weights * gap[group, None]
        expected = scores.energy_score(shifted, rep.y[group], perms) - base[group]
        assert_allclose(result["delta"][group], expected, atol=1e-13)


def test_single_mode_constraints(pool):
    """Why C needs parameter spread (power_choices.md item 8, amended)."""
    modes = pool[np.arange(13) % len(pool)]
    rep = power.Replication(SEED, pool, S0, modes=modes)
    earlier = inference.CELLS.sum(axis=1) < 2022
    cells = inference.CELLS[earlier]
    single = power._covariance(params.unpack("A0M", modes[-1:]), rep.data[2022], earlier,
                               np.zeros_like(rep.y))
    phi = modes[-1, :4].reshape(2, 2)
    # Cayley-Hamilton applied to the three adjacent-origin differences.
    A = np.zeros((8, len(cells)))
    for i, o in enumerate(range(2010, 2018)):
        for h, c in enumerate([np.linalg.det(phi), -np.trace(phi), 1.0], start=2):
            A[i, np.all(cells == [o, h], axis=1)] = c
            A[i, np.all(cells == [o + 1, h - 1], axis=1)] = -c
    assert np.linalg.matrix_rank(A) == 8
    f = rep.forecast("base", 0.25)
    for k, C in enumerate(single):
        assert_allclose(A @ C, 0, atol=1e-13)
        # The Laplace C has no such null space.
        assert np.linalg.norm(A @ rep.C[2022][k] @ A.T) > 1e-6
        r = (rep.y - rep.mu_B)[earlier, k]
        gap = (f - rep.mu_B)[earlier, k]
        design = gap[:, None] * np.eye(4)[cells[:, 1] - 1]
        best = np.linalg.lstsq(A @ design, A @ r, rcond=None)[0]
        # Here no beta can give the residuals required by the singular model.
        assert np.linalg.norm(A @ (r - design @ best)) > 1e-6


def test_mcmc_paths_and_failed_origin(pool, monkeypatch):
    """Exercise antithetic pairs and gate failures (REGISTRATION.md, Plug-in check)."""
    n = 10
    monkeypatch.setattr(power, "MCMC_DRAWS", n)
    rep = power.Replication(SEED, pool, S0, modes=np.tile(THETA, (13, 1)))
    draws = np.insert(pool, 2, THETA, axis=0)
    draws[2, :4] = [1, 0, 0, 1]
    calls = []
    p = params.unpack("A0M", pool[np.arange(n) * len(pool) // n])
    u, z, b, _ = np.random.SeedSequence(SEED, spawn_key=(4, 0, 1)).spawn(4)
    U = np.random.default_rng(u).random((n, 5))
    Z = np.random.default_rng(z).standard_normal((n, 5, 5))
    Z_beta = np.random.default_rng(b).standard_normal((n, 2, 4))
    paths, means = generator.paths("A0M", p, rep.data[2010], U, Z)
    error_covariance = beta.error_covariance
    checked = []

    def covariance(arm, params, cells, z_info):
        assert not np.any(cells[:, 0] == 2011)
        first = cells[:, 0] == 2010
        if first.any():
            checked.append(len(cells))
            h = cells[first, 1]
            assert_allclose(z_info["var_mu"][first], means.var(axis=0)[h - 1])
        return error_covariance(arm, params, cells, z_info)

    def fit(arm, data, seed_ints):
        i = len(calls) % 13
        assert arm == "A0M" and data["years"][-1] == 2009 + i
        assert seed_ints.spawn_key == (4, i, 0)
        calls.append(i)
        return {"draws": draws.reshape(4, 2, 17), "accept": [0.23] * 4,
                "passed": i != 1, "rerun": i == 1}

    monkeypatch.setattr(arms, "fit", fit)
    monkeypatch.setattr(beta, "error_covariance", covariance)
    result = power.mcmc_check(rep, "oracle", 0.25)
    assert calls == list(range(13))
    assert checked[0] == 1 and checked[-1] == 34
    assert result["fits"][2011]["rerun"] and not result["fits"][2011]["passed"]
    assert_array_equal(np.isnan(result["delta"]), inference.CELLS[:, 0] == 2011)
    assert_array_equal(power.mcmc_check(rep, "oracle", 0.25)["delta"], result["delta"])

    base = paths.reshape(2 * n, 4, 2)
    L = np.linalg.cholesky(0.25 + np.eye(4) * 0.0625)
    weights = (0.5 + Z_beta @ L.T).transpose(0, 2, 1)
    gap = rep.forecast("oracle", 0.25)[:4] - base.mean(axis=0)
    shifted = base + np.repeat(weights * gap, 2, axis=0)
    perms = scores.permutations(2 * n)
    es = [scores.energy_score(X.transpose(1, 0, 2), rep.y[:4], perms) for X in (base, shifted)]
    assert_allclose(result["delta"][:4], es[1] - es[0], atol=1e-13)

    # The base form centres f on the MCMC arm's own mean (power_choices.md item 15).
    based = power.mcmc_check(rep, "base", 0.25)
    assert_array_equal(np.isnan(based["delta"]), inference.CELLS[:, 0] == 2011)
    mu = base.mean(axis=0)
    f = mu + 0.25 * (rep.y[:4] - mu) + rep.e[:4]
    shifted = base + np.repeat(weights * (f - mu), 2, axis=0)
    es = [scores.energy_score(X.transpose(1, 0, 2), rep.y[:4], perms) for X in (base, shifted)]
    assert_allclose(based["delta"][:4], es[1] - es[0], atol=1e-13)
    assert not np.allclose(f, rep.forecast("base", 0.25)[:4])


def test_hessian_and_laplace_on_a_known_posterior(monkeypatch):
    """Recover a Gaussian posterior's curvature and spread (power_choices.md item 8)."""
    rng = np.random.default_rng(98)
    B = rng.normal(size=(17, 17))
    A = B @ B.T / 17 + np.eye(17)
    centre = THETA.copy()
    monkeypatch.setattr(power.posterior, "logpost",
                        lambda arm, rows, data: -0.5 * np.einsum("ni,ij,nj->n", rows - centre, A, rows - centre))
    assert_allclose(power._hessian(None, centre), -A, rtol=1e-5, atol=1e-5)
    monkeypatch.setattr(power, "LAPLACE_DRAWS", 20_000)
    monkeypatch.setattr(power, "_means", lambda p, data: p["m"][:, None].repeat(4, 1))
    seed = np.random.SeedSequence([95, 12])
    kept, var_mu, info = power._laplace(None, centre, seed)
    assert info == {"laplace_kept": len(kept["m"]), "laplace_used": len(kept["m"]), "laplace_blocks": 1,
                    "laplace_uncut": False, "hessian_floored": 0}
    rows = np.random.default_rng(np.random.SeedSequence([95, 12])).standard_normal((20_000, 17))
    w, Q = np.linalg.eigh(A)
    draws = centre + (rows / np.sqrt(w)) @ Q.T
    stable = power.pool(draws[None])
    assert len(stable) == len(kept["m"])
    expected = params.unpack("A0M", stable)
    for key, value in expected.items():
        # The draws use the finite-difference curvature, so agree to its accuracy.
        assert_allclose(kept[key], value, rtol=1e-6, atol=1e-6)
    assert_allclose(var_mu, np.var(expected["m"], axis=0)[None].repeat(4, 0), rtol=1e-5)
    # Draws above the cut are dropped, as the retained rule drops them.
    assert 0 < len(stable) <= 20_000


def test_laplace_top_up_and_uncut_fallback(monkeypatch):
    """Continue the stream when few draws are kept, else drop the cut (power_choices.md A6)."""
    sd = 0.5 * 1.1 ** np.arange(17)
    sd[:4] = [0.01, 1e-4, 1.1e-4, 1.2e-4]
    monkeypatch.setattr(power, "_means", lambda p, data: p["m"][:, None].repeat(4, 1))
    seed = np.random.SeedSequence([95, 13])
    for phi, blocks in ((0.994, None), (1.2, power.LAPLACE_BLOCKS)):
        centre = THETA.copy()
        centre[:4] = [phi, 0.0, 0.0, 0.5]
        monkeypatch.setattr(power.posterior, "logpost",
                            lambda arm, rows, data, c=centre: -0.5 * (((rows - c) / sd) ** 2).sum(axis=1))
        kept, var_mu, info = power._laplace(None, centre, seed)
        # Rebuild the stream from the code's own curvature (its stencil is pinned below).
        w, Q = np.linalg.eigh(-power._hessian(None, centre))
        rng = np.random.default_rng(np.random.SeedSequence([95, 13]))
        z = rng.standard_normal((info["laplace_blocks"] * power.LAPLACE_DRAWS, 17))
        draws = centre + (z / np.sqrt(np.maximum(w, power.EIGEN_FLOOR * w[-1]))) @ Q.T
        stable = power.pool(draws[None])
        if blocks is None:
            # About 8% of each block lies below the cut: one block keeps too few.
            assert info["laplace_blocks"] > 1 and not info["laplace_uncut"]
            assert len(power.pool(draws[None, :power.LAPLACE_DRAWS])) < power.LAPLACE_MIN
            assert len(stable) == info["laplace_kept"] == info["laplace_used"] >= power.LAPLACE_MIN
            assert len(power.pool(draws[None, :-power.LAPLACE_DRAWS])) < power.LAPLACE_MIN
            expected = params.unpack("A0M", stable)
        else:
            # Nothing lies below the cut: the first block is used without it.
            assert info["laplace_blocks"] == blocks and len(stable) == 0
            assert info["laplace_uncut"] and info["laplace_kept"] == 0
            assert info["laplace_used"] == power.LAPLACE_DRAWS
            expected = params.unpack("A0M", draws[:power.LAPLACE_DRAWS])
        for key, value in expected.items():
            assert_array_equal(kept[key], value)
        assert np.isfinite(var_mu).all()


def test_laplace_draws_give_usable_covariances(monkeypatch):
    """Top-up and uncut draws give finite, positive definite C at every origin (power_choices.md A6)."""
    full = sbc.simulate("A0M", THETA, 2027, S0, np.random.default_rng(np.random.SeedSequence([95, 14])))
    # A flat curvature of 10^4 puts every parameter's spread at 0.01 about the centre.
    monkeypatch.setattr(power, "_hessian", lambda data, x: -1e4 * np.eye(17))
    origins = power._ORIGINS
    for phi in (0.994, 1.2):
        centre = THETA.copy()
        centre[:4] = [phi, 0.0, 0.0, 0.5]
        var_mu, draws, infos = np.zeros((4 * len(origins), 2)), {}, []
        for i, o in enumerate(origins):
            data = power._at_origin(full, o)
            draws[o], var_mu[4 * i:4 * i + 4], info = power._laplace(
                data, centre, np.random.SeedSequence([95, 14, o]))
            infos.append(info)
        if phi > 1:
            assert all(i["laplace_uncut"] and i["laplace_kept"] == 0 for i in infos)
        else:
            assert any(i["laplace_blocks"] > 1 for i in infos)
            assert not any(i["laplace_uncut"] for i in infos)
        assert np.isfinite(var_mu).all() and (var_mu > 0).all()
        for o in origins:
            C = power._covariance(draws[o], power._at_origin(full, o), power._TARGETS < o, var_mu)
            for k in range(2):
                assert np.isfinite(C[k]).all()
                if C[k].size:
                    np.linalg.cholesky(C[k])


def test_hessian_stencil_and_batched_means(pool, monkeypatch):
    """Pin A2's stencil off a quadratic, and batch the Laplace means (power_choices.md A2)."""
    rep = power.Replication(SEED, pool, S0, modes=pool[np.arange(13) % len(pool)])
    rows = pool[:5]
    batched = power._means(params.unpack("A0M", rows), rep.data[2016])
    for d, row in enumerate(rows):
        assert_allclose(batched[d], power.moments(params.unpack("A0M", row[None]), rep.data[2016])[0],
                        rtol=1e-13, atol=1e-14)
    # f = -x0^2/2 - x0^4: the mixed stencil's diagonal steps 2h, so H00 = -1 - 8 h^2.
    monkeypatch.setattr(power.posterior, "logpost",
                        lambda arm, x, data: -0.5 * x[:, 0] ** 2 - x[:, 0] ** 4 - 0.5 * (x[:, 1:] ** 2).sum(axis=1))
    h = np.finfo(np.float64).eps ** 0.25
    H = power._hessian(None, np.zeros(17))
    # A diagonal step of h instead of 2h would give -1 - 2 h^2, about 9e-8 away.
    assert H[0, 0] == pytest.approx(-1 - 8 * h**2, rel=0, abs=1e-12)
    assert_allclose(H[1:, 1:], -np.eye(16), atol=1e-6)
