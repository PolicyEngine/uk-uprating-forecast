"""Synthetic checks for REGISTRATION.md, A2, A2M and the weight on the OBR."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from uprating_model import beta


@pytest.mark.parametrize("b_mu", [0.0, 0.5, 1.0])
def test_posterior_matches_conditioning_joint_gaussian(b_mu):
    rng = np.random.default_rng(91)
    h = np.array([2, 1, 3, 4, 3, 1, 2])
    n = len(h)
    r, delta = rng.normal(size=(2, n))
    noise = rng.normal(size=(n, n))
    C = noise @ noise.T + 0.3 * np.eye(n)
    mean, cov, chol = beta.posterior(r, delta, h, C, b_mu, b_sd=0.6, eta_sd=0.2)

    # Map independent standard normals for b, the four eta and the n errors
    # to the full joint Gaussian of (beta, r), then condition on its last n rows.
    weights = np.column_stack((np.full(4, 0.6), 0.2 * np.eye(4)))
    transform = np.block(
        [
            [weights, np.zeros((4, n))],
            [delta[:, None] * weights[h - 1], np.linalg.cholesky(C)],
        ]
    )
    joint = transform @ transform.T
    gain = np.linalg.solve(joint[4:, 4:], joint[4:, :4]).T
    expected_mean = b_mu + gain @ (r - b_mu * delta)
    expected_cov = joint[:4, :4] - gain @ joint[4:, :4]
    assert_allclose(mean, expected_mean, atol=1e-13, rtol=1e-13)
    assert_allclose(cov, expected_cov, atol=1e-13, rtol=1e-13)
    assert_allclose(chol, np.linalg.cholesky(expected_cov), atol=1e-13, rtol=1e-13)


def test_no_earlier_cells_gives_pooled_prior():
    empty = np.empty(0)
    C = np.empty((0, 0))
    cells = np.empty((0, 2), dtype=int)
    prior = np.full((4, 4), 0.25) + 0.0625 * np.eye(4)
    for mean, cov, chol in (
        beta.posterior(empty, empty, empty, C),
        beta.posterior_independent(empty, empty, cells, C),
    ):
        assert_array_equal(mean, np.full(4, 0.5))
        assert_array_equal(cov, prior)
        assert_allclose(chol @ chol.T, prior)


def test_independent_weights_count_only_supplied_cells_per_target():
    cells = np.array([[10, 3], [13, 1], [11, 2], [10, 2], [12, 1], [12, 2]])
    # Target years 13, 14, 13, 12, 13, 14, with unequal marginal variances.
    weights = np.array([1 / 3, 1 / 2, 1 / 3, 1, 1 / 3, 1 / 2])
    C = np.diag(np.arange(1.0, 7.0)) + 0.2
    r = np.array([1.5, -0.2, 1.1, 0.0, -1.3, 0.6])
    delta = np.array([-1.0, 1.4, -0.5, 2.2, 1.5, 0.3])
    mean, cov, chol = beta.posterior_independent(r, delta, cells, C, b_mu=1.0)

    prior = np.full((4, 4), 0.25) + 0.0625 * np.eye(4)
    precision = np.linalg.inv(prior)
    rhs = precision @ np.ones(4)
    for j, (_, h) in enumerate(cells):
        precision[h - 1, h - 1] += weights[j] * delta[j] ** 2 / C[j, j]
        rhs[h - 1] += weights[j] * delta[j] * r[j] / C[j, j]
    assert_allclose(mean, np.linalg.solve(precision, rhs))
    assert_allclose(cov, np.linalg.inv(precision))
    assert_allclose(chol @ chol.T, cov)


def _fixed_draw(arm):
    """One synthetic unpacked draw for REGISTRATION.md, Models."""
    L = np.array([[[1.2, 0.0], [0.45, 0.9]]])
    params = {
        "Phi": np.array([[[0.55, -0.25], [0.35, 0.45]]]),
        "m": np.array([[2.0, 4.0]]),
        "nu": np.array([6.5]),
        "L": L,
        "Sigma": L @ L.swapaxes(-1, -2),
    }
    if arm == "A0M":
        Lv = np.array([[[0.85, 0.0], [-0.5, 1.2]]])
        params.update(
            Psi=np.array([[0.5, 0.6]]),
            G=np.array([[0.9, -0.6]]),
            Lv=Lv,
            Sigma_v=Lv @ Lv.swapaxes(-1, -2),
        )
    return params


@pytest.mark.parametrize("arm", ["A0", "A0M"])
def test_empty_covariances_need_no_readings(arm):
    cells = np.empty((0, 2), dtype=int)
    info = {"var_mu": np.empty((0, 2))}
    cpi, earnings = beta.error_covariance(arm, _fixed_draw(arm), cells, info)
    assert cpi.shape == earnings.shape == (0, 0)


@pytest.mark.parametrize("arm", ["A0", "A0M"])
def test_covariance_against_simulated_cell_errors(arm):
    rng = np.random.default_rng(421)
    params = _fixed_draw(arm)
    cells = np.array([[3, 1], [0, 4], [0, 1], [1, 2], [2, 2], [4, 2], [1, 3]])
    info = {"var_mu": np.zeros((len(cells), 2))}
    years = np.arange(7)
    n = 100_000
    nu = params["nu"][0]
    # Simulate one set of innovations per year, shared across all cells.
    u = rng.standard_normal((len(years), n, 2)) @ params["L"][0].T
    if arm == "A0M":
        q = np.array([0.2, 7.0, 1.8, 0.5, 4.5, 3.0, 1.1])
        info.update(years=years, q=q[None, :])
        omega = (nu + q) / nu
        v = rng.standard_normal(u.shape) @ params["Lv"][0].T
        innovation = u + params["G"][0] * v
    else:
        omega = np.full(len(years), nu / (nu - 2))
        innovation = u

    errors = np.empty((len(cells), n, 2))
    for j, (o, h) in enumerate(cells):
        # At the origin the reading is known, so only u is uncertain.
        state = np.sqrt(omega[o]) * u[o]
        for t in range(o + 1, o + h + 1):
            state = state @ params["Phi"][0].T + np.sqrt(omega[t]) * innovation[t]
        errors[j] = state

    result = beta.error_covariance(arm, params, cells, info)
    for k, C in enumerate(result):
        empirical = np.cov(errors[:, :, k])
        # Gaussian sample covariance standard errors with yearly scales fixed.
        se = np.sqrt((np.outer(C.diagonal(), C.diagonal()) + C**2) / (n - 1))
        assert np.max(np.abs(empirical - C) / se) < 5


@pytest.mark.parametrize("arm", ["A0", "A0M"])
def test_shared_origin_year_and_disjoint_cells(arm):
    params = _fixed_draw(arm)
    cells = np.array([[8, 1], [9, 1], [11, 2]])
    info = {"var_mu": np.zeros((3, 2))}
    nu = params["nu"][0]
    if arm == "A0M":
        # Unsorted labels, including a year outside the cell set.
        info.update(
            years=np.array([9, 8, 10, 12, 13, 11, 7]),
            q=np.array([[4.0, 0.0, 0.2, 1.0, 3.0, 0.0, np.nan]]),
        )
        omega = (nu + 4.0) / nu
    else:
        omega = nu / (nu - 2)
    # Year 9 is shared, but its reading is known to the second cell.
    shared = omega * np.diag(params["Sigma"][0] @ params["Phi"][0].T)
    for k, C in enumerate(beta.error_covariance(arm, params, cells, info)):
        assert_allclose(C[0, 1], shared[k], atol=1e-14)
        assert_array_equal(C[:2, 2], [0.0, 0.0])


@pytest.mark.parametrize("arm", ["A0", "A0M"])
def test_random_draws_psd_averaging_and_cell_mean_variance(arm):
    rng = np.random.default_rng(637)
    cells = np.array([(o, h) for o in range(6) for h in range(1, 5)])
    years = np.arange(10)
    n, d = len(cells), 12
    params = {
        key: np.repeat(value, d, axis=0) for key, value in _fixed_draw(arm).items()
    }
    params["Phi"] = rng.uniform(-0.45, 0.45, size=(d, 2, 2))
    params["nu"] = rng.uniform(2.1, 28.0, size=d)
    params["L"] *= rng.uniform(0.4, 2.0, size=(d, 2, 2))
    params["Sigma"] = params["L"] @ params["L"].swapaxes(-1, -2)
    info = {"var_mu": np.zeros((n, 2))}
    if arm == "A0M":
        params["G"] = rng.normal(size=(d, 2))
        params["Lv"] *= rng.uniform(0.4, 2.0, size=(d, 2, 2))
        params["Sigma_v"] = params["Lv"] @ params["Lv"].swapaxes(-1, -2)
        info.update(years=years, q=rng.chisquare(2, size=(d, len(years))))

    single = []
    for i in range(d):
        row = {key: value[i : i + 1] for key, value in params.items()}
        row_info = info.copy()
        if arm == "A0M":
            row_info["q"] = info["q"][i : i + 1]
        Cd = beta.error_covariance(arm, row, cells, row_info)
        for C in Cd:
            assert_array_equal(C, C.T)
            assert np.linalg.eigvalsh(C).min() >= -1e-11
        single.append(Cd)

    info["var_mu"] = rng.uniform(0.01, 0.4, size=(n, 2))
    average = np.mean(single, axis=0)
    for k, C in enumerate(beta.error_covariance(arm, params, cells, info)):
        assert_allclose(C, average[k] + np.diag(info["var_mu"][:, k]), atol=1e-13)
        assert np.linalg.eigvalsh(C).min() > 0


@pytest.mark.parametrize("labels", [[1, 3, 4], [1, 2, 2, 3]])
def test_reading_years_must_cover_cell_once(labels):
    info = {
        "var_mu": np.zeros((1, 2)),
        "years": labels,
        "q": np.zeros((1, len(labels))),
    }
    with pytest.raises(ValueError, match="calendar year"):
        beta.error_covariance("A0M", _fixed_draw("A0M"), np.array([[1, 2]]), info)


@pytest.mark.parametrize("pairs", [(2500,), (50, 20)])
def test_truncated_one_weight_vector_per_variable_and_pair(pairs):
    rng = np.random.default_rng(806)
    mean = np.array([[0.5] * 4, [0.3] * 4])
    prior_chol = np.linalg.cholesky(0.25 + 0.0625 * np.eye(4))
    chol = np.stack([prior_chol, 0.7 * prior_chol])
    Z_beta = rng.standard_normal((*pairs, 2, 4))
    saved = Z_beta.copy()
    weights = beta.draw_truncated(mean, chol, Z_beta, rng)
    assert weights.shape == Z_beta.shape
    assert np.all((weights >= 0) & (weights <= 1))
    assert_array_equal(Z_beta, saved)
    first = mean + np.einsum("kij,...kj->...ki", chol, Z_beta)
    valid = np.all((first >= 0) & (first <= 1), axis=-1)
    assert valid.any() and not valid.all()
    assert_allclose(weights[valid], first[valid], atol=1e-14)

    # Broadcast one shift across each antithetic pair, including the forward layout.
    dev = rng.standard_normal((*pairs, 4, 2))
    base = np.stack([dev, -dev], axis=1)
    delta = rng.normal(size=(4, 2))
    combined = base + weights[:, None].swapaxes(-1, -2) * delta
    assert_allclose(combined[:, 0] - dev, combined[:, 1] + dev, atol=1e-14)


def test_truncated_rejects_whole_vector_only_for_failing_variable_and_pair():
    mean = np.full((2, 4), 0.5)
    chol = np.stack([0.125 * np.eye(4), 0.25 * np.eye(4)])
    Z_beta = np.zeros((3, 2, 4))
    Z_beta[1, 0] = [1.0, 2.0, 3.0, 5.0]  # Only the last horizon is out of bounds.
    Z_beta[1, 1] = [-2.0, 2.0, 1.0, 0.0]  # Both endpoints are allowed.
    rng = np.random.default_rng(58)
    weights = beta.draw_truncated(mean, chol, Z_beta, rng)

    reference = np.random.default_rng(58)
    expected = np.full_like(Z_beta, 0.5)
    expected[1, 0] += 0.125 * reference.standard_normal(4)
    expected[1, 1] = [0.0, 1.0, 0.75, 0.5]
    assert_array_equal(weights, expected)
    # Only one replacement is consumed for both members of the pair.
    assert rng.standard_normal() == reference.standard_normal()


def test_truncated_single_variable_uses_correlated_replacements():
    mean = np.array([0.3, 0.6, 0.4, 0.7])
    chol = np.linalg.cholesky(0.12 + 0.04 * np.eye(4))
    Z_beta = np.full((1, 4), 10.0)
    weights = beta.draw_truncated(mean, chol, Z_beta, np.random.default_rng(67))
    proposals = mean + np.random.default_rng(67).standard_normal((100, 4)) @ chol.T
    accepted = np.all((proposals >= 0) & (proposals <= 1), axis=1)
    assert_allclose(weights, proposals[accepted][:1])
