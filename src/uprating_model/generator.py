"""Forecast paths in percentage points (REGISTRATION.md, Forecast draws)."""

import numpy as np
from scipy.special import gammaincinv


def _streams(origin, k):
    """Spawn streams in the order in REGISTRATION.md, Software and seeds."""
    seed = np.random.SeedSequence([20261205, origin, k])
    return tuple(np.random.default_rng(s) for s in seed.spawn(4))


def crn(origin, k, n_draws=2500):
    """Return U, Z, Z_beta and log-score uniforms (REGISTRATION.md, Forecast draws)."""
    u, z, beta, mixture = _streams(origin, k)
    return (
        u.random((n_draws, 5)),
        z.standard_normal((n_draws, 5, 5)),
        beta.standard_normal((n_draws, 2, 4)),
        mixture.random((n_draws, 200, 5)),
    )


def _by_draw(value, U):
    """Align draw vectors with the first axis of U (REGISTRATION.md, Forecast draws)."""
    value = np.asarray(value, dtype=np.float64)
    return value.reshape(value.shape + (1,) * (np.ndim(U) - value.ndim))


def w_from_u(nu, U):
    """Unconditional annual scales at 1 - U (REGISTRATION.md, Forecast draws)."""
    nu = _by_draw(nu, U)
    # The chi-squared quantile is twice the unit-scale gamma quantile.
    return nu / (2 * gammaincinv(nu / 2, U))


def w_conditional(nu, q, k, U):
    """Origin scales given k readings (REGISTRATION.md, A0M, Forecast at origin o)."""
    nu = _by_draw(nu, U)
    q = _by_draw(q, U)
    return (nu + q) / (2 * gammaincinv((nu + k) / 2, U))


def _apply(matrix, vectors):
    """Apply each draw's matrix to its vectors (REGISTRATION.md, Models)."""
    return np.einsum("dij,d...j->d...i", matrix, vectors)


def _origin(arm, params, data):
    """Return centred mean, q and k at o (REGISTRATION.md, Models, A0 through S5)."""
    if arm not in ("A0", "A0M", "S5"):
        raise ValueError(f"Unknown base arm {arm!r}")
    lag = data["s"][-1] - params["m"]
    x = _apply(params["Phi"], lag)
    if arm == "A0":
        return x, 0.0, 0

    v = data["z_o"] - params["m"] - params["Psi"] * lag
    whitened = np.linalg.solve(params["Lv"], v[..., None])[..., 0]
    q = (whitened**2).sum(axis=1)
    x += params["G"] * v
    if arm == "S5":
        v_s = data["zS_o"] - params["m_S"] - params["psi_S"] * lag[:, 1]
        q += (v_s / params["sigma_vS"]) ** 2
        x[:, 1] += params["g_S"] * v_s
        return x, q, 3
    return x, q, 2


def _origin_draw(arm, params, data, U, Z):
    """Simulate year o for paths and gate 6 (REGISTRATION.md, Forecast at origin o)."""
    x, q, k = _origin(arm, params, data)
    w = w_conditional(params["nu"], q, k, U) if k else w_from_u(params["nu"], U)
    # The observed surprises are already in x. Only u changes sign.
    dev = np.sqrt(w)[..., None] * _apply(params["L"], Z[..., :2])
    return x, w, dev


def forecast_weights(arm, params, data, U):
    """Transform (draw, ..., 5) uniforms (REGISTRATION.md, Log-score w paths)."""
    nu = params["nu"]
    if arm in ("A0", "B1"):
        return w_from_u(nu, U)
    _, q, k = _origin(arm, params, data)
    w = np.empty_like(U, dtype=np.float64)
    w[..., 0] = w_conditional(nu, q, k, U[..., 0])
    w[..., 1:] = w_from_u(nu, U[..., 1:])
    return w


def _means(params, x, steps):
    """Propagate the centred origin through future years (REGISTRATION.md, Models)."""
    means = np.empty((len(x), steps, 2))
    for h in range(steps):
        x = _apply(params["Phi"], x)
        means[:, h] = params["m"] + x
    return means


def _b1_means(params, f):
    """B1 deviations are centred on f (REGISTRATION.md, A1 and A1′)."""
    if np.shape(f) != (4, 2):
        raise ValueError("B1 requires f of shape (4, 2)")
    return np.broadcast_to(np.asarray(f, dtype=np.float64), (len(params["nu"]), 4, 2))


def _pairs(arm, params, means, dev, w, Z):
    """Advance all pairs from o (REGISTRATION.md, Forecast draws, Forward distributions)."""
    draws, pairs, steps = w.shape
    out = np.empty((draws, 2, pairs, steps, 2))
    L = params["L_F"] if arm == "B1" else params["L"]
    if arm in ("A0M", "S5"):
        bridge = params["G"][:, :, None] * params["Lv"]
    for h in range(steps):
        z = Z[:, :, h]
        shock = _apply(L, z[..., :2])
        if arm in ("A0M", "S5"):
            shock += _apply(bridge, z[..., 2:4])
        if arm == "S5":
            shock[..., 1] += (params["g_S"] * params["sigma_vS"])[:, None] * z[..., 4]
        dev = _apply(params["Phi"], dev) + np.sqrt(w[:, :, h, None]) * shock
        out[:, 0, :, h] = means[:, None, h] + dev
        out[:, 1, :, h] = means[:, None, h] - dev
    return out


def paths(arm, params, data, U, Z, f=None):
    """Return pairs (D, 2, 4, 2) and means (D, 4, 2) (REGISTRATION.md, Forecast draws)."""
    if arm == "B1":
        means = _b1_means(params, f)
        dev = np.zeros_like(means[:, 0])
    else:
        x, _, dev = _origin_draw(arm, params, data, U[:, 0], Z[:, 0])
        means = _means(params, x, 4)
    w = w_from_u(params["nu"], U[:, 1:])
    pairs = _pairs(arm, params, means, dev[:, None], w[:, None], Z[:, None, 1:])
    return pairs[:, :, 0], means


def combine(base, mu_B, f, beta_mean, beta_chol, Z_beta):
    """Shift both members together (REGISTRATION.md, A2, A2M and the weight on the OBR).

    mu_B and f are (4, 2). Stack the two variables' posterior means and factors
    as (2, 4) and (2, 4, 4), so the horizon index comes last in each beta draw.
    """
    beta = beta_mean + np.einsum("kij,dkj->dki", beta_chol, Z_beta)
    shift = beta.transpose(0, 2, 1) * (f - mu_B)
    return base + shift[:, None]


def gaussian_components(
    arm, params, data, w_paths, f=None, *, mu_B=None, beta_mean=None, beta_chol=None
):
    """Conditional cell Gaussians (REGISTRATION.md, Secondary scores).

    Given scales (D, P, 5) from forecast_weights, return means (D, P, 4, 2)
    broadcast over P and covariances (D, P, 4, 2, 2). B1 requires f. For a
    combination pass its base arm and all four combination inputs as in combine.
    """
    draws, paths_per_draw, _ = w_paths.shape
    phi = params["Phi"][:, None]
    if arm == "B1":
        means = _b1_means(params, f)
        innovation = params["Sigma_F"]
        V = np.zeros((draws, paths_per_draw, 2, 2))
    else:
        x, _, _ = _origin(arm, params, data)
        means = _means(params, x, 4)
        innovation = params["Sigma"]
        # At o, only u is random given the readings and w.
        V = w_paths[..., 0, None, None] * innovation[:, None]
        if arm in ("A0M", "S5"):
            G = params["G"]
            innovation = innovation + G[:, :, None] * params["Sigma_v"] * G[:, None, :]
        if arm == "S5":
            innovation[:, 1, 1] += (params["g_S"] * params["sigma_vS"]) ** 2

    cov = np.empty((draws, paths_per_draw, 4, 2, 2))
    for h in range(4):
        V = phi @ V @ phi.swapaxes(-1, -2)
        V += w_paths[..., h + 1, None, None] * innovation[:, None]
        cov[:, :, h] = V

    if any(a is not None for a in (mu_B, beta_mean, beta_chol)):
        if arm not in ("A0", "A0M") or any(
            a is None for a in (f, mu_B, beta_mean, beta_chol)
        ):
            raise ValueError("Combination requires A0 or A0M, f, mu_B, beta_mean and beta_chol")
        delta = f - mu_B
        means = means + delta * beta_mean.T
        # Integrate independent variable weights after the base recursion.
        extra = delta**2 * (beta_chol**2).sum(axis=-1).T
        cov[..., 0, 0] += extra[:, 0]
        cov[..., 1, 1] += extra[:, 1]
    return np.broadcast_to(means[:, None], cov.shape[:-1]), cov


def forward(arm, params, data, seed_k=0, *, return_z_beta=False):
    """Generate 2027–2038 paths (REGISTRATION.md, Forward distributions).

    Returns (R, 2, 20, 12, 2). Set return_z_beta to also receive the shared
    (R, 20, 2, 4) normals for the two forward beta mappings.
    """
    if arm not in ("A0", "A0M"):
        raise ValueError("Forward paths require A0 or A0M")
    u, z, beta, _ = _streams(2026, seed_k)
    draws = len(params["nu"])
    U = u.random((draws, 20, 12))
    Z = z.standard_normal((draws, 20, 12, 4))
    Z_beta = beta.standard_normal((draws, 20, 2, 4))
    x = data["s"][-1] - params["m"]
    means = _means(params, x, 12)
    dev = np.zeros((draws, 1, 2))
    w = w_from_u(params["nu"], U)
    pairs = _pairs(arm, params, means, dev, w, Z)
    if return_z_beta:
        return pairs, Z_beta
    return pairs
