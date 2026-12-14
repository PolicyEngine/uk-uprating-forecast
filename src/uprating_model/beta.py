"""OBR combination weights (REGISTRATION.md, A2, A2M and the weight on the OBR)."""

import numpy as np


def _cell_axes(cells):
    """Split the earlier (origin, horizon) cells in REGISTRATION.md, A2 and A2M."""
    cells = np.asarray(cells)
    if (
        cells.ndim != 2
        or cells.shape[1] != 2
        or not np.isfinite(cells).all()
        or not np.all(cells == np.floor(cells))
    ):
        raise ValueError("expected (n, 2) integer (origin, horizon) cells")
    origin, h = cells.astype(np.int64, copy=False).T
    if np.any((h < 1) | (h > 4)):
        raise ValueError("horizons must be in 1..4")
    return origin, h


def posterior(r, delta, h, C, b_mu=0.5, b_sd=0.5, eta_sd=0.25):
    """Condition one variable's weights (REGISTRATION.md, A2 and A2M).

    r, delta and h are (n,) in earlier-cell order, with horizons 1 through 4.
    C is their positive definite (n, n) error covariance. Return the mean
    (4,), covariance (4, 4) and lower Cholesky factor (4, 4) in horizon order.
    """
    r = np.asarray(r, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    h = np.asarray(h)
    C = np.asarray(C, dtype=np.float64)
    n = r.size
    if r.shape != (n,) or delta.shape != (n,) or h.shape != (n,) or C.shape != (n, n):
        raise ValueError("expected r, delta, h of shape (n,) and C of shape (n, n)")
    if not np.isin(h, [1, 2, 3, 4]).all():
        raise ValueError("horizons must be in 1..4")

    eye = np.eye(4)
    mean = np.full(4, b_mu, dtype=np.float64)
    cov = b_sd**2 + eta_sd**2 * eye
    if n:
        design = delta[:, None] * eye[h.astype(np.int64) - 1]
        # Whiten the likelihood and update the precision about the prior mean.
        rhs = np.column_stack((design, r - design @ mean))
        white = np.linalg.solve(np.linalg.cholesky(C), rhs)
        X, y = white[:, :4], white[:, 4]
        precision = np.linalg.solve(cov, eye) + X.T @ X
        cov = np.linalg.solve(precision, eye)
        cov = (cov + cov.T) / 2
        mean += cov @ (X.T @ y)
    return mean, cov, np.linalg.cholesky(cov)


def posterior_independent(r, delta, cells, C, b_mu=0.5, b_sd=0.5, eta_sd=0.25):
    """Use the independent 1/n(T) likelihood (REGISTRATION.md, Sensitivities).

    As in posterior, with (n, 2) earlier (origin, horizon) cells replacing h.
    Keep each marginal variance C[j, j]. Weighting its log likelihood by
    1/n(T) multiplies that variance by the count for its target year.
    """
    origin, h = _cell_axes(cells)
    C = np.asarray(C, dtype=np.float64)
    if C.shape != (len(h), len(h)):
        raise ValueError("C must have one row and column per cell")
    _, index, counts = np.unique(origin + h, return_inverse=True, return_counts=True)
    weighted = np.diag(np.diag(C) * counts[index])
    return posterior(r, delta, h, weighted, b_mu, b_sd, eta_sd)


def _shock_covariance(powers, scale, omega, selector):
    """Propagate shared yearly shocks (REGISTRATION.md, A2 and A2M)."""
    # For each draw and variable, project one shock onto all pairs of lags.
    # Average these small 5 x 5 matrices before expanding to the cells.
    projected = powers @ scale[:, None] @ powers.swapaxes(-1, -2)
    by_year = np.einsum("dt,dkij->tkij", omega, projected, optimize=True) / len(powers)
    # Each (year, cell) selects its lag, or no lag if the shock is absent.
    select = selector[:, None].astype(np.float64)
    return (select @ by_year @ select.swapaxes(-1, -2)).sum(axis=0)


def error_covariance(arm, params, cells, z_info):
    """Return (C_cpi, C_earnings), each (n, n), for REGISTRATION.md, A2 and A2M.

    cells is (n, 2) of earlier (origin, horizon) pairs. params holds D current
    origin draws of Phi and Sigma (D, 2, 2), nu (D,), and for A0M also G
    (D, 2) and Sigma_v (D, 2, 2). z_info["var_mu"] is (n, 2) in CPI, earnings
    order, each variance computed over that cell's own origin draws.

    For A0M, z_info["years"] (Y,) labels the columns of z_info["q"] (D, Y).
    Each year from any cell's origin through its target must appear once.
    q[d, i] is the two-reading quadratic form for years[i] under draw d.
    """
    if arm not in ("A0", "A0M"):
        raise ValueError("expected A0 or A0M")
    origin, h = _cell_axes(cells)
    var_mu = np.asarray(z_info["var_mu"], dtype=np.float64)
    if var_mu.shape != (len(h), 2):
        raise ValueError("expected var_mu of shape (n, 2)")
    if not np.isfinite(var_mu).all() or (var_mu < 0).any():
        raise ValueError("expected finite, nonnegative variances in var_mu")
    if not len(h):
        return np.empty((0, 0)), np.empty((0, 0))

    phi = np.asarray(params["Phi"], dtype=np.float64)
    sigma = np.asarray(params["Sigma"], dtype=np.float64)
    nu = np.asarray(params["nu"], dtype=np.float64)
    d = nu.size
    if not d or nu.shape != (d,) or not np.all(nu > 2):
        raise ValueError("expected a nonempty vector of nu > 2")
    if phi.shape != (d, 2, 2) or sigma.shape != (d, 2, 2):
        raise ValueError("expected Phi and Sigma of shape (D, 2, 2)")

    # powers[d, k, i] is row k of the ith matrix power of Phi for draw d.
    powers = np.empty((d, 2, 5, 2))
    powers[:, :, 0] = np.eye(2)
    for i in range(1, 5):
        powers[:, :, i] = phi @ powers[:, :, i - 1]
    lag = np.arange(5)
    year_at_lag = (origin + h)[:, None] - lag
    active = lag <= h[:, None]
    years = np.unique(year_at_lag[active])
    in_year = years[:, None, None] == year_at_lag

    if arm == "A0":
        omega = (nu / (nu - 2))[:, None]  # Same scale in every year.
    else:
        labels = np.asarray(z_info["years"])
        q = np.asarray(z_info["q"], dtype=np.float64)
        if labels.ndim != 1 or q.shape != (d, labels.size):
            raise ValueError("expected years of shape (Y,) and q of shape (D, Y)")
        match = years[:, None] == labels
        if not np.all(match.sum(axis=1) == 1):
            raise ValueError("expected one q column per required calendar year")
        q = q[:, match.argmax(axis=1)]
        if not np.isfinite(q).all() or (q < 0).any():
            raise ValueError("expected finite, nonnegative q for the required years")
        omega = (nu[:, None] + q) / nu[:, None]

    C = _shock_covariance(powers, sigma, omega, in_year & active)
    if arm == "A0M":
        g = np.asarray(params["G"], dtype=np.float64)
        sigma_v = np.asarray(params["Sigma_v"], dtype=np.float64)
        if g.shape != (d, 2) or sigma_v.shape != (d, 2, 2):
            raise ValueError("expected G (D, 2) and Sigma_v (D, 2, 2)")
        # v is observed at each cell's own origin, so only later years contribute.
        bridge = g[:, :, None] * sigma_v * g[:, None, :]
        C += _shock_covariance(powers, bridge, omega, in_year & (lag < h[:, None]))

    C = (C + C.swapaxes(-1, -2)) / 2
    j = np.arange(len(h))
    C[:, j, j] += var_mu.T
    return C[0], C[1]


def draw_truncated(mean, chol, Z_beta, rng):
    """Draw weights in [0, 1] (REGISTRATION.md, Sensitivities and Forecast draws).

    For one variable use mean (4,), chol (4, 4) and Z_beta (..., 4). For both
    use (2, 4), (2, 4, 4) and (..., 2, 4) in CPI, earnings order. The leading
    axes index pairs, e.g. (D,) or (R, 20). Return the same shape as Z_beta,
    one draw per pair. Broadcast it across both members with weights[:, None].

    Try Z_beta first. For each variable independently, redraw a pair's whole
    four-horizon vector from rng until all four entries are in bounds. Rejection
    can be slow when little posterior mass lies inside the unit cube.
    """
    mean = np.asarray(mean, dtype=np.float64)
    chol = np.asarray(chol, dtype=np.float64)
    Z_beta = np.asarray(Z_beta, dtype=np.float64)
    if mean.shape not in ((4,), (2, 4)) or chol.shape != mean.shape + (4,):
        raise ValueError("expected one mean and 4 x 4 Cholesky factor per variable")
    if Z_beta.shape[-mean.ndim:] != mean.shape:
        raise ValueError("Z_beta must end in the dimensions of mean")
    if not all(np.isfinite(a).all() for a in (mean, chol, Z_beta)):
        raise ValueError("expected finite means, factors and normals")
    if np.any(np.diagonal(chol, axis1=-2, axis2=-1) <= 0):
        raise ValueError("expected positive Cholesky diagonals")

    means = mean.reshape(-1, 4)
    factors = chol.reshape(-1, 4, 4)
    normals = Z_beta.reshape(-1, len(means), 4)
    draws = np.empty(normals.shape)
    for k, (mu, L) in enumerate(zip(means, factors)):
        pending = np.arange(len(normals))
        z = normals[:, k]
        while pending.size:
            proposal = mu + z @ L.T
            draws[pending, k] = proposal
            pending = pending[np.any((proposal < 0) | (proposal > 1), axis=1)]
            if pending.size:
                z = rng.standard_normal((pending.size, 4))
    return draws.reshape(Z_beta.shape)
