"""Independent calculations from REGISTRATION.md, Models through Paired differences."""

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.special import logsumexp
from scipy.stats import chi2, t


def energy(X, y):
    """Exact non-mirror energy score (REGISTRATION.md, Scores)."""
    x = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 3 or x.shape[0] != 2 or x.shape[2] not in (1, 2) or y.shape != x.shape[2:]:
        raise ValueError("expected (2, n, d) draws and a d-vector")
    n = x.shape[1]
    if n < 2:
        raise ValueError("at least two antithetic pairs required")
    # Group complete pairs in each block. Every distance across blocks counts.
    paths = x.transpose(1, 0, 2).reshape(2 * n, -1)
    total = 0.0
    for start in range(0, 2 * n, 256):
        block = paths[start:start + 256]
        total += pdist(block).sum() + cdist(block, paths[:start]).sum()
    total -= np.linalg.norm(x[0] - x[1], axis=1).sum()
    return float(np.linalg.norm(paths - y, axis=1).mean() - total / (4 * n * (n - 1)))


def reading_q(p, s_last, z):
    """Squared standardised reading surprise per draw (REGISTRATION.md, Models, A0M)."""
    v = z - p["m"] - p["Psi"] * (s_last - p["m"])
    white = np.linalg.solve(p["Lv"], v[..., None])[..., 0]
    return (white**2).sum(axis=-1)


def _survey(p, s_last, zS_o):
    """Survey equation (REGISTRATION.md, Signals, S5)."""
    return zS_o - p["m_S"] - p["psi_S"] * (s_last[1] - p["m"][:, 1])


def w_paths(model, p, s_last, z_o, zS_o, U):
    """Inverse chi-square transforms, including year zero (REGISTRATION.md, Forecast draws)."""
    U = np.asarray(U, dtype=float)
    nu = p["nu"][:, None, None]
    if model not in ("A0", "A0M", "S5", "B1") or U.ndim != 3 or U.shape[::2] != (len(nu), 5):
        raise ValueError("expected a known model and (draws, paths, 5) uniforms")
    w = nu / chi2.ppf(U, nu)
    if model in ("A0M", "S5"):
        k = 2
        q = reading_q(p, s_last, z_o)
        if model == "S5":
            k += 1
            q += (_survey(p, s_last, zS_o) / p["sigma_vS"])**2
        w[:, :, 0] = (nu[:, :, 0] + q[:, None]) / chi2.ppf(U[:, :, 0], nu[:, :, 0] + k)
    return w


def mixture(model, p, s_last, z_o, zS_o, w, f=None, shift=None):
    """Gaussian moments by draw, scale path and horizon (REGISTRATION.md, Models and Scores).

    For combinations, shift contains two (4, 2) forecasts, two rows of four
    posterior means and two (4, 4) posterior covariance matrices.
    """
    phi = p["Phi"]
    draws, paths, _ = w.shape
    means = np.empty((draws, paths, 4, 2))
    cov = np.empty((draws, paths, 4, 2, 2))
    if model == "B1":
        means[:] = f
        V = np.zeros((draws, paths, 2, 2))
        innovation = p["Sigma_F"]
    elif model in ("A0", "A0M", "S5"):
        # At o only u is random. The observed innovations enter the location.
        x = s_last - p["m"]
        state = (phi @ x[..., None])[..., 0]
        V = w[:, :, 0, None, None] * p["Sigma"][:, None]
        innovation = p["Sigma"].copy()
        if model in ("A0M", "S5"):
            state += p["G"] * (z_o - p["m"] - p["Psi"] * x)
            innovation += p["G"][:, :, None] * p["Sigma_v"] * p["G"][:, None, :]
        if model == "S5":
            state[:, 1] += p["g_S"] * _survey(p, s_last, zS_o)
            innovation[:, 1, 1] += (p["g_S"] * p["sigma_vS"])**2
        for j in range(4):
            state = (phi @ state[..., None])[..., 0]
            means[:, :, j] = (p["m"] + state)[:, None]
    else:
        raise ValueError("unknown forecast model")

    for j in range(4):
        V = phi[:, None] @ V @ phi[:, None].swapaxes(-1, -2)
        V += w[:, :, j + 1, None, None] * innovation[:, None]
        cov[:, :, j] = V
    if shift is not None:
        forecast, mu_base, beta, beta_cov = shift
        delta = forecast - mu_base
        means += delta * beta.T
        for k in range(2):
            cov[..., k, k] += delta[:, k]**2 * np.diag(beta_cov[k])
    return means, cov


def log_score(means, cov, y, cpi_only=False):
    """Negative log mean density at one horizon (REGISTRATION.md, Scores)."""
    d = 1 if cpi_only else 2
    L = np.linalg.cholesky(cov[..., :d, :d])
    residual = np.asarray(y)[:d] - means[..., :d]
    white = np.linalg.solve(L, residual[..., None])[..., 0]
    log_density = -0.5 * (d * np.log(2 * np.pi) + (white**2).sum(axis=-1))
    log_density -= np.log(np.diagonal(L, axis1=-2, axis2=-1)).sum(axis=-1)
    return float(np.log(log_density.size) - logsumexp(log_density))


def statistic(delta, cells, kappa):
    """Equal-year estimates and Daniell inference (REGISTRATION.md, Paired differences)."""
    targets = np.asarray(cells, dtype=int).reshape(-1, 2).sum(axis=1)
    delta = np.asarray(delta, dtype=float)
    years = []
    for year in np.unique(targets):
        values = delta[targets == year]
        years.append([int(year), len(values), float(values.mean())])
    series = np.array([value for _, _, value in years])
    n = len(series)
    m = int(np.floor(np.cbrt(n)))
    mean = float(series.mean()) if n else None
    result = dict(years=years, n=n, m=m, statistic=mean, kappa=float(kappa),
                  se=None, critical=None, nominal_level=None, low=None, high=None,
                  p_improves=None, p_worse=None, p_two_sided=None, outcome=None, reason=None)
    if n < 3:
        return dict(result, reason="fewer than three target years")
    # Number the remaining years consecutively, even across calendar gaps.
    s = np.arange(1, n + 1)
    power = sum(abs(series @ np.exp(2j * np.pi * j * s / n))**2 for j in range(1, m + 1))
    se = float(np.sqrt(power / (m * n**2)))
    if se <= 1e-12 * np.sqrt(np.mean(series**2)):
        return dict(result, se=se, reason="negligible Daniell standard error")
    critical = float(kappa * t.ppf(0.95, 2 * m))
    low, high = mean - critical * se, mean + critical * se
    ratio = mean / (kappa * se)
    improves = float(t.cdf(ratio, 2 * m))
    worse = float(t.sf(ratio, 2 * m))
    outcome = "improves" if high < 0 else "scored worse" if low > 0 else "this record can't tell"
    return dict(result, se=se, critical=critical, nominal_level=float(t.sf(critical, 2 * m)),
                low=low, high=high, p_improves=improves, p_worse=worse,
                p_two_sided=2 * min(improves, worse), outcome=outcome)


def holm(p_improves, p_worse, level):
    """Step down separately on each side (REGISTRATION.md, Signals, Multiplicity)."""
    rows = [{} for _ in p_improves]
    for side, values in (("improves", p_improves), ("worse", p_worse)):
        bound = 0.0
        for rank, i in enumerate(np.argsort(values)):
            raw = float(values[i])
            bound = min(1.0, max(bound, (len(values) - rank) * raw))
            rows[i]["raw_" + side] = raw
            rows[i]["adjusted_" + side] = bound
    for row in rows:
        row["outcome"] = "this record can't tell"
        if row["adjusted_improves"] <= level:
            row["outcome"] = "improves"
        if row["adjusted_worse"] <= level:
            row["outcome"] = "scored worse"
    return rows


def covariance(base, p, years, q, cells, var_mu):
    """Shared-year error covariance for each variable (REGISTRATION.md, A2 and A2M).

    q is (draw, year) for A0M and unused for A0. var_mu is (cell, variable).
    For each calendar year build the loadings of all affected cells on the
    same independent standard normals, then add their Gram matrix to C.
    """
    if base not in ("A0", "A0M"):
        raise ValueError("expected A0 or A0M")
    origin, horizon = np.asarray(cells, dtype=int).reshape(-1, 2).T
    target = origin + horizon
    C = np.array([np.diag(v) for v in np.asarray(var_mu, dtype=float).T])
    nu = p["nu"]
    powers = [np.broadcast_to(np.eye(2), p["Phi"].shape)]
    for _ in range(4):
        powers.append(powers[-1] @ p["Phi"])
    powers = np.stack(powers)
    if base == "A0M":
        bridge = p["G"][:, :, None] * p["Lv"]
    for j, year in enumerate(years):
        active = np.flatnonzero((origin <= year) & (year <= target))
        if not active.size:
            continue
        A = powers[target[active] - year]
        weights = A @ p["L"]
        if base == "A0M":
            omega = (nu + q[:, j]) / nu
            monthly = A @ bridge
            monthly[origin[active] == year] = 0.0
            weights = np.concatenate((weights, monthly), axis=-1)
        else:
            omega = nu / (nu - 2)
        weights *= np.sqrt(omega / len(nu))[None, :, None, None]
        for k in range(2):
            rows = weights[:, :, k].reshape(len(active), -1)
            C[k][np.ix_(active, active)] += rows @ rows.T
    return C


def encompassing(r, delta, h, C):
    """Update (b, eta_1, ..., eta_4) for one variable (REGISTRATION.md, A2 and A2M)."""
    mapping = np.column_stack((np.ones(4), np.eye(4)))
    design = mapping[np.asarray(h, dtype=int) - 1] * np.asarray(delta)[:, None]
    precision = np.diag([4., 16., 16., 16., 16.])
    precision += design.T @ np.linalg.solve(C, design)
    rhs = np.array([2., 0., 0., 0., 0.]) + design.T @ np.linalg.solve(C, r)
    mean = np.linalg.solve(precision, rhs)
    cov = np.linalg.inv(precision)
    return {
        "by_horizon": {"mean": (mapping @ mean).tolist(),
                       "sd": np.sqrt(np.diag(mapping @ cov @ mapping.T)).tolist()},
        "pooled": {"mean": float(mean[0]), "sd": float(np.sqrt(cov[0, 0]))},
    }
