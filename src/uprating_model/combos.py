"""Chronological combination arms (REGISTRATION.md, A2, A2M and the weight on the OBR)."""

import numpy as np
from scipy.special import log_ndtr, ndtri_exp

from . import beta, generator, inputs
from .inference import CELLS

_TARGETS = CELLS.sum(axis=1)
_FORWARD_HORIZONS = {"primary": (0, 0, 1, 2), "by_target_year": (0, 1, 2, 3)}


def y_matrix(vintage, treatment):
    """Build targets for beta only (REGISTRATION.md, Data, Treatments)."""
    if treatment not in ("measured", "suspended"):
        raise ValueError(f"Unknown treatment {treatment!r}")
    targets = {o: inputs.scoring_outturns(o, vintage) for o in inputs.ORIGINS}
    y = np.array([targets[o][str(o + h)] for o, h in CELLS], dtype=np.float64)
    if treatment == "suspended":
        y[_TARGETS == 2021, 1] = np.nan
    return y


def _readings(p, data, last, cpi_only=False):
    """Condition annual scales on the available readings (REGISTRATION.md, A0M and A2M)."""
    years = np.arange(CELLS[0, 0], last + 1)
    # z(t) and its lag s(t-1) share a row, including z(2026) at the autumn origin.
    i = years - data["start"] - 1
    m = p["m"][:, None]
    v = data["z"][i] - m - p["Psi"][:, None] * (data["s"][i] - m)
    if cpi_only:
        return {"years": years, "q": v[:, :, 0] ** 2 / p["Sigma_v"][:, None, 0, 0]}
    white = np.linalg.solve(p["Lv"], v.swapaxes(1, 2))
    return {"years": years, "q": (white**2).sum(axis=1)}


def system(base, p, data, earlier, mu, var_mu, y, f, *, covariance=None):
    """Build the two likelihoods (REGISTRATION.md, A2 and A2M).

    Return (r, delta, h, C, rows) for CPI then earnings. Rows index CELLS.
    These values are never written to disk. The one-reading sensitivity
    supplies its own covariance function and conditions only on CPI.
    """
    # The autumn fit knows s(2026). Each spring fit knows only through o-1.
    o = data["origin"]
    last = 2026 if o == 2026 else o - 1
    eligible = np.zeros(len(CELLS), dtype=bool)
    eligible[earlier] = True
    eligible &= _TARGETS <= last
    valid = eligible[:, None] & np.isfinite(mu) & np.isfinite(y) & np.isfinite(f)
    used = [np.flatnonzero(valid[:, k]).tolist() for k in range(2)]
    readings = {}
    if base == "A0M" and valid.any():
        readings = _readings(p, data, last, cpi_only=covariance is not None)
    if covariance is None:
        covariance = beta.error_covariance
    systems = []
    for k, rows in enumerate(used):
        cells = CELLS[rows]
        # One call supplies both covariances when the cell sets coincide.
        if k == 0 or rows != used[0]:
            # The covariance routine validates both columns. A missing mean's
            # variance belongs only to the discarded covariance for that variable.
            variances = var_mu[rows]
            variances[~np.isfinite(mu[rows]) & np.isnan(variances)] = 0.0
            info = dict(readings, var_mu=variances)
            C = covariance(base, p, cells, info)
        r, delta = y[rows, k] - mu[rows, k], f[rows, k] - mu[rows, k]
        systems.append((r, delta, cells[:, 1], C[k], rows))
    return systems


def learn(base, p, data, earlier, mu, var_mu, y, f, *, b_mu=0.5, independent=False,
          covariance=None):
    """Learn CPI and earnings weights separately (REGISTRATION.md, A2 and A2M)."""
    systems = system(base, p, data, earlier, mu, var_mu, y, f, covariance=covariance)
    update = beta.posterior_independent if independent else beta.posterior
    mean, chol = np.empty((2, 4)), np.empty((2, 4, 4))
    used = []
    for k, (r, delta, h, C, rows) in enumerate(systems):
        mean[k], _, chol[k] = update(r, delta, CELLS[rows] if independent else h, C, b_mu=b_mu)
        used.append(rows)
    return mean, chol, used


def _gibbs(mean, chol, n, rng):
    """Take one final vector from each of n chains (REGISTRATION.md, Sensitivities)."""
    inverse = np.linalg.solve(chol, np.eye(4))
    precision = inverse.T @ inverse
    sd = 1 / np.sqrt(precision.diagonal())
    slopes = -precision / precision.diagonal()[:, None]
    np.fill_diagonal(slopes, 0)
    intercept = mean - slopes @ mean
    x = np.tile(np.clip(mean, 0.0, 1.0), (n, 1))
    for _ in range(1_000):
        for j in range(4):
            loc = intercept[j] + x @ slopes[j]
            # Reflect right-tail intervals so both endpoint CDFs never round to one.
            reflect = loc < 0.5
            m = np.where(reflect, 1 - loc, loc)
            low, high = log_ndtr(-m / sd[j]), log_ndtr((1 - m) / sd[j])
            u = rng.random(n)
            u = np.where(reflect, 1 - u, u)
            with np.errstate(divide="ignore"):  # log(0) at a possible endpoint
                log_p = np.logaddexp(low + np.log1p(-u), high + np.log(u))
            draw = m + sd[j] * ndtri_exp(log_p)
            x[:, j] = np.clip(np.where(reflect, 1 - draw, draw), 0, 1)
    return x


def _truncated(mean, chol, Z_beta, rng, pilot):
    """Select rejection or Gibbs per variable (REGISTRATION.md, Sensitivities)."""
    weights = np.empty_like(Z_beta, dtype=np.float64)
    acceptance, method = [], []
    for k in range(2):
        probe = mean[k] + pilot.standard_normal((200_000, 4)) @ chol[k].T
        mass = float(np.mean(((probe >= 0) & (probe <= 1)).all(axis=1)))
        acceptance.append(mass)
        if mass < 1e-4:
            weights[:, k] = _gibbs(mean[k], chol[k], len(Z_beta), rng)
            method.append("gibbs")
        else:
            weights[:, k] = beta.draw_truncated(mean[k], chol[k], Z_beta[:, k], rng)
            method.append("rejection")
    return weights, {"acceptance": acceptance, "method": method}


def truncated(mean, chol, Z_beta, seed):
    """Use independent redraw and pilot streams (REGISTRATION.md, Forecast draws)."""
    redraw, pilot = np.random.SeedSequence(seed).spawn(6)[4:]
    return _truncated(mean, chol, Z_beta, np.random.default_rng(redraw), np.random.default_rng(pilot))


def shift(pairs, mu_o, f_o, mean, chol, Z_beta, *, kind="draw", rng=None, weights=None):
    """Move each pair together (REGISTRATION.md, A2 and A2M, Signals and Sensitivities)."""
    missing = np.isnan(f_o)
    f = np.where(missing, mu_o, f_o)
    if kind == "truncated":
        if weights is None:
            if rng is None:
                raise ValueError("Truncated beta requires accepted weights or a redraw stream")
            weights, _ = _truncated(mean, chol, Z_beta, rng, rng.spawn(1)[0])
        combined = pairs + (weights.swapaxes(-1, -2) * (f - mu_o))[:, None]
    else:
        if kind in ("one", "mean"):
            if kind == "one":
                mean = np.ones_like(mean)
            chol = np.zeros_like(chol)
            Z_beta = np.zeros_like(mean)[None]  # One fixed shift broadcasts to all pairs.
        elif kind != "draw":
            raise ValueError(f"Unknown beta kind {kind!r}")
        combined = generator.combine(pairs, mu_o, f, mean, chol, Z_beta)
    # Preserve even the sign bit of zero on uncovered cells.
    np.copyto(combined, pairs, where=missing)
    return combined


def forward(base, p_all, data, pairs, Z_beta, mu, var_mu, y, f, f_forward, mapping):
    """Shift 2027–2030 using all retained draws (REGISTRATION.md, Forward distributions)."""
    if mapping not in _FORWARD_HORIZONS:
        raise ValueError(f"Unknown forward mapping {mapping!r}")
    if data["origin"] != 2026:
        raise ValueError("The forward origin is 2026")
    mean, chol, _ = learn(base, p_all, data, np.ones(len(CELLS), bool), mu, var_mu, y, f)
    paths = pairs[:, :, :, :4]
    delta = f_forward - paths.mean(axis=(0, 1, 2))
    weights = mean + np.einsum("kij,rpkj->rpki", chol, Z_beta)
    by_year = weights[..., _FORWARD_HORIZONS[mapping]].swapaxes(-1, -2)
    return paths + (by_year * delta)[:, None], mean, chol
