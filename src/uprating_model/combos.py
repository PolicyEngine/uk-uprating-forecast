"""Chronological combination arms (REGISTRATION.md, A2, A2M and the weight on the OBR)."""

import numpy as np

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


def _readings(p, data, last):
    """Condition annual scales on both readings (REGISTRATION.md, A0M and A2M)."""
    years = np.arange(CELLS[0, 0], last + 1)
    # z(t) and its lag s(t-1) share a row, including z(2026) at the autumn origin.
    i = years - data["start"] - 1
    m = p["m"][:, None]
    v = data["z"][i] - m - p["Psi"][:, None] * (data["s"][i] - m)
    white = np.linalg.solve(p["Lv"], v.swapaxes(1, 2))
    return {"years": years, "q": (white**2).sum(axis=1)}


def learn(base, p, data, earlier, mu, var_mu, y, f, *, b_mu=0.5, independent=False):
    """Learn CPI and earnings weights separately (REGISTRATION.md, A2 and A2M).

    earlier selects candidate rows in CELLS. Return the means, Cholesky
    factors and two lists of row indices, all in CPI, earnings order.
    """
    # The autumn fit knows s(2026). Each spring fit knows only through o-1.
    o = data["origin"]
    last = 2026 if o == 2026 else o - 1
    eligible = np.zeros(len(CELLS), dtype=bool)
    eligible[earlier] = True
    eligible &= _TARGETS <= last
    valid = eligible[:, None] & np.isfinite(mu) & np.isfinite(y) & np.isfinite(f)
    used = [np.flatnonzero(valid[:, k]).tolist() for k in range(2)]
    readings = _readings(p, data, last) if base == "A0M" and valid.any() else {}
    update = beta.posterior_independent if independent else beta.posterior
    mean, chol = np.empty((2, 4)), np.empty((2, 4, 4))
    for k, rows in enumerate(used):
        cells = CELLS[rows]
        # One call supplies both covariances when the cell sets coincide.
        if k == 0 or rows != used[0]:
            # The covariance routine validates both columns. A missing mean's
            # variance belongs only to the discarded covariance for that variable.
            variances = var_mu[rows]
            variances[~np.isfinite(mu[rows]) & np.isnan(variances)] = 0.0
            info = dict(readings, var_mu=variances)
            C = beta.error_covariance(base, p, cells, info)
        mean[k], _, chol[k] = update(
            y[rows, k] - mu[rows, k], f[rows, k] - mu[rows, k],
            cells if independent else cells[:, 1], C[k], b_mu=b_mu,
        )
    return mean, chol, used


def shift(pairs, mu_o, f_o, mean, chol, Z_beta, *, kind="draw", rng=None):
    """Move each pair together (REGISTRATION.md, A2 and A2M, Signals and Sensitivities)."""
    missing = np.isnan(f_o)
    f = np.where(missing, mu_o, f_o)
    if kind == "truncated":
        if rng is None:
            raise ValueError("Truncated beta requires a redraw stream")
        weights = beta.draw_truncated(mean, chol, Z_beta, rng)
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
