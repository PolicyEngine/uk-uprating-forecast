"""Cell, path and rule scores in points (REGISTRATION.md, Scores)."""

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.special import logsumexp

from .inference import CELLS


def suspend(pairs, origin):
    """Substitute each path's own CPI in 2021 (REGISTRATION.md, Scores)."""
    result = pairs.copy()
    h = 2021 - origin
    if 1 <= h <= 4:
        result[:, :, h - 1, 1] = result[:, :, h - 1, 0]
    return result


def energy(X, y):
    """Exact energy score excluding mirrors on axis 0 (REGISTRATION.md, Scores)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim != 3 or X.shape[0] != 2 or X.shape[1] < 2 or y.shape != (X.shape[2],):
        raise ValueError("expected X (2, n, d) with n >= 2 and y (d,)")
    _, n, d = X.shape
    paths = np.ascontiguousarray(X.reshape(2 * n, d))
    first = np.linalg.norm(paths - y, axis=1).mean()
    # Count each unordered pair once. At 10,000 paths the largest distance
    # array is under 21 MB. Removing the n mirrors leaves 2n(n-1) pairs.
    size = min(256, 2 * n)
    workspace = np.empty(size * 2 * n)
    total = 0.0
    for start in range(0, 2 * n, size):
        block = paths[start:start + size]
        rows = len(block)
        within = workspace[:rows * (rows - 1) // 2]
        total += pdist(block, out=within).sum()
        if start:
            across = workspace[:rows * start].reshape(rows, start)
            total += cdist(block, paths[:start], out=across).sum()
    total -= np.linalg.norm(X[0] - X[1], axis=1).sum()
    return float(first - 0.5 * total / (2 * n * (n - 1)))


def _draw_log_mass(means, cov, y, cpi_only):
    """Log of each draw's summed density over scale paths (REGISTRATION.md, Scores)."""
    # Factor the joint density into CPI and earnings conditional on CPI.
    var = cov[..., 0, 0]
    dx = y[0] - means[..., 0]
    log_density = -0.5 * (np.log(2 * np.pi * var) + dx**2 / var)
    if not cpi_only:
        slope = cov[..., 1, 0] / var
        conditional = cov[..., 1, 1] - slope * cov[..., 1, 0]
        dy = y[1] - means[..., 1] - slope * dx
        log_density -= 0.5 * (np.log(2 * np.pi * conditional) + dy**2 / conditional)

    return logsumexp(log_density, axis=1)


def log_score(means, cov, y, cpi_only=False):
    """Gaussian mixture score and effective draw count (REGISTRATION.md, Scores)."""
    means = np.asarray(means, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    draws, paths, _ = means.shape
    by_draw = np.empty(draws)
    for start in range(0, draws, 256):
        block = slice(start, start + 256)
        by_draw[block] = _draw_log_mass(means[block], cov[block], y, cpi_only)

    # Each draw's share includes all of its scale paths, even in the tails.
    score = np.log(draws * paths) - logsumexp(by_draw)
    mass = np.exp(by_draw - by_draw.max())
    return float(score), float(mass.sum() ** 2 / (mass @ mass))


def crps(x, y):
    """Marginal CRPS in points (REGISTRATION.md, Scores)."""
    from triple_lock import ts_methods

    return ts_methods.crps(x, y)


def interval_80(x, y):
    """Marginal central 80% coverage (REGISTRATION.md, Scores)."""
    from triple_lock import ts_methods

    return ts_methods.interval_hit(x, y, lo=0.1, hi=0.9)


def path_scores(pairs, y, origin):
    """Path energy and variograms with the origin's permutation (REGISTRATION.md, Scores)."""
    from triple_lock import ts_backtest

    scores = ts_backtest.score(pairs.reshape(-1, 4, 2) / 100, y / 100, seed=origin)
    return {key: scores[key] for key in ("energy", "vs_serial", "vs_cross", "vs_crosslag")}


def rule_statistics(pairs, y, origin, suspended):
    """Per-origin candidate statistics and central 50% hits (REGISTRATION.md, Scores)."""
    from triple_lock import ts_backtest, ts_obr_errors

    draws = pairs.reshape(-1, 4, 2) / 100
    outcome = y / 100
    origin = int(origin)
    years = list(range(origin + 1, origin + 5))
    row = ts_backtest.candidate_score(
        draws, outcome, origin, target_years=years, suspended_years=(2021,),
        exclude_legal_constants=suspended,
    )
    row.update(ts_obr_errors.central_50(draws, outcome, years, (2021,) if suspended else ()))
    if not suspended:
        row["annual_gap_cells"] = 4
    return {"origin_year": origin, "target_years": years, **row}


def rule_summary(rows, suspended, expected):
    """Pool the rule statistics over one test (REGISTRATION.md, Scores)."""
    from triple_lock import ts_obr_errors

    return ts_obr_errors._summary(rows, int(expected), suspended)


def reference_means(obr, last, january_cpi, autumn_pay):
    """The four reference forecasts in cell order (REGISTRATION.md, Scores)."""
    fixed = np.column_stack((january_cpi, autumn_pay))
    return {
        "obr": obr,
        "statutory_walk": np.repeat(last, 4, axis=0),
        "fixed_month_walk": np.repeat(fixed, 4, axis=0),
        "fixed_centre": np.broadcast_to([2.0, 4.0], obr.shape),
    }


def rmse(mean, y, keep):
    """Equal-cell RMSE by variable, pooled and by horizon (REGISTRATION.md, Scores)."""
    result = {}
    for k, name in enumerate(("cpi", "earnings")):
        valid = keep & np.isfinite(mean[:, k]) & np.isfinite(y[:, k])
        squared = (mean[valid, k] - y[valid, k]) ** 2
        horizons = CELLS[valid, 1]
        row = {"pooled": float(np.sqrt(squared.mean())) if squared.size else None}
        for h in range(1, 5):
            values = squared[horizons == h]
            row[str(h)] = float(np.sqrt(values.mean())) if values.size else None
        if None in row.values():
            row["reason"] = "no scored cells for the missing entries"
        result[name] = row
    return result


def _quantiles(values):
    """Linear path quantiles (REGISTRATION.md, Forward distributions)."""
    levels = (5, 25, 50, 75, 95)
    quantiles = np.percentile(values, levels, method="linear")
    return {f"p{p:02}": float(q) for p, q in zip(levels, quantiles)}


def forward_summary(pairs, years):
    """Summarise equally weighted paths (REGISTRATION.md, Forward distributions)."""
    from triple_lock import ts_backtest

    paths = pairs.reshape(-1, len(years), 2)
    annual = {}
    for i, year in enumerate(years):
        cpi, earnings = paths[:, i].T
        row = {
            "cpi": _quantiles(cpi),
            "earnings": _quantiles(earnings),
            "earnings_minus_cpi": _quantiles(earnings - cpi),
            "prob_earnings_below_2_5": float(np.mean(earnings < 2.5)),
            "prob_cpi_below_zero": float(np.mean(cpi < 0)),
        }
        if np.ptp(cpi) and np.ptp(earnings):
            row["correlation"] = float(np.corrcoef(cpi, earnings)[0, 1])
        else:
            row.update(correlation=None, reason="constant CPI or earnings")
        annual[str(year)] = row

    changes = {}
    for length in ((4,) if len(years) == 4 else (4, len(years))):
        counts = ts_backtest.switches(paths[:, :length] / 100)
        probabilities = np.bincount(counts, minlength=length) / len(paths)
        changes[f"{years[0]}-{years[length - 1]}"] = {
            "mean": float(counts.mean()),
            "distribution": {str(i): float(p) for i, p in enumerate(probabilities)},
        }
    growth = 100 * (np.prod(1 + paths[:, :4] / 100, axis=1) - 1)
    return {
        "years": annual,
        "lead_changes": changes,
        "cumulative_growth_4y": {
            "cpi": _quantiles(growth[:, 0]),
            "earnings": _quantiles(growth[:, 1]),
        },
    }
