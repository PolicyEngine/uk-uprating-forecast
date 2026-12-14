"""Paired differences and inference (REGISTRATION.md, Paired differences and inference)."""

import numpy as np
from scipy import stats

ORIGINS = np.arange(2010, 2023)
CELLS = np.array([(o, h) for o in ORIGINS for h in range(1, 5)])
TEST_B = np.ones(len(CELLS), dtype=bool)
TEST_A = CELLS[:, 0] >= 2016
EX_2021_23 = ~np.isin(CELLS.sum(axis=1), (2021, 2022, 2023))
SUBSETS = {"test_b": TEST_B, "test_a": TEST_A, "test_b_ex_2021_23": EX_2021_23}
LEVEL = 0.95
VERDICTS = ("improves", "scored worse", "this record can't tell")


def bandwidth(n):
    """m = floor(n^(1/3)), in integers (REGISTRATION.md, The verdict interval)."""
    m = 0
    while (m + 1) ** 3 <= n:
        m += 1
    return m


def target_years(delta, cells):
    """Per-target-year means of cell differences, 1/n(T) weights within the set.

    cells is (n, 2) of (origin, horizon). Return the target years in calendar
    order and Delta_T for each (REGISTRATION.md, Per target year).
    """
    delta = np.asarray(delta, dtype=np.float64)
    cells = np.asarray(cells)
    if delta.shape[-1] != len(cells):
        raise ValueError("expected one difference per cell on the last axis")
    target = cells[:, 0] + cells[:, 1]
    years, index = np.unique(target, return_inverse=True)
    onehot = (index[:, None] == np.arange(len(years))).astype(np.float64)
    return years, (delta @ onehot) / onehot.sum(axis=0)


def daniell_variance(x, m):
    """Daniell weighted-periodogram long-run variance (REGISTRATION.md, The verdict interval).

    x is (..., n) in calendar order: (1/(m n)) sum_{j=1..m} |sum_s x_s exp(2 pi i j s / n)|^2.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    s = np.arange(1, n + 1)
    j = np.arange(1, m + 1)
    sums = x @ np.exp(2j * np.pi * np.outer(s, j) / n)
    return (np.abs(sums) ** 2).sum(axis=-1) / (m * n)


def summary(delta, cells=CELLS, subset=TEST_B, kappa=1.0):
    """The statistic, its interval, verdict and p-values for one cell set.

    delta is (..., 52) per-cell differences in CELLS order (or in the order of
    cells). Every array in the result has delta's leading shape.
    """
    delta = np.asarray(delta, dtype=np.float64)
    cells = np.asarray(cells)
    subset = np.asarray(subset, dtype=bool)
    years, x = target_years(delta[..., subset], cells[subset])
    n = len(years)
    m = bandwidth(n)
    stat = x.mean(axis=-1)
    se = np.sqrt(daniell_variance(x, m) / n)
    crit = stats.t.ppf(LEVEL, 2 * m)
    half = kappa * crit * se
    low, high = stat - half, stat + half
    verdict = np.where(high < 0, VERDICTS[0], np.where(low > 0, VERDICTS[1], VERDICTS[2]))
    t = stat / (kappa * se)
    p_improves = stats.t.cdf(t, 2 * m)
    p_worse = stats.t.sf(t, 2 * m)
    return {
        "n": n, "m": m, "years": years, "critical": crit, "kappa": kappa,
        "statistic": stat, "se": se, "low": low, "high": high, "verdict": verdict,
        "p_improves": p_improves, "p_worse": p_worse,
        "p_two_sided": 2 * np.minimum(p_improves, p_worse),
    }


def critical_value(statistic, se, m, centre=0.0, trigger=0.075, limit=0.05):
    """The calibration rule's c* for one statistic (REGISTRATION.md, Calibration rule).

    statistic and se are (R,) over null replications. A side's share counts the
    intervals lying wholly on that side of centre. If neither side exceeds trigger
    at t(2m, 0.95), return that value; otherwise the smallest critical value at
    which neither side counts more than floor(limit R) replications.
    """
    statistic = np.asarray(statistic, dtype=np.float64)
    se = np.asarray(se, dtype=np.float64)
    if statistic.shape != se.shape or statistic.ndim != 1:
        raise ValueError("expected statistic and se of the same shape (R,)")
    if not (np.isfinite(statistic).all() and np.isfinite(se).all() and (se >= 0).all()):
        raise ValueError("expected finite statistics and finite, nonnegative SEs")
    nominal = stats.t.ppf(LEVEL, 2 * m)

    def counts(c):
        # Rebuild the intervals exactly as summary does at kappa(c, m), so the
        # cap holds for the verdicts themselves, rounding included.
        half = kappa(c, m) * nominal * se
        return (int(np.count_nonzero(statistic + half < centre)),
                int(np.count_nonzero(statistic - half > centre)))

    R = len(statistic)
    shares = dict(zip(VERDICTS[:2], (n / R for n in counts(nominal))))
    if max(shares.values()) <= trigger:
        return nominal, shares
    k = int(np.floor(limit * R))
    # Interval wholly below centre iff c < below. A zero-width interval at the
    # centre is never on a side (distance -inf); one off the centre always is.
    with np.errstate(divide="ignore", invalid="ignore"):
        below = np.where(se > 0, (centre - statistic) / se,
                         np.where(statistic < centre, np.inf, -np.inf))
        above = np.where(se > 0, (statistic - centre) / se,
                         np.where(statistic > centre, np.inf, -np.inf))
    if max(np.sort(below)[-(k + 1)], np.sort(above)[-(k + 1)]) == np.inf:
        raise ValueError("more than the cap of zero-width intervals lie off the centre")
    # In exact arithmetic, with c at the (k+1)th largest value at most k values
    # lie strictly above it. Step up by ulps until the rebuilt intervals agree.
    c = float(max(np.sort(below)[-(k + 1)], np.sort(above)[-(k + 1)]))
    for _ in range(64):
        if max(counts(c)) <= k:
            return c, shares
        c = float(np.nextafter(c, np.inf))
    raise ArithmeticError("calibrated intervals still exceed the cap after 64 ulps")


def kappa(c_star, m):
    """kappa = c*/t(2m, 0.95) (REGISTRATION.md, Calibration rule)."""
    return c_star / stats.t.ppf(LEVEL, 2 * m)


def shares(verdicts):
    """Each verdict's share and Monte Carlo SE sqrt(p (1 - p) / R) (REGISTRATION.md, Power simulation)."""
    verdicts = np.asarray(verdicts)
    R = verdicts.size
    out = {}
    for v in VERDICTS:
        p = float(np.mean(verdicts == v))
        out[v] = {"share": p, "mc_se": float(np.sqrt(p * (1 - p) / R))}
    return out


def coverage(low, high, value):
    """Share of intervals covering value, with its Monte Carlo SE (REGISTRATION.md, Power simulation)."""
    hit = (np.asarray(low) <= value) & (value <= np.asarray(high))
    p = float(hit.mean())
    return {"share": p, "mc_se": float(np.sqrt(p * (1 - p) / hit.size))}
