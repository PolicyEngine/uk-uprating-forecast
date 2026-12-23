"""Simulation-based calibration (REGISTRATION.md, Checks before any fit).

Under Software and seeds, SeedSequence([20261204, arm code, origin,
replication, attempt]) spawns three children in order. The first draws
the truth, including prior rejections, and the second draws the history.
The third spawns five children, one for the four starts and one per chain.
An ESS rerun recreates all streams from the same root. Only a new attempt
after review changes the seed.
"""

import numpy as np
from scipy.stats import chisquare

from . import diagnostics, params, posterior, sampler, seeds

ARMS = ("A0", "A0M")
ORIGINS = (2010, 2022)
REPS = 200
ADAPT = 5_000
KEPT = 25_000
RANK_DRAWS = 99
ALPHA = 0.01 / 54


def simulate(arm, theta, origin, s0, rng):
    """Simulate conditional on s(1993) (REGISTRATION.md, Models, A0 and A0M).

    Draw w, u and (for A0M) v in year order. A0 has no readings, so both
    reading arrays have the usual shapes with all entries missing.
    """
    if arm not in ARMS or origin <= 1993:
        raise ValueError("SBC requires A0 or A0M and an origin after 1993")
    if np.shape(s0) != (2,) or not np.isfinite(s0).all():
        raise ValueError("expected a finite pair for s(1993)")
    p = {k: v[0] for k, v in params.unpack(arm, np.asarray(theta)[None, :]).items()}
    m, nu = p["m"], p["nu"]
    years = np.arange(1993, origin)
    s = np.empty((len(years), 2))
    s[0] = s0
    z = np.full((len(years) - 1, 2), np.nan)
    z_o = np.full(2, np.nan)
    for i in range(1, len(years)):
        x = s[i - 1] - m
        scale = np.sqrt(nu / rng.chisquare(nu))
        u = scale * (p["L"] @ rng.standard_normal(2))
        s[i] = m + p["Phi"] @ x + u
        if arm == "A0M":
            v = scale * (p["Lv"] @ rng.standard_normal(2))
            z[i - 1] = m + p["Psi"] * x + v
            s[i] += p["G"] * v
    if arm == "A0M":
        # Even the unobserved early earnings innovations enter the levels.
        z[years[1:] < 2002, 1] = np.nan
        scale = np.sqrt(nu / rng.chisquare(nu))
        v = scale * (p["Lv"] @ rng.standard_normal(2))
        z_o = m + p["Psi"] * (s[-1] - m) + v
    return {
        "origin": origin, "start": 1993, "vintage": "as_published",
        "years": years, "s": s, "z": z, "z_o": z_o,
        "z_months": {"cpi": "January of t", "kac3": "October-December of t-1"},
        "sources": {"synthetic": True},
    }


def _fit(arm, origin, s0, seed, adapt, kept):
    """Regenerate one experiment and fit it (REGISTRATION.md, Software and seeds)."""
    theta_ss, data_ss, fit_ss = np.random.SeedSequence(seed).spawn(3)
    theta = params.prior_draw(arm, np.random.default_rng(theta_ss), 1)[0]
    data = simulate(arm, theta, origin, s0, np.random.default_rng(data_ss))
    start_rng, *chain_rngs = [np.random.default_rng(s) for s in fit_ss.spawn(5)]
    starts = params.prior_draw(arm, start_rng, 4)
    fit = sampler.run(
        lambda rows: posterior.logpost(arm, rows, data),
        starts, chain_rngs, adapt=adapt, kept=kept, thin=1,
    )
    diag = diagnostics.diagnostics(fit.draws, params.names(arm))
    bulk = {name: d["ess_bulk"] for name, d in diag.items()}
    return theta, fit, {name: x if np.isfinite(x) else None for name, x in bulk.items()}


def _miss(bulk):
    """Require finite bulk ESS of at least 99 (REGISTRATION.md, Checks before any fit)."""
    return any(x is None or not np.isfinite(x) or x < RANK_DRAWS for x in bulk.values())


def ranks(arm, theta, draws):
    """Rank the truth after the radius discard (REGISTRATION.md, Checks before any fit)."""
    retained, _ = diagnostics.retained(draws, arm)
    if not len(retained):
        raise ValueError("no retained draws for SBC ranks")
    sample = retained[diagnostics.pick(len(retained), RANK_DRAWS)]
    counts = np.count_nonzero(sample < theta, axis=0)
    return dict(zip(params.names(arm), counts.tolist(), strict=True)), len(retained)


def _ranks_or_none(arm, theta, draws):
    """Ranks, or None if the discard leaves no draw (REGISTRATION.md, Checks before any fit)."""
    if not len(diagnostics.retained(draws, arm)[0]):
        return None, 0
    return ranks(arm, theta, draws)


def replication(arm, origin, r, s0, attempt=0, *, adapt=ADAPT, kept=KEPT):
    """Run one replication including its ESS rule (REGISTRATION.md, Checks before any fit).

    Only a bulk-ESS miss reruns. A fit that leaves no draw after the
    spectral-radius discard has no ranks and is kept as a miss, since no
    replication is dropped.
    """
    seed = seeds.sbc(arm, origin, r, attempt)
    theta, fit, bulk = _fit(arm, origin, s0, seed, adapt, kept)
    initial_bulk = bulk
    rerun = _miss(bulk)
    if rerun:
        del fit
        theta, fit, bulk = _fit(arm, origin, s0, seed, adapt, 4 * kept)
    rank, retained = _ranks_or_none(arm, theta, fit.draws)
    return {
        "arm": arm, "origin": origin, "replication": r, "attempt": attempt, "seed": seed,
        "adapt": adapt, "kept": fit.kept, "thin": 1, "rerun": rerun,
        "miss": _miss(bulk) or rank is None,
        "initial_ess_bulk": initial_bulk if rerun else None, "ess_bulk": bulk,
        "accept": fit.accept.tolist(), "retained": retained, "ranks": rank,
    }


def histogram(ranks):
    """Test 20 equiprobable bins with 19 df (REGISTRATION.md, Checks before any fit)."""
    ranks = np.asarray(ranks)
    if (ranks.ndim != 1 or not ranks.size or ranks.dtype.kind not in "iu"
            or np.any((ranks < 0) | (ranks > RANK_DRAWS))):
        raise ValueError("expected integer ranks in [0, 99]")
    counts = np.bincount(ranks // 5, minlength=20)
    statistic, p = chisquare(counts)
    return {"histogram": counts.tolist(), "chi2": float(statistic), "p_value": float(p)}


def gate(arm, records):
    """Include every replication of one group (REGISTRATION.md, Checks before any fit)."""
    names = params.names(arm)
    columns = set(names)
    if any(set(row["ess_bulk"]) != columns for row in records):
        raise ValueError(f"expected bulk ESS for every {arm} parameter")
    ranked = [row for row in records if row["ranks"] is not None]
    # The registered tests use every replication; with any rank missing the
    # group fails and no shortened histogram is reported.
    parameters = {
        name: histogram([row["ranks"][name] for row in records])
        for name in names
    } if records and len(ranked) == len(records) else {}
    reruns = [row["replication"] for row in records if row["rerun"]]
    misses = [row["replication"] for row in records
              if _miss(row["ess_bulk"]) or row["ranks"] is None]
    worst = min((test["p_value"] for test in parameters.values()), default=None)
    return {
        "gate": "sbc", "passed": not misses and worst is not None and worst >= ALPHA,
        "tolerance": {"min_p_value": ALPHA, "min_ess_bulk": RANK_DRAWS},
        "worst": worst, "parameters": parameters, "replications": len(records),
        "ranked": len(ranked),
        "reruns": reruns, "misses": misses,
    }
