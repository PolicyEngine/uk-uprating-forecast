"""Arm fits and their one same-seed rerun (REGISTRATION.md, Fitting)."""

import numpy as np

from . import diagnostics, params, posterior, sampler, seeds

ADAPT, KEPT, THIN = 20_000, 100_000, 40


def _streams(seed):
    """Rebuild the five streams, including nested power fits (REGISTRATION.md, Software and seeds)."""
    if not isinstance(seed, np.random.SeedSequence):
        return sampler.fit_streams(seed)
    root = np.random.SeedSequence(seed.entropy, spawn_key=seed.spawn_key, pool_size=seed.pool_size)
    return [np.random.default_rng(child) for child in root.spawn(5)]


def fit(arm, data, seed_ints, *, adapt=ADAPT, kept=KEPT, thin=THIN, priors=None, nu_fixed=None,
        reruns=True):
    """Gate stored chains before any spectral-radius discard (REGISTRATION.md, Fitting).

    Set reruns=False when doubling a fit that already needed its rerun.
    """
    first = {}
    for length in (kept, 4 * kept):
        start_rng, *chains = _streams(seed_ints)
        starts = params.prior_draw(arm, start_rng, 4, priors=priors, nu_fixed=nu_fixed)
        result = sampler.run(
            lambda rows: posterior.logpost(arm, rows, data, priors=priors, nu_fixed=nu_fixed),
            starts, chains, adapt=adapt, kept=length, thin=thin,
        )
        diag = diagnostics.diagnostics(result.draws, params.names(arm, nu_fixed=nu_fixed))
        passed = diagnostics.convergence_gate(diag, result.accept)
        if passed or first or not reruns:
            break
        first = {"first_diagnostics": diag, "first_accept": result.accept.tolist()}
        del result

    seed = seed_ints
    if isinstance(seed_ints, np.random.SeedSequence):
        seed = {"entropy": seed_ints.entropy, "spawn_key": list(seed_ints.spawn_key),
                "pool_size": seed_ints.pool_size}
    return {
        "draws": result.draws, "accept": result.accept.tolist(), "diagnostics": diag,
        "passed": passed, "rerun": bool(first), "adapt": adapt, "kept": result.kept,
        "thin": thin, "seed": seed, **first,
    }


def fit_registered(arm, data, origin, k=0, s=None, priors=None, nu_fixed=None):
    """Select the registered arm and seed set (REGISTRATION.md, Software and seeds)."""
    seed = seeds.arm_fit(origin, arm, k) if s is None else seeds.arm_fit(origin, arm, k, s)
    model = "B1" if arm in ("A1", "A1prime", "A1′") else arm
    return fit(model, data, seed, adapt=ADAPT, kept=KEPT, thin=THIN,
               priors=priors, nu_fixed=nu_fixed)
