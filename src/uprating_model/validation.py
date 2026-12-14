"""B1 sampler validation (REGISTRATION.md, Checks before any fit).

Reference layouts and summaries follow PolicyEngine/uk-triple-lock at 87bb389,
src/triple_lock/b1_bayes.py. Stored numpy draws stay on the sampled scale.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import diagnostics, env, inputs, params, posterior, sampler, seeds

ADAPT = 20_000
KEPT = 500_000
EXTENDED_KEPT = 2_000_000
THIN = 100
MIN_ESS = 10_000
ORIGINS = {1: (0,), 2: (0,), 3: inputs.ORIGINS}
_NAMES = params.names("B1")
_NU = _NAMES.index("log_nu_m2")
_B1_NAMES = tuple("nu_m2" if k == "log_nu_m2" else k for k in _NAMES)
# Probability, ESS used inside the MCSE, normal approximation for stored summaries.
_STATS = {
    "p5": (0.05, "ess_tail", 2.113),
    "p50": (0.50, "ess_bulk", 1.253),
    "p95": (0.95, "ess_tail", 2.113),
}


def _finite(x):
    """Represent undefined diagnostics as JSON null (REGISTRATION.md, Outputs)."""
    return float(x) if math.isfinite(x) else None


def _short(diag):
    """Require both ESS thresholds even for check 3 (REGISTRATION.md, Checks before any fit)."""
    return any(not math.isfinite(x) or x < MIN_ESS for x in (diag["ess_bulk"], diag["ess_tail"]))


def comparison(quantity, statistic, value, target, sigma, tolerance, mcse_new, mcse_ref, ess_short):
    """Apply the inclusive pass rule (REGISTRATION.md, Checks before any fit)."""
    delta = value - target
    bound = max(tolerance * sigma, 4 * math.hypot(mcse_new, mcse_ref))
    if not all(map(math.isfinite, (sigma, mcse_new, mcse_ref))):
        bound = math.nan
    return {
        "quantity": quantity, "statistic": statistic,
        "numpy": _finite(value), "target": _finite(target), "delta": _finite(delta),
        "sigma": _finite(sigma), "tolerance": tolerance,
        "mcse_new": _finite(mcse_new), "mcse_ref": _finite(mcse_ref),
        "bound": _finite(bound), "ess_short": ess_short,
        "passed": bool(not ess_short and abs(delta) <= bound),
    }


def _quantities(theta, derived):
    """Evaluate B1 quantities while keeping leading axes (REGISTRATION.md, Checks before any fit)."""
    if derived is None:
        return theta, _B1_NAMES
    columns = derived(theta.reshape(-1, len(_NAMES)))
    if len(columns) != 14:
        raise ValueError("Expected 14 derived B1 quantities")
    values = np.column_stack(tuple(columns.values()))
    return values.reshape(*theta.shape[:-1], len(columns)), tuple(columns)


def _diagnose(draws, derived):
    """Diagnose the intact chains on comparison scales (REGISTRATION.md, Checks before any fit)."""
    theta = draws.copy()
    theta[..., _NU] = np.exp(theta[..., _NU])
    values, names = _quantities(theta, derived)
    return theta, values, diagnostics.diagnostics(values, names)


def _comparisons(check, theta, values, diag, reference, derived):
    """Discard for quantiles and SD only (REGISTRATION.md, Checks before any fit)."""
    stable, _ = diagnostics.retained(theta, "B1")
    retained, names = _quantities(stable, derived)
    if check == 1:
        ref_diag = diagnostics.diagnostics(reference, names)
        ref_stable, _ = diagnostics.retained(reference, "B1")
    results = []
    for j, name in enumerate(names):
        x = retained[:, j]
        if check == 1:
            sigma = ref_stable[:, j].std(ddof=1)
        elif check == 2:
            sigma = reference["posterior"][name]["sd"]
        else:
            sigma = x.std(ddof=1) if len(x) > 1 else math.nan
        for stat in (("p50",) if check == 3 else _STATS):
            p, key, factor = _STATS[stat]
            tolerance = 0.15 if check == 3 else (0.10 if stat == "p50" else 0.20)
            value = np.quantile(x, p) if len(x) else math.nan
            mcse = diagnostics.quantile_mcse(values[:, :, j], p, ess=diag[name][key])
            if check == 1:
                target = np.quantile(ref_stable[:, j], p)
                ref_mcse = diagnostics.quantile_mcse(reference[:, :, j], p, ess=ref_diag[name][key])
            else:
                target = (reference["posterior"][name][stat] if check == 2
                          else reference["posterior_median"][name])
                ref_mcse = factor * sigma / math.sqrt(reference["worst"][key])
            results.append(comparison(name, stat, value, target, sigma, tolerance, mcse,
                                      ref_mcse, _short(diag[name])))
    return results, len(stable)


def fit(check, origin, attempt, draws_path, *, logpost, reference, derived=None):
    """Run one validation fit (REGISTRATION.md, Checks before any fit and Software and seeds).

    Supply the full reference chains for check 1, the S12 run for check 2 or
    one chronological fit for check 3. The latter two use B1's derived function.
    """
    if origin not in ORIGINS[check] or attempt not in (0, 1):
        raise ValueError("Unregistered validation origin or attempt")
    if (check == 1) != (derived is None):
        raise ValueError("Only checks 2 and 3 use derived quantities")
    seed = seeds.validation_fit(check, origin, attempt)
    start_rng, *chain_rngs = sampler.fit_streams(seed)
    starts = params.prior_draw("B1", start_rng, 4)
    result = sampler.run(logpost, starts, chain_rngs, adapt=ADAPT, kept=KEPT, thin=THIN)
    theta, values, diag = _diagnose(result.draws, derived)
    short = [name for name, d in diag.items() if _short(d)]
    if short:
        sampler.extend(result, EXTENDED_KEPT - result.kept)
        theta, values, diag = _diagnose(result.draws, derived)

    comparisons, retained = _comparisons(check, theta, values, diag, reference, derived)
    path = Path(draws_path)
    with path.open("wb") as f:
        np.save(f, np.ascontiguousarray(result.draws, dtype="<f8"), allow_pickle=False)
    return {
        "check": check, "origin": origin, "attempt": attempt, "seed": seed,
        "chains": len(chain_rngs), "adapt": ADAPT, "kept": result.kept, "thin": result.thin,
        "extended": bool(short), "initial_ess_short": short, "accept": result.accept.tolist(),
        "diagnostics": {k: {s: _finite(x) for s, x in d.items()} for k, d in diag.items()},
        "draws_retained": retained, "draws_discarded": math.prod(theta.shape[:2]) - retained,
        "parameters": list(_NAMES), "draws_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "comparisons": comparisons, "passed": all(c["passed"] for c in comparisons),
    }


def _reference(directory, check, origin):
    """Read only the relevant B1 target (REGISTRATION.md, Checks before any fit)."""
    if check == 1:
        manifest = json.loads((directory / "fit.json").read_text(encoding="utf-8"))
        if tuple(manifest["parameters"]) != _B1_NAMES:
            raise ValueError("Unexpected B1 posterior column order")
        path = directory / "posterior.npy"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["posterior_sha256"]:
            raise ValueError("B1 posterior hash differs from fit.json")
        draws = np.load(path, allow_pickle=False)
        if draws.shape != (4, 2500, len(_NAMES)):
            raise ValueError("Unexpected B1 reference chain shape")
        return draws
    if check == 2:
        runs = json.loads((directory / "sensitivity.json").read_text(encoding="utf-8"))["runs"]
        return runs["S12"]

    record = json.loads((directory / "backtest.json").read_text(encoding="utf-8"))
    chronological = record["hold_outs"]["chronological"]
    # The saved origins lists contain labels only. Each treatment's row
    # preserves the original (year, label) pair used to key the refits.
    pairs = {(r["origin_year"], r["origin"]) for r in chronological["rows"]}
    names = dict(pairs)
    fits = chronological["fits"]
    if (len(pairs) != len(names) or set(names) != set(ORIGINS[3])
            or len(fits) != len(names) or set(names.values()) != set(fits)):
        raise ValueError("Expected one chronological fit per registered origin")
    return fits[names[origin]]


def fit_registered(check, origin, attempt, draws_path):
    """Bind the pinned reference and latest inputs (REGISTRATION.md, Checks before any fit)."""
    env.check_triple_lock()
    from triple_lock import b1_bayes as B

    if tuple(B.PARAMS) != _B1_NAMES:
        raise ValueError("B1 parameter layouts disagree")
    reference = _reference(B.OUT, check, origin)
    if check == 1:
        data = inputs.b1_data_latest()
    elif check == 2:
        data = inputs.b1_data_latest(outturns_only=True)
    else:
        data = inputs.b1_data_latest(origin=origin)
    return fit(check, origin, attempt, draws_path, reference=reference,
               logpost=lambda theta: posterior.logpost("B1", theta, data),
               derived=None if check == 1 else B.derived)
