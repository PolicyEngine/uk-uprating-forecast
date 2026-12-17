#!/usr/bin/env python3
"""Synthetic check of amendment A6 near a unit root (docs/power_choices.md, A6).

Unregistered stream 95 only; no data on this paper's series. True parameters
are prior draws whose spectral radius lies in [0.95, 0.98), just inside the
forward pool's cut, so some fitted modes reach or pass it. Each replication
builds the plug-in pipeline as the power simulation does and scores the base
form at lambda 0 and the oracle form at 0.25. Usage:

    pilot_laplace_boundary.py REPLICATIONS OUT.json
    pilot_laplace_boundary.py --summary OUT.json
"""

import json
import sys

import numpy as np

from uprating_model import diagnostics, params, power

S1993 = np.array([3.0, 3.308])
FIELDS = ("success", "spectral_radius", "laplace_kept", "laplace_used", "laplace_blocks",
          "laplace_uncut", "hessian_floored")


def make_pool(n=80):
    """Prior draws just inside the cut (stream 95, 21)."""
    rng = np.random.default_rng(np.random.SeedSequence([95, 21]))
    rows = []
    while len(rows) < n:
        theta = params.prior_draw("A0M", rng, 1)[0]
        radius = diagnostics.spectral_radius(params.unpack("A0M", theta[None])["Phi"])[0]
        if 0.95 <= radius < 0.98:
            rows.append(theta)
    return np.array(rows)


def _plain(value):
    if value is None or isinstance(value, (bool, np.bool_)):
        return None if value is None else bool(value)
    return float(value) if isinstance(value, (float, np.floating)) else int(value)


def one(r, pool):
    """Build and score one replication, recording every origin's Laplace record."""
    entry = {"replication": r}
    try:
        rep = power.Replication([95, 23, r], pool, S1993)
        entry["modes"] = [{"origin": int(o), **{k: _plain(m[k]) for k in FIELDS}}
                          for o, m in rep.mode_info.items()]
        for form, lam in (("base", 0.0), ("oracle", 0.25)):
            delta = rep.evaluate(form, lam)["delta"]
            entry[f"{form}_finite"] = bool(np.isfinite(delta).all())
    except Exception as error:  # record, do not stop: a raise is the finding
        entry["error"] = f"{type(error).__name__}: {error}"
    return entry


def summary(results):
    modes = [m for r in results for m in r.get("modes", [])]
    kept = np.array([m["laplace_kept"] for m in modes])
    radius = np.array([m["spectral_radius"] for m in modes])
    out = {
        "replications": len(results),
        "errors": [r["error"] for r in results if "error" in r],
        "scores_all_finite": all(r.get("base_finite") and r.get("oracle_finite")
                                 for r in results if "error" not in r),
        "modes": len(modes),
        "modes_radius_ge_098": int((radius >= 0.98).sum()),
        "largest_radius": round(float(radius.max()), 3),
        "kept_min": int(kept.min()),
        "first_block_short": int(sum(m["laplace_blocks"] > 1 or m["laplace_uncut"] for m in modes)),
        "kept_2_to_49_after_top_up": int(((kept >= 2) & (kept < power.LAPLACE_MIN)).sum()),
        "blocks_max": int(max(m["laplace_blocks"] for m in modes)),
        "uncut": int(sum(m["laplace_uncut"] for m in modes)),
        "hessian_floored": int(sum(m["hessian_floored"] for m in modes)),
        "optimiser_misses": int(sum(not m["success"] for m in modes)),
    }
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        with open(sys.argv[2], encoding="utf-8") as fh:
            summary(json.load(fh)["results"])
        raise SystemExit(0)
    n, path = int(sys.argv[1]), sys.argv[2]
    pool = make_pool()
    results = [one(r, pool) for r in range(n)]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"results": results, "summary": summary(results)}, fh, indent=1)
