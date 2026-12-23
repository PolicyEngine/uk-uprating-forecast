"""Model reduction check (REGISTRATION.md, Checks before any fit)."""

import numpy as np

from ..likelihood import loglik
from ..params import names, prior_draw
from ..seeds import unit_gate


def gate2(data, data_set=None):
    """A0M without readings or loadings reduces to A0 (REGISTRATION.md, Checks before any fit)."""
    year = int(data["origin"] if data_set is None else data_set)
    if year not in (2010, 2022) or year != int(data.get("origin", year)):
        raise ValueError("Gate 2 requires the matching 2010 or 2022 data set")
    seed = unit_gate(2, year)
    theta = prior_draw("A0M", np.random.default_rng(seed), 100)
    for key in ("g_c", "g_e"):
        theta[:, names("A0M").index(key)] = 0
    missing = dict(data, z=np.full_like(data["z"], np.nan, dtype=np.float64), z_o=None)
    a = loglik("A0M", theta, missing)
    b = loglik("A0", theta[:, :len(names("A0"))], data)
    atol, rtol = 1e-8, 1e-9
    finite = np.isfinite(a) & np.isfinite(b)
    error = np.full(len(b), np.inf)
    error[finite] = np.abs(a[finite] - b[finite])
    tolerance = np.maximum(atol, rtol * np.abs(b))
    ratio = np.full(len(b), np.inf)
    ratio[finite] = error[finite] / tolerance[finite]
    i = int(ratio.argmax())
    return {
        "gate": 2, "data_set": year, "seed": seed, "draws": len(theta),
        "passed": bool((ratio <= 1).all()),
        "tolerance": {"absolute": atol, "relative": rtol, "rule": "maximum"},
        "worst": float(error[i]) if finite[i] else None,
        "worst_draw": i, "worst_ratio": float(ratio[i]) if finite[i] else None,
        "a0m": float(a[i]) if finite[i] else None, "a0": float(b[i]) if finite[i] else None,
        "nonfinite_draws": int((~finite).sum()),
    }
