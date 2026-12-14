"""Root entropies for REGISTRATION.md, Software and seeds.

Common random numbers, extensions, same-seed reruns and the iid power
sensitivity each reuse their original root. Children are spawned by callers.
"""

from itertools import product

import numpy as np


_ORIGINS = range(2010, 2023)
_DATA_SETS = (2010, 2022)
_SETS = range(5)
_ARM_CODES = {"A0": 0, "A0M": 1, "A1": 2, "A1′": 3, "A1prime": 3, "S5": 4}

# REGISTRATION.md, Sensitivities. Reserve the conditional S3 slots even when
# an alternative is unavailable. The two quarterly series change f together.
SENSITIVITIES = {
    1: "start 1989", 2: "start 1997", 3: "start 2001",
    4: "sigma median 0.75", 5: "sigma median 3.0", 6: "z_rho mean 0.4",
    7: "m_e sd 1.5", 8: "m_e mean 3.5", 9: "m_e mean 4.5",
    10: "beta centre 0", 11: "beta centre 1", 12: "truncated beta", 13: "independent beta",
    14: "other vintage", 15: "suspended, including omission of 2021", 16: "EFO publication",
    17: "quarterly CPI and earnings", 18: "S3 wedge from 2011",
    19: "S3 eight-month lag", 20: "S3 September",
    21: "block length 2", 22: "block length 4", 23: "nu fixed at 30",
    24: "CPI reading only", 25: "forward beta by target year", 26: "iid power errors",
}


def _arm(arm):
    """Distinguish A1 and A1′ fits (REGISTRATION.md, Software and seeds)."""
    code = _ARM_CODES.get(arm, arm)
    if code not in range(5):
        raise ValueError(f"Unknown fit arm {arm!r}")
    return int(code)


def arm_fit(origin, arm, k=0, s=None):
    """Arm fit, optionally under a sensitivity (REGISTRATION.md, Software and seeds)."""
    seed = [20261201, int(origin), _arm(arm), int(k)]
    if s is not None:
        if s not in SENSITIVITIES:
            raise ValueError(f"Unknown sensitivity {s!r}")
        seed.append(int(s))
    return seed


def validation_fit(check, origin=0, attempt=0):
    """Sampler validation (REGISTRATION.md, Software and seeds)."""
    return [20261201, 9, int(check), int(origin), int(attempt)]


def sbc(arm, origin, replication, attempt=0):
    """Calibration including the prior rejection draws (REGISTRATION.md, Software and seeds)."""
    return [20261204, _arm(arm), int(origin), int(replication), int(attempt)]


def forecast_paths(origin, k=0):
    """Common path streams (REGISTRATION.md, Software and seeds)."""
    return [20261205, int(origin), int(k)]


def power(scenario, replication):
    """Power simulation (REGISTRATION.md, Software and seeds)."""
    return [20261202, int(scenario), int(replication)]


def lambda_search(g, replication):
    """Null and gain searches (REGISTRATION.md, Software and seeds)."""
    return [20261203, int(g), int(replication)]


def encompassing_bootstrap():
    """Encompassing regression bootstrap (REGISTRATION.md, Software and seeds)."""
    return [20261206]


def unit_gate(gate, data_set):
    """Unit gate prior draws and simulations (REGISTRATION.md, Software and seeds)."""
    return [20261207, int(gate), int(data_set)]


def numpyro(origin):
    """Singleton containing the optional PRNGKey integer (REGISTRATION.md, Software and seeds)."""
    return [20261208 + int(origin)]


def permutation(j):
    """Power simulation permutation (REGISTRATION.md, Software and seeds)."""
    return [20261130, int(j)]


def block_bootstrap():
    """Secondary block bootstrap (REGISTRATION.md, Software and seeds)."""
    return [20261129]


def all_registered():
    """Enumerate potential roots once each (REGISTRATION.md, Software and seeds).

    Reserve all spring origins and seed sets for possible refits, including
    conditional survey coverage, alternative input availability and retries.
    Changes confined to beta, scoring or paths do not require new fit seeds.
    """
    # A1 only reproduces B1. Reserve A1′ refits for changed priors, inputs
    # or error cells. The suspended treatment leaves all histories measured.
    base = (*range(1, 10), 14, 23)
    refits = {
        0: base,
        1: (*base, 16, 24),
        2: (),
        3: (4, 5, 7, 8, 9, 14, 17, 23),
        4: (*range(4, 10), 14, 16, 23),
    }
    roots = []
    for origin, arm, k in product(_ORIGINS, refits, _SETS):
        roots.append(arm_fit(origin, arm, k))
        roots.extend(arm_fit(origin, arm, k, s) for s in refits[arm])
    for arm in (0, 1):
        roots.append(arm_fit(2026, arm))
        roots.extend(arm_fit(2026, arm, s=s) for s in refits[arm] if s != 16)

    for check in (1, 2, 3):
        years = _ORIGINS if check == 3 else (0,)
        roots.extend(validation_fit(check, year, a) for year, a in product(years, range(2)))
    roots.extend(sbc(*args) for args in product((0, 1), _DATA_SETS, range(200), range(2)))
    roots.extend(forecast_paths(o, k) for o, k in product(_ORIGINS, _SETS))
    roots.append(forecast_paths(2026))
    roots.extend(power(*args) for args in product(range(9), range(500)))
    roots.extend(lambda_search(*args) for args in product(range(5), range(1000)))
    roots.append(encompassing_bootstrap())
    roots.extend(unit_gate(*args) for args in product(range(1, 9), _DATA_SETS))
    roots.extend(numpyro(o) for o in _ORIGINS)
    roots.extend(permutation(j) for j in range(10))
    roots.append(block_bootstrap())
    return roots


def assert_unique(seeds):
    """Check generated states including zero padding (REGISTRATION.md, Software and seeds)."""
    seen = {}
    for seed in seeds:
        state = np.random.SeedSequence(seed).generate_state(8).tobytes()
        if state in seen:
            raise AssertionError(f"SeedSequence collision for {seen[state]} and {seed}")
        seen[state] = seed
