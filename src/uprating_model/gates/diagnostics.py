"""Parameter layout checks for REGISTRATION.md, Checks before any fit."""

import numpy as np

from ..diagnostics import diagnostics


_A0 = (
    "phi_cc", "phi_ce", "phi_ec", "phi_ee", "log_sigma_c", "log_sigma_e",
    "z_rho", "log_nu_m2", "m_c", "m_e",
)
_A0M = _A0 + (
    "psi_c", "psi_e", "g_c", "g_e", "log_sigma_vc", "log_sigma_ve", "z_rho_v",
)
ARM_NAMES = {
    "A0": _A0,
    "A0M": _A0M,
    "S5": _A0M + ("delta_S", "psi_S", "g_S", "log_sigma_vS"),
    "B1": _A0[:7] + ("zeta", "log_kappa_c", "log_kappa_e") + _A0[7:],
}


def gate_5():
    """Check names and reject wrong widths (REGISTRATION.md, Checks before any fit)."""
    cases = []
    for year in (2010, 2022):
        seed = [20261207, 5, year]
        rng = np.random.default_rng(seed)
        for arm, names in ARM_NAMES.items():
            d = len(names)
            draws = rng.standard_normal((4, 25, d + 1))
            try:
                reported = list(diagnostics(draws[..., :d], names))
            except ValueError:
                reported = []
            rejected = []
            for width in (d - 1, d + 1):
                try:
                    diagnostics(draws[..., :width], names)
                except ValueError:
                    rejected.append(width)
            cases.append({
                "arm": arm,
                "seed": seed,
                "columns": d,
                "reported_names": reported,
                "rejected_widths": rejected,
                "failures": int(reported != list(names)) + 2 - len(rejected),
            })
    worst = max(case["failures"] for case in cases)
    return {"gate": 5, "passed": worst == 0, "tolerance": 0, "worst": worst, "cases": cases}
