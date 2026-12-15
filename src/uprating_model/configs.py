"""Arm, prior and combination choices (REGISTRATION.md, Models and Sensitivities)."""

from dataclasses import dataclass, replace
from math import log

import numpy as np

from . import inputs, seeds

_BASES = ("A0", "A0M")
_PRIMARY = (*_BASES, "A1prime", "S5")
_STARTS = {1: 1989, 2: 1997, 3: 2001}
_PRIORS = {
    4: {"sigma_median": 0.75},
    5: {"sigma_median": 3.0},
    6: {"z_rho_mu": 0.4},
    7: {"m_e_sd": 1.5},
    8: {"m_e_mu": 3.5},
    9: {"m_e_mu": 4.5},
}
_B1_PRIORS = {
    4: {"log_sigma_mu": log(0.75)},
    5: {"log_sigma_mu": log(3.0)},
    7: {"m_sd": (0.5, 1.5)},
    8: {"m_mu": (2.0, 3.5)},
    9: {"m_mu": (2.0, 4.5)},
}
_REFITS = {
    **{s: _BASES for s in _STARTS},
    **{s: _PRIMARY if s in _B1_PRIORS else (*_BASES, "S5") for s in _PRIORS},
    14: _PRIMARY,
    16: ("A0M", "S5"),
    23: _PRIMARY,
    24: ("A0M",),
}
_S3_VARIANTS = {18: "wedge_2011", 19: "eight_month", 20: "september"}
NOT_TESTED = {
    "17": (
        "The June 2010 Budget documents give Q2 and Q4 CPI and annual earnings only, and "
        "the OBR's site refused our requests for its workbooks, so Q3 CPI and Q2 earnings "
        "could not be compiled for all 13 origins."
    ),
}


@dataclass(frozen=True)
class Fit:
    """One configuration and fit arm (REGISTRATION.md, Fitting)."""

    cfg: str
    arm: str
    model: str
    origins: tuple[int, ...] = tuple(range(2010, 2023))
    vintage: str = "as_published"
    start: int = 1993
    priors: dict | None = None
    nu_fixed: float | None = None
    k: int = 0
    s: int | None = None

    @property
    def forward(self):
        """Distinguish the autumn origin in either vintage (REGISTRATION.md, Forward distributions)."""
        return self.origins == (2026,)

    def seed(self, origin):
        """Use the arm name even for a shared model (REGISTRATION.md, Software and seeds)."""
        return seeds.arm_fit(origin, self.arm, self.k, self.s)


def _backtest(cfg, arm, k=0, s=None):
    """Resolve the primary arms' prior conventions (REGISTRATION.md, Sensitivities)."""
    prime = arm == "A1prime"
    priors = (_B1_PRIORS if prime else _PRIORS).get(s)
    return Fit(
        cfg, arm, "B1" if prime else arm, k=k, s=s,
        vintage="latest" if s == 14 else "as_published",
        start=1989 if prime else _STARTS.get(s, 1993),
        priors=priors.copy() if priors else None, nu_fixed=30 if s == 23 else None,
    )


def fits():
    """List all enabled fits, reusing the existing A0M forward fit (REGISTRATION.md, Fitting)."""
    return (
        *(_backtest(f"k{k}", arm, k=k) for k in range(5) for arm in _PRIMARY),
        Fit("a1", "A1", "B1", vintage="latest", start=1989),
        *(_backtest(f"k0-s{s:02}", arm, s=s) for s, arms in _REFITS.items() for arm in arms),
        Fit("fwd", "A0", "A0", origins=(2026,)),
        *(Fit("k0-s14", arm, arm, origins=(2026,), vintage="latest", s=14) for arm in _BASES),
    )


def data(fit, origin):
    """Route each arm to its vintage and history (REGISTRATION.md, Data)."""
    if fit.arm == "A1":
        return inputs.b1_data_latest(origin=origin)
    if fit.arm == "A1prime":
        return inputs.a1prime_data(origin, fit.vintage)
    if fit.forward:
        return inputs.arm_data(origin, fit.vintage, forward=True)
    if fit.s == 16:
        from . import efo_readings

        return efo_readings.arm_data(origin, fit.vintage, with_survey=fit.arm == "S5")
    if fit.s == 24:
        result = inputs.arm_data(origin, fit.vintage)
        result = dict(result, z=result["z"].copy(), z_o=result["z_o"].copy())
        result["z"][:, 1] = np.nan
        result["z_o"][1] = np.nan
        return result
    return inputs.arm_data(origin, fit.vintage, start=fit.start, with_survey=fit.arm == "S5")


@dataclass(frozen=True)
class Combo:
    """One shift of an existing base fit (REGISTRATION.md, A2, A2M and the weight on the OBR)."""

    cfg: str
    base: str
    treatment: str
    arm: str
    kind: str = "draw"
    source: str = "OBR"
    base_cfg: str = "k0"
    b_mu: float = 0.5
    independent: bool = False
    variant: str | None = None


def combinations():
    """List both treatments and the shifts that reuse k0 (REGISTRATION.md, Sensitivities)."""
    rows = []
    for fit in fits():
        if fit.arm not in _BASES or fit.forward:
            continue
        arm = "A2" if fit.arm == "A0" else "A2M"
        for treatment in ("measured", "suspended"):
            row = Combo(fit.cfg, fit.arm, treatment, arm, base_cfg=fit.cfg)
            rows.extend((
                row,
                replace(row, arm=f"{arm}_beta1", kind="one"),
                replace(row, arm=f"{arm}_betamean", kind="mean"),
            ))
            signals = []
            if fit.arm == "A0M":
                signals = [replace(row, arm=name, source=name) for name in ("S2", "S3", "S4")]
                rows.extend(signals)
            if fit.cfg == "k0":
                for job in (row, *signals):
                    rows.extend((
                        replace(job, cfg="k0-s10", b_mu=0.0),
                        replace(job, cfg="k0-s11", b_mu=1.0),
                        replace(job, cfg="k0-s12", kind="truncated"),
                        replace(job, cfg="k0-s13", independent=True),
                    ))
                if fit.arm == "A0M":
                    rows.extend(replace(row, cfg=f"k0-s{s}", arm="S3", source="S3", variant=name)
                                for s, name in _S3_VARIANTS.items())
    return tuple(rows)
