"""Independent unit gates 7 and 8 (REGISTRATION.md, Checks before any fit)."""

import csv
from pathlib import Path

import numpy as np

from uprating_model import env, inputs

DATA = Path(__file__).resolve().parents[3] / "data"
TOLERANCE = {"absolute": 1e-8, "relative": 1e-9}


def gate7():
    """Check a synthetic floor count (REGISTRATION.md, Checks before any fit, 7).

    PolicyEngine/uk-triple-lock at 87bb389, src/triple_lock/ts_backtest.py.
    """
    env.check_triple_lock()
    from triple_lock.ts_backtest import candidate_score

    # Only years 1 and 2 have earnings strictly below 2.5, even with CPI above it.
    points = np.array([[3.1, 1.0], [1.0, 2.49], [1.2, 2.5], [1.0, 4.0]])
    path = points / 100
    result = candidate_score(path[None], path, seed=[20261207, 7, 2010])
    predicted = result["predicted_floor_frequency"]
    realised = result["realised_floor_frequency"]
    worst = float(np.max(np.abs(np.array([predicted, realised]) - 2 / 4)))
    finite = np.isfinite(worst)
    return {
        "gate": 7, "passed": worst <= TOLERANCE["absolute"], "tolerance": TOLERANCE,
        "worst": worst if finite else None, "path_points": points.tolist(), "hand_count": 2,
        "predicted": predicted if np.isfinite(predicted) else None,
        "realised": realised if np.isfinite(realised) else None,
    }


def _rows(path):
    """Read raw reference rows independently (REGISTRATION.md, Data)."""
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _references():
    """Read both vintages directly, retaining the annual overlap (REGISTRATION.md, Data)."""
    published = {
        (r["series"], int(r["year"]), int(r["month"])): float(r["value"])
        for r in _rows(DATA / "dates/vintage_needed.csv")
    }
    tl_data = env.triple_lock_src().parent / "data"
    monthly = {}
    months = {"JAN": 1, "JUL": 7, "SEP": 9, "NOV": 11, "DEC": 12}
    for series, name in (
        ("D7G7", "ons_d7g7_cpi_annual_rate.csv"),
        ("KAC3", "ons_kac3_awe_total_pay_3m_yoy.csv"),
    ):
        with (tl_data / "raw" / name).open(newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                parts = row[0].split()
                if len(parts) == 2 and parts[0].isdigit() and parts[1] in months:
                    monthly[series, int(parts[0]), months[parts[1]]] = float(row[1])
    annual = {
        int(r["determination_year"]): [
            100 * float(r["cpi_september_12m"]), 100 * float(r["awe_total_pay_may_jul_3m_yoy"])
        ]
        for r in _rows(tl_data / "triple_lock_actual_inputs.csv")
    }
    selections = {int(r["origin"]): r for r in _rows(DATA / "dates/selections.csv")}
    waves = {int(r["year"]): r for r in _rows(DATA / "compiled/s5_agents.csv")}
    return {"as_published": published, "latest": monthly}, annual, selections, waves


class _Checks:
    """Count scalar checks and identify mismatches by year (REGISTRATION.md, Checks before any fit)."""

    def __init__(self):
        self.counts = {}
        self.failures = []
        self.worst = 0.0

    def require(self, ok, field):
        """Check metadata and alignment (REGISTRATION.md, Checks before any fit, 8)."""
        if not ok:
            self.failures.append({"field": field})

    def compare(self, field, years, actual, expected):
        """Enforce the tolerance and structural gaps (REGISTRATION.md, Checks before any fit, 8)."""
        a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        if a.shape != b.shape or len(a) != len(years):
            self.failures.append({"field": field, "shape": list(a.shape), "expected": list(b.shape)})
            return
        self.counts[field] = int(a.size)
        delta = np.abs(a - b)
        limit = np.maximum(TOLERANCE["absolute"], TOLERANCE["relative"] * np.abs(b))
        good = (np.isfinite(delta) & (delta <= limit)) | (np.isnan(a) & np.isnan(b))
        self.worst = max(self.worst, float(delta[np.isfinite(delta)].max(initial=0)))
        for index in np.argwhere(~good):
            self.failures.append({"field": field, "year": int(years[index[0]]),
                                  "component": index[1:].tolist()})

    def result(self):
        """Summarise this group of checks (REGISTRATION.md, Checks before any fit, 8)."""
        return {"passed": not self.failures, "worst": self.worst,
                "checked": self.counts, "failures": self.failures}


def _levels(check, field, years, values, ref):
    """Exempt just pre-2001 earnings (REGISTRATION.md, Checks before any fit, 8)."""
    values = np.asarray(values, dtype=float)
    if values.shape != (len(years), 2):
        check.require(False, field + ".shape")
        return
    check.compare(field + ".cpi", years, values[:, 0], [ref["D7G7", y, 9] for y in years])
    pay_years = [y for y in years if y >= 2001]
    check.compare(field + ".earnings", pay_years, values[np.asarray(years) >= 2001, 1],
                  [ref["KAC3", y, 7] for y in pay_years])


def _targets(check, field, values, years, ref):
    """Check the measured target set and values (REGISTRATION.md, Data, Treatments)."""
    check.require(set(values) == {str(y) for y in years}, field + ".years")
    if years:
        _levels(check, field, years, [values.get(str(y), [None, None]) for y in years], ref)


def _bridge(check, origin, vintage, ref, selection, waves):
    """Check each history and its separate current readings (REGISTRATION.md, Models, A0M)."""
    forward = origin == 2026
    last = origin if forward else origin - 1
    cpi = "2026-01" if forward else selection["z_cpi_month"]
    pay = "2025-12" if forward else selection["z_kac3_month"]
    names = {
        "cpi": "January of t" if cpi[5:7] == "01" else "December of t-1",
        "kac3": "October-December of t-1" if pay[5:7] == "12" else "September-November of t-1",
    }
    for start in (1989, 1993, 1997, 2001):
        years = list(range(start, last + 1))
        readings = []
        for t in range(start + 1, origin + 1):
            c = ref["D7G7", int(cpi[:4]) - origin + t, int(cpi[5:7])]
            e = np.nan if t < 2002 else ref["KAC3", int(pay[:4]) - origin + t, int(pay[5:7])]
            readings.append([c, e])
        for survey in ([False] if forward else [False, True]):
            label = f"{'S5' if survey else 'A0/A0M'}.{start}"
            d = inputs.arm_data(origin, vintage, start, forward, with_survey=survey)
            check.require(d["years"].tolist() == years, label + ".years")
            check.require(d["z_months"] == names, label + ".z_months")
            _levels(check, label + ".s", years, d["s"], ref)
            check.compare(label + ".z", years[1:], d["z"], readings[:len(years) - 1])
            if forward:
                check.require(d["z_o"] is None, label + ".z_o")
            else:
                check.compare(label + ".z_o", [origin], [d["z_o"]], [readings[-1]])
            if survey:
                history = [np.nan if y < 2007 else float(waves[y]["value"]) for y in years[1:]]
                check.compare(label + ".zS", years[1:], d["zS"], history)
                check.compare(label + ".zS_o", [origin], [d["zS_o"]], [waves[origin]["value"]])
                check.require(waves[origin]["published"] <= selection["information_date"],
                              label + ".published")
    return names


def _b1(check, origin, vintage, ref, arm):
    """Check both sides of each transition and the actuals CSV (REGISTRATION.md, Data)."""
    record = inputs.input_record(origin, vintage, arm=arm)
    last = 2010 if arm == "A1" else min(2010, origin - 1)
    years = list(range(1990, 2026 if arm == "A1" else last + 1))
    check.require(record["year"] == years and record["outturn_last"] == last, arm + ".years")
    _levels(check, arm + ".cur", years, record["cur"], ref)
    _levels(check, arm + ".lag", [y - 1 for y in years], record["lag"], ref)
    _targets(check, arm + ".errors", record["error_record_outturns"], range(2011, origin), ref)
    _targets(check, arm + ".scoring", record["scoring_outturns"], range(origin + 1, origin + 5), ref)


def gate8():
    """Check every fitted vintage and origin, without scoring (REGISTRATION.md, Checks before any fit, 8)."""
    env.check_triple_lock()
    references, annual, selections, waves = _references()
    overlap = _Checks()
    years = list(range(2010, 2027))
    overlap.require(sorted(annual) == years, "annual.years")
    _levels(overlap, "annual", years, [annual[y] for y in years], references["latest"])
    details = []
    for vintage, ref in references.items():
        for origin in (*range(2010, 2023), 2026):
            check = _Checks()
            selection = None if origin == 2026 else selections[origin]
            names = _bridge(check, origin, vintage, ref, selection, waves)
            if origin != 2026:
                _targets(check, "shared.scoring", inputs.scoring_outturns(origin, vintage),
                         range(origin + 1, origin + 5), ref)
                _b1(check, origin, vintage, ref, "A1prime")
                if vintage == "latest":
                    _b1(check, origin, vintage, ref, "A1")
            details.append({"origin": origin, "vintage": vintage, "z_months": names, **check.result()})
    groups = [overlap.result(), *details]
    return {
        "gate": 8, "passed": all(g["passed"] for g in groups), "tolerance": TOLERANCE,
        "worst": max(g["worst"] for g in groups), "details": details,
        "latest_annual_vs_monthly": {"years": years, **overlap.result()},
    }
