"""Forecast input checks only (REGISTRATION.md, Data, Signals and Forward distributions)."""

import csv
import io
import os
from pathlib import Path

import numpy as np
import pytest

from uprating_model import env, forecasts, inputs
from uprating_model.inference import CELLS


def _rows(filename):
    """Read the committed signal records (REGISTRATION.md, Signals)."""
    with (inputs.DATA / filename).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


@pytest.mark.skipif(not os.getenv("UPRATING_TRIPLE_LOCK_SRC"), reason="Pinned sources unset")
def test_obr_complete():
    """Check both OBR panels without reading any outcomes (REGISTRATION.md, Data)."""
    for matrix, n in ((forecasts.obr_matrix(), 52), (forecasts.obr_forward(), 4)):
        assert matrix.shape == (n, 2) and matrix.dtype == np.float64
        assert np.isfinite(matrix).all()


def test_obr_forecast_columns_and_units(monkeypatch):
    """Read shuffled synthetic rows in points (REGISTRATION.md, Data and Forward distributions)."""
    spring = ["variable,forecast,year_forecast_made,forecast_vintage,horizon_years,target_year"]
    central = ["basis,period,source,variable,p50,value"]
    for k, variable in enumerate(("earnings", "cpi")):
        for i, (o, h) in reversed(list(enumerate(CELLS))):
            vintage = "June 2010 Budget forecast" if o == 2010 else f"March {o} EFO"
            spring.append(f"{variable},{(i - k) / 100},{o},{vintage},{h},{o + h}")
        for year in range(2030, 2026, -1):
            central.append(f"calendar_year,{year},OBR October 2026 EFO,{variable},99,"
                           f"{(year - 2027 - k) / 100}")
            central.append(f"q3_yoy,{year}Q3,OBR October 2026 EFO,{variable},99,99")
    files = {"obr_forecast_errors.csv": spring, "obr_central_forecast.csv": central}
    monkeypatch.setattr(env, "triple_lock_src", lambda: Path("src"))
    monkeypatch.setattr(Path, "open", lambda path, **kw: io.StringIO("\n".join(files[path.name])))
    for matrix, n in ((forecasts.obr_matrix(), 52), (forecasts.obr_forward(), 4)):
        np.testing.assert_array_equal(matrix, np.arange(n)[:, None] + [-1, 0])


@pytest.mark.parametrize("name", ["S2", "S3", "S4"])
def test_signal_family_by_variable(name):
    """Match every primary cell to the frozen family (REGISTRATION.md, Multiplicity)."""
    covered = {
        (int(r["origin"]), int(r["h"])): (int(r["cpi"]), int(r["earnings"]))
        for r in _rows("signal_family.csv") if r["signal"] == name
    }
    mask = np.array([covered.get(tuple(cell), (0, 0)) for cell in CELLS], dtype=bool)
    matrix = forecasts.signal_matrix(name)
    assert matrix.shape == (52, 2) and matrix.dtype == np.float64
    np.testing.assert_array_equal(np.isfinite(matrix), mask)
    assert np.isnan(matrix[~mask]).all()


def test_s2_printed_averages_and_s4_projection_columns():
    """Check the selected editions and projection values (REGISTRATION.md, Signals)."""
    selected = {int(r["origin"]): r for r in _rows("dates/selections.csv")}
    s2 = forecasts.signal_matrix("S2")
    s4 = forecasts.signal_matrix("S4")
    averages = _rows("compiled/s2_hmt_averages.csv")
    for k, (variable, filename, column) in enumerate((
        ("cpi", "s4_cpi.csv", "value"), ("earnings", "s4_awe.csv", "average"),
    )):
        printed = {
            (r["edition"], int(r["year"])): float(r["value"])
            for r in averages if r["variable"] == variable and r["rule"] == "registered"
        }
        projections = {
            (r["report"], int(r["target_year"])): float(r[column])
            for r in _rows("compiled/" + filename) if r[column]
        }
        assert all(s2[i, k] == printed[selected[o]["s2_edition"], o + h]
                   for i, (o, h) in enumerate(CELLS) if np.isfinite(s2[i, k]))
        assert all(s4[i, k] == projections[selected[o]["s4_report"], o + h]
                   for i, (o, h) in enumerate(CELLS) if np.isfinite(s4[i, k]))


@pytest.mark.parametrize("variant,month,count", [
    (None, "December", 24), ("wedge_2011", "December", 24),
    ("eight_month", "May", 33), ("september", "September", 23),
])
def test_s3_forward_and_wedge(variant, month, count):
    """Check each maturity's cells and wedge (REGISTRATION.md, Sensitivities)."""
    cells = {
        (int(r["origin"]), int(r["h"])) for r in _rows("dates/s3_coverage.csv")
        if month in r["variant"] and r["covered"] == "True"
    }
    assert len(cells) == count
    forwards = {
        (int(r["origin"]), int(r["h"])): float(r["forward"])
        for r in _rows("compiled/s3_forwards.csv") if month in r["variant"] and r["forward"]
    }
    column = "sensitivity_wedge" if variant == "wedge_2011" else "registered_wedge"
    wedges = {int(r["origin"]): float(r[column]) for r in _rows("compiled/s3_wedge.csv")}
    matrix = forecasts.signal_matrix("S3", variant)
    assert np.isnan(matrix[:, 1]).all()
    assert {tuple(cell) for cell in CELLS[np.isfinite(matrix[:, 0])]} == cells
    for value, (o, h) in zip(matrix[:, 0], CELLS, strict=True):
        if (o, h) in cells:
            assert value == forwards[o, h] - wedges[o]
        else:
            assert np.isnan(value)


@pytest.mark.parametrize("name,variant", [("S5", None), ("S3", "other"), ("S2", "september")])
def test_unknown_signal(name, variant):
    """Reject unregistered substitutions (REGISTRATION.md, Signals)."""
    with pytest.raises(ValueError):
        forecasts.signal_matrix(name, variant)
