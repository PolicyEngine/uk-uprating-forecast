"""Forecasts in percentage points, CPI then earnings (REGISTRATION.md, Data and Signals)."""

import csv
from decimal import Decimal

import numpy as np

from . import env, inputs
from .inference import CELLS

_VARIABLES = ("cpi", "earnings")
_COMPILED = inputs.DATA / "compiled"
_S3_FORWARD = {
    None: "primary: ends 1 December t",
    "wedge_2011": "primary: ends 1 December t",
    "eight_month": "sensitivity: ends 1 May t+1",
    "september": "sensitivity: ends 1 September t",
}


def _obr_points(rows, keys):
    """Align decimal growth rates and convert to points (REGISTRATION.md, Data)."""
    values = {}
    for key, variable, value in rows:
        if (key, variable) in values:
            raise ValueError(f"Duplicate OBR forecast for {key}, {variable}")
        values[key, variable] = float(Decimal(value) * 100)
    matrix = np.array([[values.get((key, v), np.nan) for v in _VARIABLES] for key in keys])
    if not np.isfinite(matrix).all():
        raise ValueError("Incomplete OBR forecasts")
    return matrix


def obr_matrix():
    """Read the spring forecasts in cell order (REGISTRATION.md, Data, Information set)."""
    path = env.triple_lock_src().parent / "data/obr_forecast_errors.csv"
    # Project only the forecast and its identifiers. The upstream loader also
    # returns outturns, which must never enter through this file.
    columns = ("year_forecast_made", "forecast_vintage", "target_year",
               "horizon_years", "variable", "forecast")
    with path.open(encoding="utf-8", newline="") as source:
        header = next(csv.reader(source))
        rows = np.loadtxt(source, delimiter=",", quotechar='"', dtype=str,
                          usecols=[header.index(c) for c in columns], ndmin=2)

    forecasts = []
    for year, vintage, target, horizon, variable, value in rows:
        o, h = int(year), int(horizon)
        if o not in inputs.ORIGINS or not 1 <= h <= 4:
            continue
        expected = "June 2010 Budget forecast" if o == 2010 else f"March {o} EFO"
        if vintage != expected or int(target) != o + h:
            raise ValueError(f"Unexpected OBR forecast for {(o, h)}")
        forecasts.append(((o, h), variable, value))
    return _obr_points(forecasts, map(tuple, CELLS))


def obr_forward():
    """Take October 2026 EFO calendar years (REGISTRATION.md, Forward distributions)."""
    path = env.triple_lock_src().parent / "data/obr_central_forecast.csv"
    years = range(2027, 2031)
    with path.open(encoding="utf-8", newline="") as source:
        rows = [
            (int(r["period"]), r["variable"], r["value"])
            for r in csv.DictReader(source)
            if r["basis"] == "calendar_year" and int(r["period"]) in years
            and r["source"].startswith("OBR October 2026 EFO")
        ]
    return _obr_points(rows, years)


def _s2():
    """Use the selected edition's printed averages (REGISTRATION.md, Signals, S2)."""
    editions = inputs._index(inputs.DATA / "dates/selections.csv", lambda r: int(r["origin"]))
    averages = inputs._index(
        _COMPILED / "s2_hmt_averages.csv",
        lambda r: (r["edition"], r["variable"], int(r["year"])),
    )
    out = np.full((len(CELLS), 2), np.nan)
    for i, (o, h) in enumerate(CELLS):
        for k, variable in enumerate(_VARIABLES):
            key = editions[o]["s2_edition"], variable, o + h
            row = averages.get(key)
            if row and row["rule"] == "registered":
                out[i, k] = inputs._finite(row["value"], key)
    return out


def _s3(variant):
    """Subtract the wedge from the converted forward (REGISTRATION.md, Signals, S3)."""
    if variant not in _S3_FORWARD:
        raise ValueError(f"Unknown S3 variant {variant!r}")
    forwards = inputs._index(
        _COMPILED / "s3_forwards.csv",
        lambda r: (int(r["origin"]), int(r["h"]), r["variant"]),
    )
    wedges = inputs._index(_COMPILED / "s3_wedge.csv", lambda r: int(r["origin"]))
    out = np.full((len(CELLS), 2), np.nan)
    for i, (o, h) in enumerate(CELLS):
        if h < 2:
            continue
        row = forwards[o, h, _S3_FORWARD[variant]]
        if row["covered"] == "True":
            short_window = variant == "wedge_2011" and o >= 2012
            column = "sensitivity_wedge" if short_window else "registered_wedge"
            wedge = inputs._finite(wedges[o][column], o)
            out[i, 0] = inputs._finite(row["forward"], (o, h)) - wedge
    return out


def _s4():
    """Use Q3 CPI and the two-Q4 pay average (REGISTRATION.md, Signals, S4)."""
    out = np.full((len(CELLS), 2), np.nan)
    for k, (name, column) in enumerate((("s4_cpi.csv", "value"), ("s4_awe.csv", "average"))):
        rows = inputs._index(_COMPILED / name, lambda r: (int(r["origin"]), int(r["h"])))
        for i, (o, h) in enumerate(CELLS):
            row = rows.get((o, h))
            if h <= 2 and row and row[column]:
                out[i, k] = inputs._finite(row[column], (o, h))
    return out


def signal_matrix(name, variant=None):
    """Return cell forecasts with NaN for uncovered variables (REGISTRATION.md, Signals)."""
    if name == "S3":
        return _s3(variant)
    if name == "S2" and variant is None:
        return _s2()
    if name == "S4" and variant is None:
        return _s4()
    raise ValueError(f"Unknown signal or variant {(name, variant)}")
