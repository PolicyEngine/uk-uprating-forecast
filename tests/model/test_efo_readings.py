"""Publication cutoffs and vintage checks (REGISTRATION.md, Data and Sensitivities)."""

import csv
import hashlib
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from scripts import build_efo_dates
from uprating_model import efo_readings, env, inputs

ROOT = Path(__file__).resolve().parents[2]
COMPILED = ROOT / "data/compiled"
DATES = ROOT / "data/dates"
TABLE = DATES / "efo_publication_dates.csv"


def _rows(path):
    """Read reference tables outside the loader (REGISTRATION.md, Data)."""
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _published():
    """Use archived CPI and the earliest eligible pay releases (REGISTRATION.md, Data)."""
    values = {}
    for r in _rows(COMPILED / "ons_first_release.csv"):
        if r["series"] == "D7G7" or r["status"] == "first release":
            values[r["series"], int(r["year"]), int(r["month"])] = float(r["value"])
    for name in ("kac3_pre2010_earliest.csv", "ons_early_releases.csv"):
        for r in _rows(COMPILED / name):
            values["KAC3", int(r["year"]), int(r["month"])] = float(r["value"])
    return values


def _latest():
    """Look up the October 2026 monthly ONS observations (REGISTRATION.md, Data)."""
    raw = env.triple_lock_src().parent / "data/raw"
    values = {}
    for series, month, suffix, name in (
        ("D7G7", 1, " JAN", "ons_d7g7_cpi_annual_rate.csv"),
        ("KAC3", 12, " DEC", "ons_kac3_awe_total_pay_3m_yoy.csv"),
    ):
        with (raw / name).open(newline="", encoding="utf-8") as file:
            for label, value in csv.reader(file):
                if label.endswith(suffix):
                    values[series, int(label[:4]), month] = float(value)
    return values


@pytest.mark.parametrize("origin", [2020, 2021])
@pytest.mark.parametrize("vintage", ["as_published", "latest"])
@pytest.mark.parametrize("survey", [False, True])
def test_publication_history(triple_lock, origin, vintage, survey):
    data = efo_readings.arm_data(origin, vintage, with_survey=survey)
    base = inputs.arm_data(origin, vintage, with_survey=survey)
    assert data.keys() == base.keys()
    for key in data.keys() - {"z", "z_o", "z_months", "sources"}:
        np.testing.assert_equal(data[key], base[key])
    assert data["z_months"] == {"cpi": "January of t", "kac3": "October-December of t-1"}
    assert data["z"].shape == (origin - 1994, 2)
    assert data["z_o"].shape == (2,)
    values = _published() if vintage == "as_published" else _latest()
    expected = []
    for year, (cpi, pay) in enumerate(np.vstack((data["z"], data["z_o"])), 1994):
        assert cpi == values["D7G7", year, 1]
        expected.append(("D7G7", year, 1, cpi))
        if year < 2002:
            assert np.isnan(pay)
        else:
            assert pay == values["KAC3", year - 1, 12]
            expected.append(("KAC3", year - 1, 12, pay))

    sources = data["sources"]
    assert sources.keys() == base["sources"].keys()
    assert sources["input_sha256"] == {
        **base["sources"]["input_sha256"],
        TABLE.name: hashlib.sha256(TABLE.read_bytes()).hexdigest(),
    }
    info = next(r for r in _rows(TABLE) if int(r["origin"]) == origin)
    assert sources["information_date"] == info["efo_published"]
    assert sources["information_source"]["source_url"] == info["source_url"]
    first = list(range(2010, origin + 1)) if vintage == "as_published" else []
    assert sources["earnings_first_release_years"] == first
    assert [
        (r["series"], r["year"], r["month"], r["value"]) for r in sources["observations"]
        if r.get("month") in (1, 11, 12)
    ] == expected
    assert [r for r in sources["observations"] if r.get("month") not in (1, 11, 12)] == [
        r for r in base["sources"]["observations"] if r.get("month") not in (1, 11, 12)
    ]


@pytest.mark.parametrize("vintage", ["as_published", "latest"])
@pytest.mark.parametrize("survey", [False, True])
def test_other_origins_unchanged(triple_lock, vintage, survey):
    for origin in (*range(2010, 2020), 2022):
        np.testing.assert_equal(
            efo_readings.arm_data(origin, vintage, with_survey=survey),
            inputs.arm_data(origin, vintage, with_survey=survey),
        )


def test_publication_dates(tmp_path):
    rebuilt = tmp_path / TABLE.name
    build_efo_dates.main(rebuilt)
    assert rebuilt.read_bytes() == TABLE.read_bytes()
    rows = _rows(rebuilt)
    assert [int(r["origin"]) for r in rows] == list(range(2010, 2023))
    releases = {
        (r["series"], int(r["year"]), int(r["month"]), r["earliest_archived_date"])
        for r in _rows(COMPILED / "ons_first_release.csv") if r["status"] == "first release"
    }
    for table in ("ons_early_releases.csv", "ons_early_cpi_dates.csv"):
        releases.update(
            (r["series"], int(r["year"]), int(r["month"]), r["release_date"])
            for r in _rows(COMPILED / table) if r.get("status", "first release") == "first release"
        )
    for row, selected in zip(rows, _rows(DATES / "selections.csv"), strict=True):
        assert row["origin"] == selected["origin"]
        origin = int(row["origin"])
        for field, series in (("z_cpi", "D7G7"), ("z_kac3", "KAC3")):
            label = row[field + "_month"]
            assert label == selected[field + "_month"]
            year, month = map(int, label.split()[0].split("-"))
            assert (series, year, month, row[field + "_first_release"]) in releases
        assert ("D7G7", origin, 1, row["jan_cpi_first_release"]) in releases
        assert ("KAC3", origin - 1, 12, row["octdec_kac3_first_release"]) in releases
        published = date.fromisoformat(row["efo_published"])
        jan = date.fromisoformat(row["jan_cpi_first_release"])
        dec = date.fromisoformat(row["octdec_kac3_first_release"])
        assert jan <= published
        assert dec <= published
        assert row["both_public_at_efo"] == "True"


def test_release_day_is_inclusive(tmp_path, monkeypatch):
    publications = build_efo_dates.PUBLICATIONS
    target = tmp_path / TABLE.name
    # CPI was the later release in 2020 and earnings in 2021.
    for origin, day in [(2020, 19), (2021, 23)]:
        for cutoff, flag in [(day - 1, "False"), (day, "True")]:
            page = publications[origin][1]
            monkeypatch.setitem(publications, origin, (f"{origin}-02-{cutoff}", page))
            build_efo_dates.main(target)
            row = next(r for r in _rows(target) if int(r["origin"]) == origin)
            assert row["both_public_at_efo"] == flag


def test_missing_release_is_never_inferred(tmp_path, monkeypatch):
    releases = build_efo_dates._first_releases()
    del releases["D7G7", "2020-01"]
    monkeypatch.setattr(build_efo_dates, "_first_releases", lambda: releases)
    target = tmp_path / TABLE.name
    build_efo_dates.main(target)
    row = next(r for r in _rows(target) if r["origin"] == "2020")
    assert row["jan_cpi_first_release"] == row["both_public_at_efo"] == "not documented"
    assert row["z_cpi_first_release"] == "2020-01-15"
