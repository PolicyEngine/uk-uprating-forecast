"""Vintage boundaries and unit gates (REGISTRATION.md, Data and Checks before any fit)."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from uprating_model import inputs
from uprating_model.gates import inputs as gates

VINTAGES = ("as_published", "latest")


@pytest.fixture(autouse=True)
def no_real_errors(triple_lock, monkeypatch):
    """Keep forecast subtraction out of input checks (REGISTRATION.md, Data)."""
    from triple_lock import b1_bayes

    def forbidden(**kwargs):
        pytest.fail("Input checks must stop before forecast subtraction")

    monkeypatch.setattr(b1_bayes, "error_cells", forbidden)


@pytest.fixture
def synthetic_cells(no_real_errors, monkeypatch):
    """Spy on B1's actuals path and supply synthetic cells (REGISTRATION.md, Data)."""
    from triple_lock import b1_bayes, config, ts_backtest

    observed = {}

    def cells(*, error_csv, actuals_csv):
        assert error_csv == config.ERROR_CSV
        actuals = ts_backtest.statutory_outturns(path=actuals_csv)
        observed.update(path=actuals_csv, actuals=actuals)
        # Reproduce the spring cell structure using only dates and horizons.
        with error_csv.open(newline="") as f:
            targets = [
                int(r["target_year"]) for r in csv.DictReader(f)
                if r["forecast_vintage"].startswith(("March ", "June 2010 "))
                and r["variable"] == "cpi" and 1 <= int(r["horizon_years"]) <= 4
                and int(r["target_year"]) in actuals
            ]
        shape = (len(targets), 2) if targets else (0,)
        return {"target": np.array(targets, dtype=int), "a": np.zeros(shape), "lag": np.zeros(shape)}

    monkeypatch.setattr(b1_bayes, "error_cells", cells)
    return observed


@pytest.mark.parametrize("vintage", VINTAGES)
@pytest.mark.parametrize("origin,length", [(2010, 17), (2022, 29)])
def test_bridge(origin, length, vintage):
    d = inputs.arm_data(origin, vintage)
    assert d["years"].dtype.kind == "i"
    np.testing.assert_array_equal(d["years"], np.arange(1993, origin))
    assert d["s"].shape == (length, 2)
    assert d["z"].shape == (length - 1, 2)
    assert d["z_o"].shape == (2,)
    assert all(d[key].dtype == np.float64 for key in ("s", "z", "z_o"))
    assert np.isfinite(d["s"]).all() and np.isfinite(d["z_o"]).all()
    assert np.isfinite(d["z"][:, 0]).all()
    np.testing.assert_array_equal(np.isnan(d["z"][:, 1]), d["years"][1:] < 2002)
    assert d["z_months"] == {"cpi": "January of t", "kac3": "October-December of t-1"}
    assert "zS" not in d and "zS_o" not in d
    expected = list(range(2010, origin + 1)) if vintage == "as_published" else []
    assert d["sources"]["earnings_first_release_years"] == expected
    assert d["s"][0, 0] == (3.0 if vintage == "as_published" else 3.1)
    assert d["z"][1996 - 1994, 0] == (2.7 if vintage == "as_published" else 2.6)
    if origin == 2022:
        assert d["s"][-1, 1] == (8.3 if vintage == "as_published" else 8.4)


@pytest.mark.parametrize("vintage", VINTAGES)
@pytest.mark.parametrize("start", [1989, 1993, 1997, 2001])
def test_forward_and_stand_in(vintage, start):
    from triple_lock.history_data import history

    d = inputs.arm_data(2026, vintage, start=start, forward=True)
    np.testing.assert_array_equal(d["years"], np.arange(start, 2027))
    assert d["z"].shape == (2026 - start, 2) and d["z_o"] is None
    np.testing.assert_array_equal(d["s"][-1], [3.5, 3.9])
    assert d["z"][-1, 0] == 3.0
    if start < 2001:
        _, stand_in = history(first_year=start, last_year=2000)
        np.testing.assert_array_equal(d["s"][:2001 - start, 1], 100 * stand_in[:, 1])
        assert set(d["sources"]["stand_in_release_dates"]) == {"DTWM", "ROYK", "MGRZ", "MGRQ"}
    else:
        assert "stand_in_release_dates" not in d["sources"]


@pytest.mark.parametrize("vintage", VINTAGES)
@pytest.mark.parametrize("origin,month", [(2020, 12), (2021, 11)])
def test_substitute_months_in_every_year(origin, month, vintage):
    d = inputs.arm_data(origin, vintage, start=1989)
    assert d["z_months"]["cpi"] == "December of t-1"
    assert d["z_months"]["kac3"] == (
        "October-December of t-1" if month == 12 else "September-November of t-1"
    )
    reference = gates._references()[0][vintage]
    for year, (cpi, pay) in enumerate(np.vstack((d["z"], d["z_o"])), start=1990):
        assert cpi == reference["D7G7", year - 1, 12]
        if year < 2002:
            assert np.isnan(pay)
        else:
            assert pay == reference["KAC3", year - 1, month]


@pytest.mark.parametrize("vintage", VINTAGES)
def test_first_printed_survey(vintage):
    d = inputs.arm_data(2010, vintage, with_survey=True)
    assert d["zS"].dtype == np.float64
    np.testing.assert_array_equal(np.isnan(d["zS"]), d["years"][1:] < 2007)
    assert d["zS"][2008 - 1994] == 3.3
    assert d["zS_o"] == 1.3
    with pytest.raises(ValueError, match="S5"):
        inputs.arm_data(2026, vintage, forward=True, with_survey=True)


def test_late_wave(monkeypatch):
    index = inputs._index

    def late(path, key):
        rows = index(path, key)
        if path.name == "s5_agents.csv":
            rows[2010]["published"] = "2010-06-15"
        return rows

    monkeypatch.setattr(inputs, "_index", late)
    with pytest.raises(ValueError, match="information date"):
        inputs.arm_data(2010, "latest", with_survey=True)


@pytest.mark.parametrize("vintage", VINTAGES)
def test_no_cross_vintage_fallback(vintage, monkeypatch):
    index = inputs._index

    def incomplete(path, key):
        rows = index(path, key)
        if path.name == "vintage_needed.csv":
            rows["D7G7", 1996, 1]["value"] = ""
        if path.name == "triple_lock_actual_inputs.csv":
            rows[2010]["awe_total_pay_may_jul_3m_yoy"] = "NaN"
        return rows

    monkeypatch.setattr(inputs, "_index", incomplete)
    with pytest.raises(ValueError, match="Missing value"):
        inputs.arm_data(2022, vintage)


@pytest.mark.parametrize("args", [(2009, "latest"), (2023, "latest"), (2014, "other"),
                                  (2011, "latest", 1992), (2022, "latest", 1993, True)])
def test_invalid_request(args):
    with pytest.raises(ValueError):
        inputs.arm_data(*args)


def test_provenance():
    rec = inputs.input_record(2022, "as_published", arm="S5")
    json.dumps(rec, allow_nan=False)
    assert rec["z"][0][1] is None and rec["zS"][0] is None
    assert rec["sources"]["information_date"] == "2022-02-25"
    assert rec["sources"]["information_source"]["file"]
    assert rec["sources"]["input_sha256"]["s5_agents.csv"] == inputs._sha256(
        inputs.DATA / "compiled/s5_agents.csv"
    )
    assert rec["scoring_outturns"]["2026"] == [3.5, 3.9]
    assert any(r["release_date"] == "2026-09-15" for r in rec["scoring_sources"]["observations"])
    assert "scoring_outturns" not in inputs.input_record(2026, "latest", forward=True)


@pytest.mark.parametrize("origin,n", [(2010, 0), (2011, 0), (2012, 1), (2013, 3), (2022, 38)])
@pytest.mark.parametrize("vintage", VINTAGES)
def test_a1prime_cutoffs_and_actuals(synthetic_cells, origin, n, vintage):
    d = inputs.a1prime_data(origin, vintage)
    assert d["a"].shape == d["a_lag"].shape == (n, 2)
    assert len(d["w_f"]) == n and np.all(d["w_f"] > 0)
    assert d["w_f"].sum() == pytest.approx(max(0, origin - 2011))
    history = inputs.arm_data(origin, vintage, start=1989)["s"][:22]
    np.testing.assert_array_equal(d["s"], history[1:])
    np.testing.assert_array_equal(d["s_lag"], history[:-1])
    assert np.all(d["w_o"] == 1)
    assert not Path(synthetic_cells["path"]).exists()
    actuals = synthetic_cells["actuals"]
    assert sorted(actuals) == list(range(2011, origin))
    ref = gates._references()[0][vintage]
    for year, pair in actuals.items():
        np.testing.assert_allclose(np.array(pair) * 100, [ref["D7G7", year, 9], ref["KAC3", year, 7]])
    rec = inputs.input_record(origin, vintage, arm="A1prime")
    assert set(rec["error_record_outturns"]) == {str(y) for y in actuals}
    assert "a" not in rec and "a_lag" not in rec
    json.dumps(rec, allow_nan=False)


def test_b1_validation_and_refits(synthetic_cells):
    from triple_lock import config

    data = inputs.b1_data_latest()
    assert synthetic_cells["path"] == config.ACTUALS_CSV
    assert set(data) == {"a", "a_lag", "w_f", "s", "s_lag", "w_o"}
    assert all(v.dtype == np.float64 for v in data.values())
    assert data["a"].shape == (55, 2)
    assert data["s"].shape == (36, 2)
    assert np.count_nonzero(data["w_o"]) == 21
    s12 = inputs.b1_data_latest(outturns_only=True)
    assert np.all(s12["w_f"] == 0) and np.all(s12["w_o"] == 1)
    for origin, count in ((2010, 0), (2022, 38)):
        refit = inputs.b1_data_latest(origin=origin)
        assert np.count_nonzero(refit["w_f"]) == count
        np.testing.assert_array_equal(refit["w_o"], data["w_o"])
    for arm in ("B1", "S12"):
        rec = inputs.input_record(None, "latest", arm=arm)
        hashes = rec["sources"]["input_sha256"]
        assert set(inputs.STAND_IN_SHA256.values()) <= set(hashes.values())
        assert rec["sources"]["latest_release_dates"]["KAC3"] == "2026-10-20"
        json.dumps(rec, allow_nan=False)


@pytest.mark.parametrize("name", ["triple_lock_actual_inputs.csv", "obr_forecast_errors.csv",
                                  "ons_mgrz_employment_16plus.csv"])
def test_b1_hash_mismatch(monkeypatch, name):
    sha = inputs._sha256
    monkeypatch.setattr(inputs, "_sha256", lambda path: "0" * 64 if path.name == name else sha(path))
    with pytest.raises(AssertionError, match=name):
        inputs.b1_data_latest()


def test_gate7():
    result = gates.gate7()
    assert result["gate"] == 7 and result["passed"]
    assert result["predicted"] == result["realised"] == result["hand_count"] / 4 == 0.5
    json.dumps(result, allow_nan=False)


def test_gate8():
    result = gates.gate8()
    assert result["gate"] == 8 and result["passed"]
    assert {(r["origin"], r["vintage"]) for r in result["details"]} == {
        (o, v) for o in (*range(2010, 2023), 2026) for v in VINTAGES
    }
    overlap = result["latest_annual_vs_monthly"]
    assert overlap["passed"] and overlap["years"] == list(range(2010, 2027))
    assert overlap["checked"] == {"annual.cpi": 17, "annual.earnings": 17}
    json.dumps(result, allow_nan=False)


def test_gate8_detects_wrong_vintage_and_survey(monkeypatch):
    original = inputs.arm_data

    def altered(*args, **kwargs):
        d = original(*args, **kwargs)
        if d["origin"] == 2010 and d["vintage"] == "as_published" and d["start"] == 1993:
            d["s"][0, 0] = 3.1
            if "zS" in d:
                d["zS"][2008 - 1994] = 3.5
        return d

    monkeypatch.setattr(inputs, "arm_data", altered)
    result = gates.gate8()
    assert not result["passed"]
    failed = [r for r in result["details"] if not r["passed"]]
    assert len(failed) == 1
    assert {f["year"] for f in failed[0]["failures"]} == {1993, 2008}
