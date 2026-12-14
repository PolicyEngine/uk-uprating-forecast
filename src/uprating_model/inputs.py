"""Statutory levels and bridge readings in points (REGISTRATION.md, Data)."""

import csv
import hashlib
import json
from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from uprating_data import ons
from uprating_model import env

DATA = Path(__file__).resolve().parents[2] / "data"
ORIGINS = range(2010, 2023)
STARTS = (1989, 1993, 1997, 2001)
VINTAGES = ("as_published", "latest")
ACTUAL_COLUMNS = ("determination_year", "cpi_september_12m", "awe_total_pay_may_jul_3m_yoy")
MONTHS = {
    ("D7G7", 0, 1): "January of t",
    ("D7G7", -1, 12): "December of t-1",
    ("KAC3", -1, 12): "October-December of t-1",
    ("KAC3", -1, 11): "September-November of t-1",
}
# Hashes of the four blobs in PolicyEngine/uk-triple-lock at 87bb389.
# B1's fit manifest omits these files.
STAND_IN_SHA256 = {
    "DTWM": "d70dc727474583a3e690a04cc71955407734756e6cc0881f176473c6cf6fdfee",
    "MGRQ": "a7bead7dd4b7def09f5e657cfa07ba3e618eb999e2650dc4ce86aacea30e19e5",
    "MGRZ": "400b6004f2c9190c1f3f9a37ce64c43922e1757c3abec39a992f08dc72d2d49d",
    "ROYK": "09114b8b4f682544bffa1531f04157eee89ce010194c05c1c950ac59e783c14f",
}


@cache
def _config(src):
    """Verify the pinned checkout once per run (REGISTRATION.md, Software and seeds)."""
    env.check_triple_lock()
    from triple_lock import config

    if config.REPO / "src" != src:
        raise AssertionError("triple_lock.config belongs to another checkout")
    return config


def _sha256(path):
    """Hash an input for provenance (REGISTRATION.md, Outputs)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _index(path, key):
    """Reject ambiguous observations (REGISTRATION.md, Data)."""
    rows = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            k = key(row)
            if k in rows:
                raise ValueError(f"Duplicate {k} in {path.name}")
            rows[k] = row
    return rows


def _finite(value, key):
    """Require a finite observation (REGISTRATION.md, Data)."""
    if value is None or value == "" or not np.isfinite(float(value)):
        raise ValueError(f"Missing value for {key}")
    return float(value)


class _Series:
    """One vintage and the observations actually read from it (REGISTRATION.md, Data)."""

    def __init__(self, vintage):
        if vintage not in VINTAGES:
            raise ValueError(f"Unknown vintage {vintage}")
        config = _config(env.triple_lock_src())
        self.vintage = vintage
        self.sources = {"input_sha256": {}, "observations": []}
        if vintage == "as_published":
            self.published = _index(
                self.track(DATA / "dates/vintage_needed.csv"),
                lambda r: (r["series"], int(r["year"]), int(r["month"])),
            )
        else:
            self.annual = _index(
                self.track(config.ACTUALS_CSV), lambda r: int(r["determination_year"])
            )
            self.monthly = {}
            for code, path in (("D7G7", config.CPI_CSV), ("KAC3", config.AWE_CSV)):
                version = ons.parse(self.track(path).read_text(encoding="utf-8"))
                if version.cdid != code:
                    raise ValueError(f"Expected {code} in {path.name}")
                self.monthly[code] = version
            self.sources["latest_release_dates"] = {
                code: v.released.isoformat() for code, v in self.monthly.items()
            }

    def track(self, path):
        """Keep each source's digest (REGISTRATION.md, Outputs)."""
        self.sources["input_sha256"][path.name] = _sha256(path)
        return path

    def read(self, code, year, month):
        """Take one value and its release metadata (REGISTRATION.md, Data)."""
        key = code, year, month
        if self.vintage == "as_published":
            row = self.published[key]
            value = row["value"]
            status, released, source = row["status"], row["release_date"] or None, row["source"]
        else:
            version = self.monthly[code]
            status, released = "latest", version.released.isoformat()
            # The annual file starts in 2010. Both raw series extend further back.
            if year >= 2010 and (code, month) in (("D7G7", 9), ("KAC3", 7)):
                column = ACTUAL_COLUMNS[1 if code == "D7G7" else 2]
                raw = self.annual[year][column]
                value = Decimal(raw) * 100 if raw else None
                source = "triple_lock_actual_inputs.csv"
            else:
                value = version.monthly[year, month]
                source = f"ONS {code}"
        value = _finite(value, key)
        self.sources["observations"].append({
            "series": code, "year": year, "month": month, "value": value,
            "status": status, "release_date": released, "source": source,
        })
        return value

    def stand_in_files(self):
        """Record the frozen national accounts inputs (REGISTRATION.md, Data)."""
        from triple_lock.history_data import SERIES

        dates = {}
        for code, (path, _) in SERIES.items():
            self.track(path)  # history also reads D7G7, whose CPI column we discard.
            if code != "D7G7":
                if self.sources["input_sha256"][path.name] != STAND_IN_SHA256[code]:
                    raise AssertionError(f"Stand-in input hash mismatch for {path.name}")
                with path.open(newline="", encoding="utf-8") as f:
                    raw = next(r[1] for r in csv.reader(f) if r[0] == "Release date")
                    dates[code] = datetime.strptime(raw, "%d-%m-%Y").date().isoformat()
        self.sources["stand_in_release_dates"] = dates

    def levels(self, first, last):
        """Parameterised statutory_history (REGISTRATION.md, Data).

        PolicyEngine/uk-triple-lock at 87bb389, src/triple_lock/v1_bands.py.
        """
        stand_in = {}
        if first < 2001:
            from triple_lock.history_data import history

            self.stand_in_files()
            years, annual = history(first_year=first, last_year=min(last, 2000))
            stand_in = dict(zip(years, 100 * annual[:, 1], strict=True))
        return np.array([
            [self.read("D7G7", y, 9),
             self.read("KAC3", y, 7) if y >= 2001 else _finite(stand_in[y], y)]
            for y in range(first, last + 1)
        ], dtype=np.float64).reshape(-1, 2)


def _months(origin, forward, series):
    """Resolve each selected calendar offset once (REGISTRATION.md, Data)."""
    if forward:
        if origin != 2026:
            raise ValueError("The forward origin is 2026")
        return ("D7G7", 0, 1), ("KAC3", -1, 12)
    if origin not in ORIGINS:
        raise ValueError(f"Unknown backtest origin {origin}")
    selected = _index(
        series.track(DATA / "dates/selections.csv"), lambda r: int(r["origin"])
    )[origin]
    info = _index(
        series.track(DATA / "dates/information_dates.csv"), lambda r: int(r["origin"])
    )[origin]
    if selected["information_date"] != info["information_date"]:
        raise ValueError(f"Inconsistent information date for {origin}")
    series.sources.update(
        information_date=selected["information_date"],
        information_source={"file": info["file"], "line": info["line"], "basis": info["basis"]},
    )
    offsets = []
    for code, field in (("D7G7", "z_cpi_month"), ("KAC3", "z_kac3_month")):
        year, month = map(int, selected[field].split()[0].split("-"))
        offsets.append((code, year - origin, month))
    return tuple(offsets)


def _survey(series, origin, start):
    """Use the first print of each wave (REGISTRATION.md, Models, Signals)."""
    waves = _index(series.track(DATA / "compiled/s5_agents.csv"), lambda r: int(r["year"]))
    cutoff = date.fromisoformat(series.sources["information_date"])
    values = []
    for year in range(start + 1, origin + 1):
        if year < 2007:
            values.append(np.nan)
            continue
        wave = waves[year]
        if date.fromisoformat(wave["published"]) > cutoff:
            raise ValueError(f"S5 wave {year} published after the information date")
        values.append(_finite(wave["value"], year))
        series.sources["observations"].append({
            "series": "S5", "year": year, "value": values[-1],
            "release_date": wave["published"], "source": wave["venue"],
        })
    return np.array(values[:-1]), values[-1]


def arm_data(origin, vintage, start=1993, forward=False, with_survey=False):
    """Build A0, A0M or S5 levels and readings (REGISTRATION.md, Data and Models)."""
    if forward and with_survey:
        raise ValueError("S5 has no forward fit")
    if start not in STARTS:
        raise ValueError(f"Unknown start year {start}")
    series = _Series(vintage)
    cpi, earnings = _months(origin, forward, series)
    last = origin if forward else origin - 1
    levels = series.levels(start, last)
    readings = []
    for year in range(start + 1, origin + 1):
        c = series.read(cpi[0], year + cpi[1], cpi[2])
        e = np.nan
        if year >= 2002:
            e = series.read(earnings[0], year + earnings[1], earnings[2])
        readings.append([c, e])
    series.sources["earnings_first_release_years"] = [
        row["year"] - earnings[1] for row in series.sources["observations"]
        if row["series"] == "KAC3" and row["month"] == earnings[2] and row["status"] == "first release"
    ]
    data = {
        "origin": origin, "start": start, "vintage": vintage,
        "years": np.arange(start, last + 1), "s": levels,
        "z": np.array(readings[:last - start]),
        "z_o": None if forward else np.array(readings[-1]),
        "z_months": {"cpi": MONTHS[cpi], "kac3": MONTHS[earnings]},
        "sources": series.sources,
    }
    if with_survey:
        data["zS"], data["zS_o"] = _survey(series, origin, start)
    return data


def _validate_b1_files(series):
    """Check the likelihood inputs against B1's fit (REGISTRATION.md, Checks before any fit)."""
    from triple_lock import config

    fit = series.track(config.DATA / "b1/fit.json")
    expected = json.loads(fit.read_text(encoding="utf-8"))["input_sha256"]
    for path in (config.CPI_CSV, config.AWE_CSV, config.ACTUALS_CSV, config.ERROR_CSV):
        if series.sources["input_sha256"][path.name] != expected[path.name]:
            raise AssertionError(f"B1 input hash mismatch for {path.name}")
    series.stand_in_files()


@contextmanager
def _actuals(series, prime, origin):
    """Give error_cells an explicit path, in decimals (REGISTRATION.md, Data)."""
    from triple_lock import config

    if not prime:
        yield config.ACTUALS_CSV
        return

    # Restrict the file itself to eligible targets before error_cells reads it.
    levels = series.levels(2011, origin - 1)
    with NamedTemporaryFile(mode="w", newline="", suffix=".csv", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(ACTUAL_COLUMNS)
        for year, (cpi, earnings) in enumerate(levels, start=2011):
            writer.writerow([year, Decimal(str(cpi)) / 100, Decimal(str(earnings)) / 100])
        f.flush()
        path = Path(f.name)
        series.sources["input_sha256"]["actuals_by_origin.csv"] = _sha256(path)
        yield path


def _b1_data(origin, vintage, *, prime, outturns_only=False, record=False):
    """Prepare B1's two blocks or record their inputs before subtraction (REGISTRATION.md, Models).

    PolicyEngine/uk-triple-lock at 87bb389, src/triple_lock/b1_bayes.py.
    """
    if origin not in ORIGINS and (prime or origin is not None):
        raise ValueError(f"Unknown backtest origin {origin}")
    if not prime and vintage != "latest":
        raise ValueError("B1 validation and A1 require the latest vintage")
    series = _Series(vintage)
    from triple_lock import b1_bayes as b1
    from triple_lock import config, ts_backtest

    error_csv = series.track(config.ERROR_CSV)
    if prime:
        last = min(2010, origin - 1)
        levels = series.levels(1989, last)
        transitions = {"year": np.arange(1990, last + 1), "cur": levels[1:], "lag": levels[:-1]}
    else:
        _validate_b1_files(series)
        last = b1.RECORD_LAST if outturns_only else b1.OUTTURN_LAST
        transitions = b1.outturn_transitions(first=b1.OUTTURN_FIRST, last=b1.RECORD_LAST)

    with _actuals(series, prime, origin) as path:
        if record:
            actuals = ts_backtest.statutory_outturns(path=path)
            end = 2026 if origin is None else origin - 1
            return {
                "year": transitions["year"].tolist(), "cur": transitions["cur"].tolist(),
                "lag": transitions["lag"].tolist(), "outturn_last": last,
                "error_record_outturns": {
                    str(y): [100 * x for x in actuals[y]]
                    for y in range(2011, end + 1) if not outturns_only
                },
                "sources": series.sources,
            }
        cells = b1.error_cells(error_csv=error_csv, actuals_csv=path)

    # With no eligible cells (2010 and 2011), error_cells returns shape (0,).
    for key in ("a", "lag"):
        cells[key] = cells[key].reshape(-1, 2)
    keep = None if origin is None else cells["target"] <= origin - 1
    return b1.likelihood_data(
        cells=cells, transitions=transitions, keep=keep, full_weight=False,
        outturn_first=b1.OUTTURN_FIRST, outturn_last=last,
        use_errors=not outturns_only, use_outturns=True,
    )


def b1_data_latest(*, origin=None, outturns_only=False):
    """B1 full fit, A1 chronological refit or S12 (REGISTRATION.md, Checks before any fit)."""
    if origin is not None and outturns_only:
        raise ValueError("S12 has no backtest origin")
    return _b1_data(origin, "latest", prime=False, outturns_only=outturns_only)


def a1prime_data(origin, vintage):
    """B1 refit with both blocks cut off at o-1 (REGISTRATION.md, Models, A1 and A1′)."""
    return _b1_data(origin, vintage, prime=True)


def _scoring_data(origin, vintage):
    """Read targets separately from fit histories (REGISTRATION.md, Data)."""
    if origin not in ORIGINS:
        raise ValueError(f"Unknown backtest origin {origin}")
    series = _Series(vintage)
    values = series.levels(origin + 1, origin + 4)
    targets = {str(y): row.tolist() for y, row in enumerate(values, origin + 1)}
    return targets, series.sources


def scoring_outturns(origin, vintage):
    """Measured targets o+1 to o+4, before any suspension (REGISTRATION.md, Data)."""
    return _scoring_data(origin, vintage)[0]


def _values(array):
    """Use JSON null for unobserved components (REGISTRATION.md, Outputs)."""
    if array is None:
        return None
    return np.where(np.isnan(array), None, array).tolist()


def input_record(origin, vintage, start=1993, forward=False, *, arm="A0M"):
    """Record observations and hashes, excluding forecast errors (REGISTRATION.md, Outputs).

    Use A0, A0M, S5, A1 or A1prime at an origin. For the full B1 and S12
    validation records pass origin=None and vintage="latest".
    """
    if arm in ("A0", "A0M", "S5"):
        data = arm_data(origin, vintage, start, forward, with_survey=arm == "S5")
        result = {k: _values(v) if isinstance(v, np.ndarray) else v for k, v in data.items()}
    elif arm in ("A1", "A1prime", "B1", "S12"):
        if forward or (origin is None) != (arm in ("B1", "S12")):
            raise ValueError(f"Invalid origin for {arm}")
        result = _b1_data(
            origin, vintage, prime=arm == "A1prime", outturns_only=arm == "S12", record=True
        )
    else:
        raise ValueError(f"Unknown arm {arm}")
    if not forward and origin is not None:
        result["scoring_outturns"], result["scoring_sources"] = _scoring_data(origin, vintage)
    return dict(result, arm=arm, origin=origin, vintage=vintage, forward=forward)
