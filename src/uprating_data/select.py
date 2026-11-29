"""Deterministic selection of each origin's information set, as REGISTRATION.md registers it.

Every rule below quotes the registration ("Information set at spring origin o" and the signals table):

- z(o): "the CPI 12-month rate for January of year o and KAC3 for the three months to December of
  year o-1, if ONS first published them on or before the information date ... Where either came out
  later, the arm uses the latest month public by then (December CPI, September-November KAC3, or
  earlier if needed)". The CPI part uses the CPI component's information date and the KAC3 part the
  labour-market component's, which equal the origin's information date unless the EFO's foreword says
  the OBR added that outturn later.
- S2: "the latest edition with medium-term tables (February, May, August or November ...) published on
  or before the origin's information date".
- S3: "the fitted implied inflation forward curve on the last business day of the month before the
  origin's information date" (we take the last curve date in the Bank's file within the calendar month
  before the month that contains the information date).
- S4: "from the Inflation Report or MPR published before the origin's information date" (strictly
  before).
- S5: "A wave enters at origin o only if published on or before the origin's information date; an
  origin with no year-o wave by then leaves S5's cell set".

All dates are datetime.date. Nothing here reads data values; it only picks releases by date.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence


@dataclass(frozen=True)
class Release:
    """One first release of one reference period. For KAC3, `period_end` is the last month of the
    three-month window (December 2009 for October-December 2009); for CPI it is the month itself."""
    series: str            # 'cpi' or 'kac3'
    period_end: dt.date    # first day of the reference month
    released: dt.date


def month(y: int, m: int) -> dt.date:
    return dt.date(y, m, 1)


def prev_month(d: dt.date) -> dt.date:
    return month(d.year - 1, 12) if d.month == 1 else month(d.year, d.month - 1)


def z_period(series: str, origin_year: int, info_date: dt.date,
             releases: Iterable[Release]) -> Optional[Release]:
    """The registered reading for `series` at origin year o: the target period (January o for CPI,
    three months to December o-1 for KAC3) if first released on or before `info_date`, else the
    latest period whose first release came out on or before `info_date`. Never a period after the
    target. Returns None if nothing qualifies."""
    target = month(origin_year, 1) if series == 'cpi' else month(origin_year - 1, 12)
    ok = [r for r in releases if r.series == series and r.released <= info_date and r.period_end <= target]
    if not ok:
        return None
    return max(ok, key=lambda r: r.period_end)


@dataclass(frozen=True)
class Edition:
    """A dated publication: an HM Treasury comparison edition, a Bank report, or an Agents' wave."""
    key: str
    published: dt.date
    has_medium_term: bool = True
    wave_year: Optional[int] = None


def s2_edition(info_date: dt.date, editions: Iterable[Edition]) -> Optional[Edition]:
    ok = [e for e in editions if e.has_medium_term and e.published <= info_date]
    return max(ok, key=lambda e: e.published) if ok else None


def s4_report(info_date: dt.date, reports: Iterable[Edition]) -> Optional[Edition]:
    ok = [e for e in reports if e.published < info_date]
    return max(ok, key=lambda e: e.published) if ok else None


def s5_wave(origin_year: int, info_date: dt.date, waves: Iterable[Edition]) -> Optional[Edition]:
    ok = [w for w in waves if w.wave_year == origin_year and w.published <= info_date]
    return min(ok, key=lambda w: w.published) if ok else None


def s3_curve_date(info_date: dt.date, curve_dates: Sequence[dt.date]) -> Optional[dt.date]:
    """Last date with a curve in the calendar month before the month containing `info_date`."""
    target = prev_month(month(info_date.year, info_date.month))
    ok = [d for d in curve_dates if d.year == target.year and d.month == target.month]
    return max(ok) if ok else None
