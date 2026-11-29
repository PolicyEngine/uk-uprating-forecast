"""Parse ONS time-series CSVs (the /generator?format=csv download) and compile release vintages.

Each archived version of a series is one CSV: eight metadata rows (Title, CDID, Source dataset ID, PreUnit,
Unit, Release date, Next release, Important notes) and then data rows keyed "YYYY", "YYYY Qn" or
"YYYY MON". The CSV's own "Release date" row dates the version. This module reads monthly rows only,
because the registration's inputs (September CPI 12-month rate, KAC3 three-month average growth, January
CPI and October-December KAC3 readings) are all monthly.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
from dataclasses import dataclass, field

MONTHS = {m: i for i, m in enumerate(
    ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC'], start=1)}


@dataclass
class Version:
    cdid: str
    title: str
    released: dt.date
    monthly: dict = field(default_factory=dict)  # (year, month) -> float


def _date(s: str) -> dt.date:
    s = s.strip()
    for fmt in ('%d-%m-%Y', '%d %B %Y', '%Y-%m-%d'):
        try:
            return dt.datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    raise ValueError(f'unrecognised release date {s!r}')


def parse(text: str) -> Version:
    rows = list(csv.reader(io.StringIO(text.lstrip('﻿'))))
    meta, data = {}, {}
    for r in rows:
        if not r:
            continue
        key = r[0].strip()
        val = r[1].strip() if len(r) > 1 else ''
        parts = key.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1] in MONTHS:
            if val == '':
                continue
            data[(int(parts[0]), MONTHS[parts[1]])] = float(val)
        elif not key[:4].isdigit():
            meta[key] = val
    for k in ('CDID', 'Release date'):
        if k not in meta:
            raise ValueError(f'missing {k} row')
    return Version(cdid=meta['CDID'], title=' '.join(meta.get('Title', '').split()),
                   released=_date(meta['Release date']), monthly=data)


def _prev(ym):
    y, m = ym
    return (y - 1, 12) if m == 1 else (y, m - 1)


def first_releases(versions: list[Version]) -> dict:
    """(year, month) -> (date, value, status) for the earliest archived version carrying each month.

    status is 'first release' only when the archive documents it: the month is the newest month of the
    version that first carries it, and the month before it already appears in an earlier version (so no
    release is missing between them). Every other month gets 'earliest archived vintage': its first release
    may sit in a release the archive lacks (the oldest version's history, or a gap such as the January and
    February 2016 labour market releases), and the caller must splice it from another source or list it as
    missing. Versions sharing a release date (a same-day correction) resolve to the later one in list order.
    """
    out, seen = {}, set()
    by_date = sorted(versions, key=lambda v: v.released)
    for i, v in enumerate(by_date):
        newest = max(v.monthly) if v.monthly else None
        earlier = seen
        for ym, x in v.monthly.items():
            if ym in out and out[ym][0] != v.released:
                continue
            documented = ym == newest and _prev(ym) in earlier
            out[ym] = (v.released, x, 'first release' if documented else 'earliest archived vintage')
        if i + 1 == len(by_date) or by_date[i + 1].released != v.released:
            seen = seen | set(out)
    return out


def latest_by(versions: list[Version], cutoff: dt.date):
    """The most recent version released on or before cutoff, or None."""
    ok = [v for v in versions if v.released <= cutoff]
    return max(ok, key=lambda v: v.released) if ok else None
