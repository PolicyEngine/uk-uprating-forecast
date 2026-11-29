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


def first_releases(versions: list[Version]) -> dict:
    """(year, month) -> (release date, value) for the earliest version carrying each month.

    Versions sharing a release date (a same-day correction) resolve to the later one in list order, so the
    caller passes versions in archive order and the corrected same-day file wins."""
    out = {}
    for v in sorted(versions, key=lambda v: v.released):
        for ym, x in v.monthly.items():
            if ym not in out or out[ym][0] == v.released:
                out[ym] = (v.released, x)
    return out


def latest_by(versions: list[Version], cutoff: dt.date):
    """The most recent version released on or before cutoff, or None."""
    ok = [v for v in versions if v.released <= cutoff]
    return max(ok, key=lambda v: v.released) if ok else None
