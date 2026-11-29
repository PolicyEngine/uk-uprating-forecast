import datetime as dt

import pytest
from hypothesis import given, strategies as st

from uprating_data.ons import Version, first_releases, latest_by, parse

CSV = '''"Title","AWE: Whole Economy Year on Year Three Month Average Growth (%): Seasonally
 Adjusted Total Pay Excluding Arrears"
"CDID","KAC3"
"Source dataset ID","LMS"
"PreUnit",""
"Unit","%"
"Release date","14-09-2016"
"Next release","19 October 2016"
"Important notes",
"2001","1.0"
"2001 Q1","2.0"
"2001 MAR","6.2"
"2016 JUL","2.3"
"2016 AUG",""
'''


def test_parse_reads_metadata_and_monthly_rows_only():
    v = parse(CSV)
    assert v.cdid == 'KAC3'
    assert v.released == dt.date(2016, 9, 14)
    assert v.monthly == {(2001, 3): 6.2, (2016, 7): 2.3}
    assert 'Seasonally Adjusted' in v.title


def test_parse_accepts_long_release_dates_and_bom():
    v = parse('﻿' + CSV.replace('"14-09-2016"', '"14 September 2016"'))
    assert v.released == dt.date(2016, 9, 14)


def test_parse_rejects_missing_release_date():
    with pytest.raises(ValueError):
        parse('"CDID","KAC3"\n"2016 JUL","2.3"\n')


def _v(d, data):
    return Version('KAC3', 't', d, data)


def test_first_release_is_earliest_and_same_day_correction_wins():
    a = _v(dt.date(2023, 9, 12), {(2023, 7): 8.5})
    b = _v(dt.date(2023, 9, 12), {(2023, 7): 8.1})  # same-day corrected file, later in archive order
    c = _v(dt.date(2023, 10, 24), {(2023, 7): 8.0, (2023, 8): 7.9})
    fr = first_releases([a, b, c])
    assert fr[(2023, 7)] == (dt.date(2023, 9, 12), 8.1)
    assert fr[(2023, 8)] == (dt.date(2023, 10, 24), 7.9)


def test_latest_by_is_inclusive():
    a, b = _v(dt.date(2016, 2, 17), {}), _v(dt.date(2016, 3, 16), {})
    assert latest_by([a, b], dt.date(2016, 3, 16)) is b
    assert latest_by([a, b], dt.date(2016, 3, 15)) is a
    assert latest_by([a, b], dt.date(2016, 2, 16)) is None


@given(st.lists(st.tuples(st.dates(dt.date(2010, 1, 1), dt.date(2026, 1, 1)),
                          st.dictionaries(st.tuples(st.integers(2000, 2026), st.integers(1, 12)),
                                          st.floats(-10, 20, allow_nan=False), max_size=6)),
                min_size=1, max_size=8))
def test_first_release_date_never_later_than_any_carrying_version(spec):
    vs = [_v(d, m) for d, m in spec]
    fr = first_releases(vs)
    for ym, (d, _) in fr.items():
        assert all(d <= v.released for v in vs if ym in v.monthly)
        assert any(v.released == d and ym in v.monthly for v in vs)
