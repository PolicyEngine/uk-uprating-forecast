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
    z = _v(dt.date(2023, 8, 15), {(2023, 6): 8.2})
    a = _v(dt.date(2023, 9, 12), {(2023, 6): 8.2, (2023, 7): 8.5})
    b = _v(dt.date(2023, 9, 12), {(2023, 6): 8.2, (2023, 7): 8.1})  # same-day corrected file
    c = _v(dt.date(2023, 10, 24), {(2023, 7): 8.0, (2023, 8): 7.9})
    fr = first_releases([z, a, b, c])
    assert fr[(2023, 7)] == (dt.date(2023, 9, 12), 8.1, 'first release')
    assert fr[(2023, 8)] == (dt.date(2023, 10, 24), 7.9, 'first release')


def test_oldest_version_history_is_not_a_documented_first_release():
    v1 = _v(dt.date(2015, 10, 14), {(2015, 6): 2.9, (2015, 7): 3.0, (2015, 8): 2.9})
    v2 = _v(dt.date(2015, 11, 11), {(2015, 7): 3.0, (2015, 8): 2.9, (2015, 9): 3.0})
    fr = first_releases([v1, v2])
    assert fr[(2015, 7)][2] == 'earliest archived vintage'
    assert fr[(2015, 8)][2] == 'earliest archived vintage'  # newest of v1, but nothing archived before it
    assert fr[(2015, 9)] == (dt.date(2015, 11, 11), 3.0, 'first release')


def test_archive_gap_months_are_flagged():
    # The archive lacks the January and February 2016 releases (newest months Nov and Dec 2015).
    nov = _v(dt.date(2015, 11, 11), {(2015, 8): 2.9, (2015, 9): 3.0})
    dec = _v(dt.date(2015, 12, 16), {(2015, 9): 3.0, (2015, 10): 2.4})
    mar = _v(dt.date(2016, 3, 16), {(2015, 10): 2.4, (2015, 11): 2.0, (2015, 12): 1.9, (2016, 1): 2.1})
    fr = first_releases([nov, dec, mar])
    assert fr[(2015, 11)][2] == 'earliest archived vintage'
    assert fr[(2015, 12)][2] == 'earliest archived vintage'
    assert fr[(2016, 1)][2] == 'earliest archived vintage'  # its predecessor was never archived earlier
    assert fr[(2015, 10)] == (dt.date(2015, 12, 16), 2.4, 'first release')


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
    for ym, (d, _, status) in fr.items():
        assert all(d <= v.released for v in vs if ym in v.monthly)
        assert any(v.released == d and ym in v.monthly for v in vs)
        if status == 'first release':  # documented: newest month of its version, predecessor archived earlier
            assert any(v.released == d and ym in v.monthly and ym == max(v.monthly) for v in vs)
            pm = (ym[0] - 1, 12) if ym[1] == 1 else (ym[0], ym[1] - 1)
            assert any(v.released < d and pm in v.monthly for v in vs)
