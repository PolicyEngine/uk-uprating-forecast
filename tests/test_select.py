import datetime as dt

from hypothesis import given, strategies as st

from uprating_data.select import (Edition, Release, month, s2_edition, s3_curve_date, s4_report,
                                  s5_wave, z_period)

D = dt.date


def test_z_takes_target_when_published_in_time():
    rel = [Release('cpi', month(2016, 1), D(2016, 2, 16)), Release('cpi', month(2015, 12), D(2016, 1, 19))]
    assert z_period('cpi', 2016, D(2016, 2, 16), rel).period_end == month(2016, 1)   # same day counts


def test_z_substitutes_latest_public_month():
    rel = [Release('kac3', month(2015, 12), D(2016, 2, 17)), Release('kac3', month(2015, 11), D(2016, 1, 20))]
    assert z_period('kac3', 2016, D(2016, 2, 16), rel).period_end == month(2015, 11)


def test_z_never_after_target():
    rel = [Release('cpi', month(2016, 2), D(2016, 2, 1))]  # impossible in reality; the rule still refuses it
    assert z_period('cpi', 2016, D(2016, 3, 1), rel) is None


def test_s4_strictly_before_and_s2_on_or_before():
    eds = [Edition('a', D(2016, 2, 4)), Edition('b', D(2016, 3, 16))]
    assert s4_report(D(2016, 3, 16), eds).key == 'a'
    assert s2_edition(D(2016, 3, 16), eds).key == 'b'


def test_s2_skips_editions_without_medium_term_tables():
    eds = [Edition('nov', D(2019, 11, 20), has_medium_term=False), Edition('aug', D(2019, 8, 21))]
    assert s2_edition(D(2020, 1, 1), eds).key == 'aug'


def test_s3_month_before():
    days = [D(2016, 1, 28), D(2016, 1, 29), D(2016, 2, 29)]
    assert s3_curve_date(D(2016, 2, 25), days) == D(2016, 1, 29)
    assert s3_curve_date(D(2016, 1, 5), [D(2015, 12, 31)]) == D(2015, 12, 31)


def test_s5_needs_year_o_wave_in_time():
    waves = [Edition('w16', D(2016, 2, 10), wave_year=2016), Edition('w15', D(2015, 2, 11), wave_year=2015)]
    assert s5_wave(2016, D(2016, 3, 1), waves).key == 'w16'
    assert s5_wave(2016, D(2016, 2, 1), waves) is None


dates = st.dates(min_value=D(2009, 1, 1), max_value=D(2023, 12, 31))


@given(st.lists(st.tuples(st.integers(2008, 2023), st.integers(1, 12), dates), max_size=40), dates,
       st.integers(2010, 2022))
def test_z_invariants(raw, info, o):
    rel = [Release('kac3', month(y, m), r) for y, m, r in raw]
    got = z_period('kac3', o, info, rel)
    elig = [r for r in rel if r.released <= info and r.period_end <= month(o - 1, 12)]
    if got is None:
        assert not elig
    else:
        assert got.released <= info and got.period_end <= month(o - 1, 12)
        assert all(r.period_end <= got.period_end for r in elig)   # the latest public period


@given(st.lists(dates, max_size=30), dates)
def test_s3_invariants(days, info):
    got = s3_curve_date(info, days)
    if got is not None:
        assert got < info.replace(day=1) and got in days
        assert (info.replace(day=1) - got).days <= 31


@given(st.lists(dates, max_size=20), dates)
def test_s4_never_on_or_after(pubs, info):
    got = s4_report(info, [Edition(str(i), p) for i, p in enumerate(pubs)])
    assert got is None or got.published < info
