#!/usr/bin/env python3
"""Compile the archived ONS series versions into release-dated tables.

Reads data/raw/ons-{kac3,d7g7,czbh}/<id>/<id>.csv (one CSV per archived version, as fetched with hashes in
data/provenance/fetch.jsonl) and writes:
  data/compiled/ons_versions.csv       series, version, release date (the CSV's own row), title, months
  data/compiled/ons_first_release.csv  series, year, month, first release date, version, value

It reads only the files' own contents. It compares nothing with any forecast.
Checks (fail loudly): every version parses; release dates never fall as the version number rises; each
version's release month matches the month its newest data month implies (after DATE_OVERRIDES, which
corrects four stale CSV dates with the evidence noted there); the newest month advances by at most one
per version except at the listed ARCHIVE_GAPS; each listed September and February labour-market version
carries the release date the ONS release calendar gives.
"""
import csv, datetime as dt, glob, json, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from uprating_data.ons import first_releases, parse  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..')
RAW = os.path.join(ROOT, 'data', 'raw')
OUT = os.path.join(ROOT, 'data', 'compiled')

# Versions read off ONS's KAC3 previous-versions page (data/raw/ons-modern), with the labour market
# release dates of the ONS calendar. A wrong mapping here fails the run rather than mislabels a vintage.
KAC3_EXPECT = {
    11: dt.date(2016, 9, 14), 23: dt.date(2017, 9, 13), 35: dt.date(2018, 9, 11), 47: dt.date(2019, 9, 10),
    59: dt.date(2020, 9, 15), 71: dt.date(2021, 9, 14), 83: dt.date(2022, 9, 13), 95: dt.date(2023, 9, 12),
    96: dt.date(2023, 9, 12),
    16: dt.date(2017, 2, 15), 28: dt.date(2018, 2, 21), 40: dt.date(2019, 2, 19), 52: dt.date(2020, 2, 18),
    64: dt.date(2021, 2, 23), 76: dt.date(2022, 2, 15),
}

# Versions whose CSV "Release date" row is stale. Each version's content fixes its release month (a labour
# market release adds one month of KAC3, newest month M published in month M+2; a CPI release adds one month,
# M published in M+1), and a second source gives the day:
# - KAC3 v3 and v4 are identical, value for value, to the LMS dataset's archived v3 and v4
#   (data/raw/ons-modern/lms-v3, lms-v4), whose archive page dates them as the 20 January and 17 February 2016
#   releases (superseded 17 February and 16 March 2016). The KAC3 archive and both CSVs carry the stale dates
#   16 December 2015 and 16 March 2016, from ONS's website migration.
# - D7G7 and CZBH v16 end in January 2017; the D7G7 archive page dates v15 as superseded 14 February 2017,
#   the January 2017 CPI release date.
DATE_OVERRIDES = {
    ('kac3', 3): dt.date(2016, 1, 20), ('kac3', 4): dt.date(2016, 2, 17),
    ('d7g7', 16): dt.date(2017, 2, 14), ('czbh', 16): dt.date(2017, 2, 14),
}
# Releases the archive lacks: the version after the gap adds two months (newest-month step of 2).
ARCHIVE_GAPS = {('kac3', 2): 'November 2015 release (newest September 2015)',
                ('kac3', 97): 'October 2023 release (newest August 2023)',
                ('d7g7', 2): 'November 2015 release (newest October 2015)',
                ('czbh', 2): 'November 2015 release (newest October 2015)'}
LAG = {'kac3': 2, 'd7g7': 1, 'czbh': 1}


def load(series):
    vs = []
    for path in glob.glob(os.path.join(RAW, f'ons-{series}', f'{series}-v*', '*.csv')):
        n = int(re.search(r'-v(\d+)', path).group(1))
        with open(path, encoding='utf-8-sig') as f:
            v = parse(f.read())
        if (series, n) in DATE_OVERRIDES:
            v.released = DATE_OVERRIDES[(series, n)]
        vs.append((n, v, os.path.relpath(path, ROOT)))
    return sorted(vs, key=lambda t: t[0])


def main():
    os.makedirs(OUT, exist_ok=True)
    problems, vrows, frows = [], [], []
    for series in ('kac3', 'd7g7', 'czbh'):
        vs = load(series)
        if not vs:
            problems.append(f'{series}: no versions on disk')
            continue
        nums = [n for n, _, _ in vs]
        missing = sorted(set(range(1, max(nums) + 1)) - set(nums))
        if missing:
            problems.append(f'{series}: versions missing on disk: {missing}')
        for (n0, v0, _), (n1, v1, _) in zip(vs, vs[1:]):
            if v1.released < v0.released:
                problems.append(f'{series}: v{n1} released {v1.released} before v{n0} {v0.released}')
        prev_new = None
        for n, v, path in vs:
            y, m = max(v.monthly)
            im = m + LAG[series]
            implied = (y + (im - 1) // 12, (im - 1) % 12 + 1)
            if (v.released.year, v.released.month) != implied:
                problems.append(f'{series} v{n}: dated {v.released} but its newest month {y}-{m:02d} implies {implied}')
            step = None if prev_new is None else (y * 12 + m) - (prev_new[0] * 12 + prev_new[1])
            if step not in (None, 0, 1) and (series, n) not in ARCHIVE_GAPS:
                problems.append(f'{series} v{n}: newest month moves {step} months; an unlisted archive gap')
            prev_new = (y, m)
            if v.cdid.lower() != series:
                problems.append(f'{path}: CDID {v.cdid}')
            if series == 'kac3' and n in KAC3_EXPECT and v.released != KAC3_EXPECT[n]:
                problems.append(f'kac3 v{n}: CSV release date {v.released}, calendar {KAC3_EXPECT[n]}')
            note = 'date corrected from the stale CSV row' if (series, n) in DATE_OVERRIDES else ''
            if (series, n) in ARCHIVE_GAPS:
                note = (note + '; ' if note else '') + 'archive lacks the ' + ARCHIVE_GAPS[(series, n)]
            vrows.append([series.upper(), n, v.released.isoformat(), v.title, len(v.monthly), path, note])
        order = [v for _, v, _ in vs]
        vnum = {id(v): n for n, v, _ in vs}
        fr = first_releases(order)
        # Recover which version first carried each month (latest same-day version wins, as first_releases does).
        for (y, m), (d, x, status) in sorted(fr.items()):
            n = max(vnum[id(v)] for v in order if v.released == d and (y, m) in v.monthly)
            frows.append([series.upper(), y, m, d.isoformat(), n, x, status])
    with open(os.path.join(OUT, 'ons_versions.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['series', 'version', 'release_date', 'title', 'monthly_values', 'file', 'note'])
        w.writerows(vrows)
    with open(os.path.join(OUT, 'ons_first_release.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["series", "year", "month", "earliest_archived_date", "version", "value", "status"])
        w.writerows(frows)
    print(json.dumps({'versions': len(vrows), 'first_release_rows': len(frows), 'problems': problems}, indent=1))
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
