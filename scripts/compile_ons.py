#!/usr/bin/env python3
"""Compile the archived ONS series versions into release-dated tables.

Reads data/raw/ons-{kac3,d7g7,czbh}/<id>/<id>.csv (one CSV per archived version, as fetched with hashes in
data/provenance/fetch.jsonl) and writes:
  data/compiled/ons_versions.csv       series, version, release date (the CSV's own row), title, months
  data/compiled/ons_first_release.csv  series, year, month, first release date, version, value

It reads only the files' own contents. It compares nothing with any forecast.
Checks (fail loudly): every version parses; release dates never fall as the version number rises, except
the same-day pairs the archive lists; each listed September and February labour-market version carries
the release date the ONS release calendar gives.
"""
import csv, datetime as dt, glob, json, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from uprating_data.ons import first_releases, parse  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..')
RAW = os.path.join(ROOT, 'data', 'raw')
OUT = os.path.join(ROOT, 'data', 'compiled')

# Versions read off the KAC3 archive list in the scout (runs/data-scout/ons-modern), with the labour market
# release dates of the ONS calendar. A wrong mapping here fails the run rather than mislabels a vintage.
KAC3_EXPECT = {
    11: dt.date(2016, 9, 14), 23: dt.date(2017, 9, 13), 35: dt.date(2018, 9, 11), 47: dt.date(2019, 9, 10),
    59: dt.date(2020, 9, 15), 71: dt.date(2021, 9, 14), 83: dt.date(2022, 9, 13), 95: dt.date(2023, 9, 12),
    96: dt.date(2023, 9, 12),
    16: dt.date(2017, 2, 15), 28: dt.date(2018, 2, 21), 40: dt.date(2019, 2, 19), 52: dt.date(2020, 2, 18),
    64: dt.date(2021, 2, 23), 76: dt.date(2022, 2, 15),
}


def load(series):
    vs = []
    for path in glob.glob(os.path.join(RAW, f'ons-{series}', f'{series}-v*', '*.csv')):
        n = int(re.search(r'-v(\d+)', path).group(1))
        with open(path, encoding='utf-8-sig') as f:
            v = parse(f.read())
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
        for n, v, path in vs:
            if v.cdid.lower() != series:
                problems.append(f'{path}: CDID {v.cdid}')
            if series == 'kac3' and n in KAC3_EXPECT and v.released != KAC3_EXPECT[n]:
                problems.append(f'kac3 v{n}: CSV release date {v.released}, calendar {KAC3_EXPECT[n]}')
            vrows.append([series.upper(), n, v.released.isoformat(), v.title, len(v.monthly), path])
        order = [v for _, v, _ in vs]
        vnum = {id(v): n for n, v, _ in vs}
        fr = first_releases(order)
        # Recover which version first carried each month (latest same-day version wins, as first_releases does).
        for (y, m), (d, x) in sorted(fr.items()):
            n = max(vnum[id(v)] for v in order if v.released == d and (y, m) in v.monthly)
            frows.append([series.upper(), y, m, d.isoformat(), n, x])
    with open(os.path.join(OUT, 'ons_versions.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['series', 'version', 'release_date', 'title', 'monthly_values', 'file'])
        w.writerows(vrows)
    with open(os.path.join(OUT, 'ons_first_release.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['series', 'year', 'month', 'first_release_date', 'version', 'value'])
        w.writerows(frows)
    print(json.dumps({'versions': len(vrows), 'first_release_rows': len(frows), 'problems': problems}, indent=1))
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
