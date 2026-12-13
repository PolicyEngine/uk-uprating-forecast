#!/usr/bin/env python3
"""Check the January 2012-2015 KAC3 first releases against each release's own EARN01 table.

The January 2012-2015 labour market bulletins print the three-month average growth of whole-economy
total pay in prose, with no CDID; both readers matched those figures to KAC3 by definition. Each
release also published EARN01 (data/raw/ons-early/earn01-janYYYY, an Internet Archive copy of the
release-dated ONS URL), whose total pay sheet labels the column KAC3. This script finds that column by
its CDID, reads the newest month it carries, and compares it with data/compiled/ons_early_releases.csv.
It reads outturn tables only and compares nothing with any forecast.

Run with a Python that has xlrd, in isolated mode, e.g. `.venv/bin/python -I scripts/check_earn01.py`.
Writes data/compiled/ons_early_earn01_check.csv; exits 1 if a month or value differs.
"""
import csv, datetime as dt, hashlib, os, re, sys

import xlrd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RAW = os.path.join(ROOT, 'data', 'raw', 'ons-early')
EARLY = os.path.join(ROOT, 'data', 'compiled', 'ons_early_releases.csv')
OUT = os.path.join(ROOT, 'data', 'compiled', 'ons_early_earn01_check.csv')
MON = {m: i for i, m in enumerate(['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct',
                                   'nov', 'dec'], start=1)}


def month_of(cell, datemode):
    """(year, month) for a row label: an Excel date serial, or text such as 'Nov 11' or 'Sep-Nov 2011'."""
    if isinstance(cell, float) and cell > 0:
        y, m = xlrd.xldate_as_tuple(cell, datemode)[:2]
        return y, m
    if isinstance(cell, str):
        m = re.search(r'([A-Za-z]{3})[a-z]*[ -]+(\d{2,4})\s*$', cell.strip())
        if m and m.group(1).lower() in MON:
            y = int(m.group(2))
            return (2000 + y if y < 100 else y), MON[m.group(1).lower()]
    return None


def kac3_cell(wb):
    for s in wb.sheets():
        for r in range(min(s.nrows, 40)):
            for c, v in enumerate(s.row_values(r)):
                if isinstance(v, str) and v.strip() == 'KAC3':
                    return s, r, c
    return None


def main():
    early = {r['release']: r for r in csv.DictReader(open(EARLY))}
    rows, problems = [], []
    for year in (2012, 2013, 2014, 2015):
        fid = f'earn01-jan{year}'
        path = os.path.join(RAW, fid, 'table-earn01.xls')
        sha = hashlib.sha256(open(path, 'rb').read()).hexdigest()
        wb = xlrd.open_workbook(path, on_demand=True)
        hit = kac3_cell(wb)
        if not hit:
            problems.append(f'{fid}: no cell reads KAC3')
            continue
        s, r0, c = hit
        newest = None
        for r in range(r0 + 1, s.nrows):
            row = s.row_values(r)
            ym = month_of(row[0], wb.datemode)
            if ym and c < len(row) and row[c] not in ('', None):
                newest = (ym, float(row[c]), r)
        if not newest:
            problems.append(f'{fid}: no KAC3 values below the CDID row')
            continue
        (ny, nm), val, rr = newest
        ref = early.get(f'January {year}')
        if not ref:
            problems.append(f'{fid}: January {year} missing from {os.path.relpath(EARLY, ROOT)}')
            continue
        same_month = (ny, nm) == (int(ref['year']), int(ref['month']))
        same_value = abs(val - float(ref['value'])) < 0.05
        if not (same_month and same_value):
            problems.append(f'{fid}: EARN01 newest {ny}-{nm:02d} {val} vs bulletin {ref["year"]}-{ref["month"]} '
                            f'{ref["value"]}')
        rows.append({'release': f'January {year}', 'file': os.path.relpath(path, ROOT), 'sha256': sha,
                     'sheet': s.name, 'cdid_cell': f'row {r0 + 1}, column {c + 1}', 'value_row': rr + 1,
                     'newest_month': f'{ny}-{nm:02d}', 'earn01_kac3': val, 'bulletin_value': ref['value'],
                     'agree': same_month and same_value})
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} tables checked; problems: {problems}')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
