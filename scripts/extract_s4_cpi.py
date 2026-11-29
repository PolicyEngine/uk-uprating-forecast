#!/usr/bin/env python3
"""Read S4's CPI cells from the Bank's cumulative workbook, as dates/s4_choices.md fixes them.

For each origin's report (dates/selections.csv), take the market-rate block's 'Market Mean' row (or
'Market Mode' if the mean cell is blank) at the third quarter of t = o + 1 and o + 2, from the earliest
workbook copy that includes the report, and compare that row's cells in every copy that includes it.
Usage: extract_s4_cpi.py UNZIPPED_DIR OUT_CSV   (the Bank's files stay outside this repository; OUT_CSV is
data/compiled/s4_cpi.csv)
It reads no outturn and compares nothing with one.
"""
import csv, glob, os, sys
import openpyxl

ROOT = os.path.join(os.path.dirname(__file__), '..')
MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October',
          'November', 'December']
COPIES = ['ir-2018-02-zip', 'ir-2019-02-zip', 'mpr-2020-01-zip', 'mpr-2021-02-zip', 'mpr-2022-02-zip']


def blocks(path):
    """{(year, month): {row label: {column heading: value}}} for the CPI Forecast sheet."""
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True)['CPI Forecast']
    rows = list(ws.iter_rows(values_only=True))
    head = next(r for r in rows if r and r[0] in ('IR Date', 'Report Date'))
    cols = {i: str(h) for i, h in enumerate(head) if isinstance(h, str) and 'Q' in h}
    body = rows[rows.index(head) + 1:]
    out, year, key = {}, None, None
    for n, r in enumerate(body):
        if isinstance(r[0], int):
            year = r[0]
        if isinstance(r[1], str) and r[1] in MONTHS:
            key = (year, r[1])
        k = key
        # A block's 'Mode' or 'Market Mode' row sits one row above the row naming its report, so it
        # belongs to the report on the next row when that row names one.
        nxt = body[n + 1] if n + 1 < len(body) else None
        if (isinstance(r[3], str) and r[3].strip() in ('Mode', 'Market Mode') and nxt
                and isinstance(nxt[1], str) and nxt[1] in MONTHS):
            k = (nxt[0] if isinstance(nxt[0], int) else year, nxt[1])
        if k and isinstance(r[3], str):
            out.setdefault(k, {})[r[3].strip()] = {cols[i]: r[i] for i in cols}
    return out


def main(unz, out):
    copies = {}
    for c in COPIES:
        p = glob.glob(os.path.join(unz, c, '*CPI inflation project*.xlsx'))
        if len(p) != 1:
            sys.exit(f'{c}: expected one CPI workbook, found {p}')
        copies[c] = blocks(p[0])
    rows = []
    for s in csv.DictReader(open(os.path.join(ROOT, 'data', 'dates', 'selections.csv'))):
        o, rep = int(s['origin']), s['s4_report']
        y, m = int(rep.split('-')[1]), MONTHS[int(rep.split('-')[2]) - 1]
        have = [c for c in COPIES if (y, m) in copies[c]]
        if not have:
            rows.append({'origin': o, 'report': rep, 'note': 'report not in any copy'})
            continue
        first = have[0]
        for h in (1, 2):
            col = f'{o + h}Q3'
            stat = 'Market Mean'
            val = copies[first][(y, m)].get(stat, {}).get(col)
            if val is None:
                stat = 'Market Mode'
                val = copies[first][(y, m)].get(stat, {}).get(col)
            seen = {c: copies[c][(y, m)].get(stat, {}).get(col) for c in have}
            rows.append({'origin': o, 'report': rep, 'h': h, 'target_year': o + h, 'column': col, 'statistic': stat,
                         'value': val, 'copy': first, 'copies_compared': len(have),
                         'copies_agree': len(set(seen.values())) == 1,
                         'label': 'later compilation, not the report as printed' if first != f"{rep}-zip" else '',
                         'note': '' if len(set(seen.values())) == 1 else f'differs: {seen}'})
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['origin', 'report', 'h', 'target_year', 'column', 'statistic', 'value',
                                          'copy', 'copies_compared', 'copies_agree', 'label', 'note'])
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r.get('value') is None or not r.get('copies_agree', True)]
    print(f'{len(rows)} cells; {len(bad)} missing or differing across copies')
    for r in bad:
        print(' ', r)


if __name__ == '__main__':
    main(*sys.argv[1:3])
