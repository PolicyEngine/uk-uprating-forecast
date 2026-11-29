#!/usr/bin/env python3
"""Compile the earliest available vintage of each pre-2010 KAC3 value the arms need.

No release before 20 January 2010 printed KAC3 (both readers of the 2005-2009 releases, CHECKS.md), so
the registration's as-published series takes, for each earlier value, "the earliest available vintage,
not real time". The needed values are the May-July readings (July) for 2001-2009 and the
October-December (December) and September-November (November, origin 2021's substitute month) readings
for 2001-2008. For each, this script takes the earliest document on disk that prints it under CDID KAC3:

- Table 15 of the January, February and September 2010 labour market bulletins (data/raw/ons-early/
  lms-0110, lms-0210, lms-0910; PDFs, kept out of git, hashes in the provenance log). Each prints the
  latest 15 months and the month two years before the newest. Read as text (pdftotext -layout); the
  parser asserts the CDID row starts KAB9 KAC2 KAC3 (whole-economy level, single-month growth, three-month
  growth) and that every month row carries one number per CDID, then takes the third. One machine reading.
- AWE_Historic.xls (data/raw/ons-early/awe-historic-2010), whose total pay sheet labels the column KAC3.
  Its newest KAC3 month is September 2010 and the Internet Archive captured it on 18 November 2010; no
  document prints its release day, so we date it by those two facts only. One machine reading by CDID.

Run with a Python that has xlrd, in isolated mode. Writes data/compiled/kac3_pre2010_earliest.csv; exits
1 if any needed value has no source. It reads outturns only and compares nothing with any forecast.
"""
import csv, os, re, subprocess, sys, tempfile

import xlrd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RAW = os.path.join(ROOT, 'data', 'raw', 'ons-early')
OUT = os.path.join(ROOT, 'data', 'compiled', 'kac3_pre2010_earliest.csv')
MON = {m: i for i, m in enumerate(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct',
                                   'Nov', 'Dec'], start=1)}
# Documents in publication order. 'order' sorts them; 'dated' says what fixes the date.
BULLETINS = [('lms-0110', 'lmsuk0110.pdf', '2010-01-20', 'printed release date'),
             ('lms-0210', 'lmsuk0210.pdf', '2010-02-17', 'printed release date'),
             ('lms-0910', 'lmsuk0910.pdf', '2010-09-15', 'printed release date')]
HISTORIC = ('awe-historic-2010', 'AWE_Historic.xls',
            'newest KAC3 month 2010-09; Internet Archive capture 2010-11-18')
CDIDS = ['KAB9', 'KAC2', 'KAC3']
ROW = re.compile(r'^\s*([A-Z][a-z]{2}) (\d{2})\b(.*)$')
NUM = re.compile(r'^-?\d+(\.\d+)?$')


def needed():
    out = [(y, 7) for y in range(2001, 2010)]
    out += [(y, m) for y in range(2001, 2009) for m in (11, 12)]
    return sorted(out)


def table15(pdf, problems, label):
    """{(year, month): KAC3} from Table 15 (total pay) of one bulletin."""
    with tempfile.TemporaryDirectory() as tmp:
        txt = os.path.join(tmp, 'b.txt')
        subprocess.run(['pdftotext', '-layout', pdf, txt], check=True, capture_output=True)
        lines = open(txt, encoding='utf-8', errors='replace').read().split('\n')
    start = [i for i, l in enumerate(lines) if re.search(r'^\s*15\s+Average Weekly Earnings\s*-\s*total pay', l)]
    if len(start) != 1:
        problems.append(f'{label}: {len(start)} Table 15 headings')
        return {}
    i = start[0]
    cd = next((j for j in range(i, i + 15) if 'KAC3' in lines[j]), None)
    head = lines[cd].split() if cd is not None else []
    if head[:3] != CDIDS or not all(re.match(r'^[A-Z]{3}\d$|^[A-Z]{2}\d[A-Z0-9]$', h) for h in head):
        problems.append(f'{label}: CDID row is {head}, not one starting {CDIDS}')
        return {}
    vals = {}
    for j in range(cd + 1, len(lines)):
        m = ROW.match(lines[j])
        if not m:
            if lines[j].strip() and vals:
                break  # the first non-month line after the rows ends the whole-economy block
            continue
        mon, yy, rest = m.groups()
        if mon not in MON:
            break
        toks = [t for t in rest.replace('(p)', ' ').replace('(r)', ' ').split()]
        if len(toks) != len(head) or not all(NUM.match(t) for t in toks):
            problems.append(f'{label} line {j + 1}: expected {len(head)} numbers, got {toks}')
            continue
        vals[(2000 + int(yy), MON[mon])] = (float(toks[2]), j + 1)
    return vals


def historic(path, problems):
    wb = xlrd.open_workbook(path, on_demand=True)
    s = wb.sheet_by_name('AWE Total Pay')
    hit = [(r, c) for r in range(min(s.nrows, 20)) for c, v in enumerate(s.row_values(r)) if v == 'KAC3']
    if len(hit) != 1:
        problems.append(f'AWE_Historic: {len(hit)} cells read KAC3')
        return {}
    r0, c = hit[0]
    vals = {}
    for r in range(r0 + 1, s.nrows):
        d, v = s.cell_value(r, 0), s.cell_value(r, c)
        if isinstance(d, float) and d > 0 and v != '':
            y, m = xlrd.xldate_as_tuple(d, wb.datemode)[:2]
            vals[(y, m)] = (float(v), r + 1)
    return vals


def main():
    problems, sources = [], []
    for fid, name, date, basis in BULLETINS:
        sources.append((fid, date, basis, table15(os.path.join(RAW, fid, name), problems, fid), 'Table 15'))
    hid, hname, hbasis = HISTORIC
    sources.append((hid, '2010-11', hbasis, historic(os.path.join(RAW, hid, hname), problems), 'AWE Total Pay'))
    rows = []
    for ym in needed():
        src = next((s for s in sources if ym in s[3]), None)
        if not src:
            problems.append(f'{ym[0]}-{ym[1]:02d}: no document on disk prints it under KAC3')
            continue
        fid, date, basis, vals, where = src
        role = {7: 'May-July value', 11: 'September-November reading (origin 2021 substitute)',
                12: 'October-December reading'}[ym[1]]
        rows.append({'year': ym[0], 'month': ym[1], 'role': role, 'value': vals[ym][0], 'source': fid,
                     'location': f'{where}, line {vals[ym][1]}' if where == 'Table 15' else f'{where}, row {vals[ym][1]}',
                     'source_date': date, 'date_basis': basis, 'status': 'earliest available, not real time',
                     'reading': 'one machine reading by CDID'})
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        by[r['source']] = by.get(r['source'], 0) + 1
    print(f'{len(rows)} of {len(needed())} values; by source {by}; problems {problems}')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
