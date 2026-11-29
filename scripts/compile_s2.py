#!/usr/bin/env python3
"""Compile S2 (HM Treasury independent averages) from the blind double entry and cross-check the database.

Reads RUN/<batch>/{A,B,settle}.json for the batches given; keeps a cell only where both readers agree
(the extraction's settle step covered every disagreement, none of which touched a value); writes OUT_CSV.
Then compares each cell with the 'Independent' row of HM Treasury's database of average forecasts (DB_CSV,
variables 'CPI (annual)' and 'Average earnings (annual)', same edition month and year) to within half a unit
of the printed last decimal, and records any difference. Never reads a per-forecaster row; reads no outturn.
Each cell's 'rule' column says whether the S2 rule can select its edition: an edition dated in a month the
rule does not list (data/dates/editions.csv, listed_month 'no'; December 2019) is an unregistered
alternative, transcribed for the record only.
Usage: compile_s2.py RUN DB_CSV OUT_CSV BATCH [BATCH ...]   (this repository keeps OUT_CSV as
data/compiled/s2_hmt_averages.csv; the editions and the database file stay outside it)
"""
import csv, datetime as dt, json, os, sys


def main(run, db, out, *batches):
    cells = []
    for b in batches:
        A = {e['id']: e for e in json.load(open(os.path.join(run, b, 'A.json')))['editions']}
        B = {e['id']: e for e in json.load(open(os.path.join(run, b, 'B.json')))['editions']}
        for k, a in A.items():
            for var in ('cpi', 'earnings'):
                x, y = a.get(var), B[k].get(var)
                if not x and not y:
                    continue
                ya = {r['year']: r['value'] for r in x['years']}
                yb = {r['year']: r['value'] for r in (y or {}).get('years', [])}
                for yr in sorted(set(ya) | set(yb)):
                    if ya.get(yr) != yb.get(yr):
                        sys.exit(f'{k} {var} {yr}: A={ya.get(yr)} B={yb.get(yr)} unsettled')
                    cells.append({'edition': k, 'variable': var, 'year': int(yr), 'value': ya[yr], 'table': x['table'],
                                  'definition': x['definition'], 'line': x['line']})
    eds = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'dates', 'editions.csv')
    listed = {e['key']: e['listed_month'] for e in csv.DictReader(open(eds)) if e['signal'] == 'S2'}
    for c in cells:
        if c['edition'] not in listed:
            sys.exit(f"{c['edition']}: not in editions.csv")
        c['rule'] = 'registered' if listed[c['edition']] == 'yes' else 'unregistered alternative (month not listed)'
    ref = {}
    for r in csv.DictReader(open(db, encoding='latin-1')):
        if r['forecaster'] != 'Independent' or r['variable'] not in ('CPI (annual)', 'Average earnings (annual)'):
            continue
        d = dt.date(1899, 12, 30) + dt.timedelta(days=int(float(r['date_publication'])))
        var = 'cpi' if r['variable'] == 'CPI (annual)' else 'earnings'
        ref[(f'hmt-{d.year}-{d.month:02d}', var, int(float(r['date_forecasted'])))] = float(r['value'])
    for c in cells:
        dec = len(c['value'].split('.')[1]) if '.' in c['value'] else 0
        v = ref.get((c['edition'], c['variable'], c['year']))
        c['database'] = '' if v is None else repr(v)
        # The database holds unrounded averages; 'same' means within half a unit of the printed last decimal.
        c['database_check'] = ('not in database' if v is None else
                               'same' if abs(v - float(c['value'])) <= 0.5 * 10 ** -dec + 1e-9 else 'differs')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(cells[0]))
        w.writeheader()
        w.writerows(cells)
    n = {s: sum(c['database_check'] == s for c in cells) for s in ('same', 'differs', 'not in database')}
    print(len(cells), 'cells', n)
    for c in cells:
        if c['database_check'] != 'same':
            print(' ', c['edition'], c['variable'], c['year'], c['database_check'])


if __name__ == '__main__':
    main(*sys.argv[1:])
