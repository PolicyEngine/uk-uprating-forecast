#!/usr/bin/env python3
"""S3's RPI-CPI wedge per origin, from ONS's archived CZBH (RPI) and D7G7 (CPI) versions.

Registered wedge (REGISTRATION.md, S3 row; dates/s3_forward_formula.md step 7): the mean of
(CZBH - D7G7) over the ten Septembers o-10 to o-1. Sensitivity (REGISTRATION.md, Sensitivities): the
Septembers of 2011 to o-1 at origins 2012-2022; origins 2010 and 2011 keep the registered wedge.

Both vintages give the same wedge if every September used takes one value across all archived versions:
the script checks that and fails otherwise. It reads ONS outturns only, never the Bank's curve, and
compares nothing with any forecast. Writes data/compiled/s3_wedge.csv.
"""
import csv, glob, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from uprating_data.ons import parse  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'data', 'compiled', 's3_wedge.csv')


def septembers(series):
    vals = {}
    for p in glob.glob(os.path.join(ROOT, 'data', 'raw', f'ons-{series}', f'{series}-v*', '*.csv')):
        for (y, m), x in parse(open(p, encoding='utf-8-sig').read()).monthly.items():
            if m == 9:
                vals.setdefault(y, set()).add(x)
    return vals


def main():
    rpi, cpi = septembers('czbh'), septembers('d7g7')
    rows, problems = [], []
    for o in range(2010, 2023):
        out = {'origin': o}
        for name, years in (('registered', range(o - 10, o)),
                            ('sensitivity', range(2011, o) if o >= 2012 else range(o - 10, o))):
            gaps = []
            for y in years:
                if len(rpi.get(y, ())) != 1 or len(cpi.get(y, ())) != 1:
                    problems.append(f'origin {o}: September {y} missing or revised (RPI {rpi.get(y)}, CPI {cpi.get(y)})')
                    continue
                gaps.append(next(iter(rpi[y])) - next(iter(cpi[y])))
            out[f'{name}_wedge'] = round(sum(gaps) / len(gaps), 4) if gaps else ''
            out[f'{name}_septembers'] = f'{years[0]}-{years[-1]}'
        if o < 2012:
            out['sensitivity_septembers'] += ' (registered wedge kept)'
        rows.append(out)
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} origins; problems: {problems}')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
