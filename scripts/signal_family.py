#!/usr/bin/env python3
"""Fix the signal family and each signal's cell set, before any signal score (REGISTRATION.md, Multiplicity).

A cell is (origin o, horizon h), target year o + h; a signal covers a variable in a cell when its compiled
data give a value for it, as the registration's Covers column defines:
- S1, A0M's own readings z(o): both variables, h = 1-4, the 13 origins.
- S2, HM Treasury's independent average: the edition data/dates/selections.csv selects for the origin
  (registered months only), CPI and earnings separately, where that edition prints the target year.
- S3, the gilt-implied forward: CPI only, h = 2-4, where the primary forward (ending 1 December of the
  target year) lies within the origin's curve (data/dates/s3_coverage.csv).
- S4, the Bank's projections: CPI at h = 1-2 where compiled/s4_cpi.csv has the cell, earnings at h = 1-2
  where compiled/s4_awe.csv has it.
- S5, the Agents' pay survey: both variables, h = 1-4, at origins whose year-o wave was published by the
  information date (compiled/s5_agents.csv).
A cell with neither variable leaves the set. Reads no outturn, no forecast value and no score.
Writes data/signal_family.csv; prints each signal's cell count and target years.
Usage: signal_family.py
"""
import csv, datetime as dt, os, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
D, C = os.path.join(ROOT, 'data', 'dates'), os.path.join(ROOT, 'data', 'compiled')
H = range(1, 5)
MAX_CELLS = {'S1': 52, 'S2': 52, 'S3': 39, 'S4': 26, 'S5': 52}  # the registration's Covers column


def read(path):
    return list(csv.DictReader(open(path, encoding='utf-8')))


def main():
    sel = {int(r['origin']): r for r in read(os.path.join(D, 'selections.csv')) if int(r['origin']) <= 2022}
    origins = sorted(sel)
    if origins != list(range(2010, 2023)):
        sys.exit(f'selections.csv origins {origins}')
    s2 = {(r['edition'], r['variable'], int(r['year'])) for r in read(os.path.join(C, 's2_hmt_averages.csv'))
          if r['rule'] == 'registered'}
    s3 = {(int(r['origin']), int(r['h'])) for r in read(os.path.join(D, 's3_coverage.csv'))
          if r['variant'].startswith('primary') and r['covered'] == 'True'}
    s4c = {(int(r['origin']), int(r['h'])) for r in read(os.path.join(C, 's4_cpi.csv')) if r['value']}
    s4e = {(int(r['origin']), int(r['h'])) for r in read(os.path.join(C, 's4_awe.csv'))}
    s3_vals = {(int(r['origin']), int(r['h'])) for r in read(os.path.join(C, 's3_forwards.csv'))
               if r['variant'].startswith('primary') and r['forward']}
    s3_wedge = {int(r['origin']) for r in read(os.path.join(C, 's3_wedge.csv')) if r['registered_wedge']}
    if s3 != s3_vals or set(origins) - s3_wedge:
        sys.exit('S3: coverage, forwards and wedges disagree')
    s5 = {int(r['year']): r for r in read(os.path.join(C, 's5_agents.csv'))}
    rows = []
    for o in origins:
        info = dt.date.fromisoformat(sel[o]['information_date'])
        wave = s5.get(o)
        s5_in = wave is not None and dt.date.fromisoformat(wave['published']) <= info
        for h in H:
            t = o + h
            cover = {
                'S1': (True, True),
                'S2': ((sel[o]['s2_edition'], 'cpi', t) in s2, (sel[o]['s2_edition'], 'earnings', t) in s2),
                'S3': (h >= 2 and (o, h) in s3, False),
                'S4': (h <= 2 and (o, h) in s4c, h <= 2 and (o, h) in s4e),
                'S5': (s5_in, s5_in),
            }
            for sig, (cpi, earn) in cover.items():
                if cpi or earn:
                    rows.append({'signal': sig, 'origin': o, 'h': h, 'target_year': t,
                                 'cpi': int(cpi), 'earnings': int(earn)})
    out = os.path.join(ROOT, 'data', 'signal_family.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for sig in MAX_CELLS:
        cells = [r for r in rows if r['signal'] == sig]
        if len(cells) > MAX_CELLS[sig]:
            sys.exit(f'{sig}: {len(cells)} cells, more than the registered {MAX_CELLS[sig]}')
        years = sorted({r['target_year'] for r in cells})
        print(f"{sig}: {len(cells)} cells ({sum(r['cpi'] for r in cells)} CPI, "
              f"{sum(r['earnings'] for r in cells)} earnings), {len(years)} target years {years[0]}-{years[-1]}")


if __name__ == '__main__':
    main()
