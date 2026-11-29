#!/usr/bin/env python3
"""Compile S4's AWE cells from the blind double reading, as dates/s4_choices.md fixes them.

For origin o's report (dates/selections.csv) and target t = o + h, h = 1, 2: the current projections for the
fourth quarters of t - 1 and t (the table's year columns; its footnote defines them as four-quarter growth in
Q4), converted from printed fractions to decimals, and their average. A cell is kept only where both
readers agree on the printed string, or a settle decision gives it. Reads no outturn.
Usage: compile_s4_awe.py RUN_DIR OUT_CSV   (this repository keeps OUT_CSV as data/compiled/s4_awe.csv)
"""
import csv, json, os, sys

ROOT = os.path.join(os.path.dirname(__file__), '..')
FRAC = {'¼': 0.25, '½': 0.5, '¾': 0.75}


def num(s):
    s = s.strip().replace('−', '-').replace('–', '-')
    neg = s.startswith('-')
    s = s.lstrip('-+')
    whole = ''.join(c for c in s if c.isdigit() or c == '.')
    frac = sum(FRAC[c] for c in s if c in FRAC)
    v = (float(whole) if whole else 0.0) + frac
    return -v if neg else v


def reports(path):
    x = json.load(open(path))
    return {r['id']: r for r in (x['reports'] if isinstance(x, dict) else x)}


def main(run, out):
    A, B = reports(os.path.join(run, 'A.json')), reports(os.path.join(run, 'B.json'))
    settle = os.path.join(run, 'settle.json')
    decisions = json.load(open(settle))['decisions'] if os.path.exists(settle) else []
    rows = []
    for s in csv.DictReader(open(os.path.join(ROOT, 'data', 'dates', 'selections.csv'))):
        o, rep = int(s['origin']), s['s4_report']
        if o < 2015:
            continue
        cols = {}
        for who, X in (('A', A), ('B', B)):
            cols[who] = {c['heading'].split('/')[-1].strip(): c['current'].strip() for c in X[rep]['columns']}  # 'Projections / 2015' -> '2015'
        for h in (1, 2):
            t = o + h
            vals, notes = [], []
            for y in (str(t - 1), str(t)):
                a, b = cols['A'].get(y), cols['B'].get(y)
                if a != b:
                    d = [z for z in decisions if rep in z['item'] and y in z['item']]
                    if not d:
                        sys.exit(f'{rep} {y}: A={a} B={b}, unsettled')
                    a = d[0]['value'].strip()
                    notes.append(f'{y} settled')
                vals.append((y, a))
            dec = [num(v) for _, v in vals]
            rows.append({'origin': o, 'report': rep, 'h': h, 'target_year': t,
                         'q4_prev_printed': vals[0][1], 'q4_target_printed': vals[1][1],
                         'average': (dec[0] + dec[1]) / 2, 'label': A[rep]['awe_label'], 'note': '; '.join(notes)})
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} cells')


if __name__ == '__main__':
    main(*sys.argv[1:3])
