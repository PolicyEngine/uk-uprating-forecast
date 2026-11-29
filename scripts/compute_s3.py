#!/usr/bin/env python3
"""Compute S3's one-year implied inflation forwards as dates/s3_forward_formula.md fixes them.

Reads the Bank's daily implied inflation workbooks (sheets '1. fwds, short end' and '2. fwd curve'),
unpacked outside this repository, and dates/selections.csv. For each origin and h = 2..4 it writes the
primary forward (ending 1 December of the target year) and the two sensitivities (ending 1 May of the next
year; ending 1 September of the target year), before the wedge. It reads no outturn.
Usage: compute_s3.py UNZIPPED_DIR OUT_CSV   (this repository keeps OUT_CSV as data/compiled/s3_forwards.csv)
"""
import csv, datetime as dt, glob, math, os, sys
import openpyxl

ROOT = os.path.join(os.path.dirname(__file__), '..')
SHEETS = ('1. fwds, short end', '2. fwd curve')


def grid(ws):
    """{date: [(maturity in years, rate or None)]} for one sheet (each file carries its own grid)."""
    rows = ws.iter_rows(values_only=True)
    years, data = None, {}
    for r in rows:
        if r and r[0] == 'years:':
            years = [float(x) if isinstance(x, (int, float, str)) and str(x).strip() else None for x in r[1:]]
        elif r and isinstance(r[0], dt.datetime) and years:
            data[r[0].date()] = [(t, float(x) if isinstance(x, (int, float)) else None)
                                 for t, x in zip(years, r[1:]) if t is not None]
    return data


def load(unz):
    out = {s: {} for s in SHEETS}
    for p in sorted(glob.glob(os.path.join(unz, 'GLC Inflation daily data_*.xlsx'))):
        if not any(k in p for k in ('2005 to 2015', '2016 to 2024')):
            continue
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
        for s in SHEETS:
            out[s].update(grid(wb[s]))
    return out


def curve(sheets, d):
    """Merged [(tau, rate or None)] on curve date d (short-end value wherever both print a maturity) and the
    largest short/long difference at shared maturities."""
    pts, diff = {}, 0.0
    for t, v in sheets[SHEETS[1]].get(d, []):
        pts[round(t, 6)] = v
    for t, v in sheets[SHEETS[0]].get(d, []):
        k = round(t, 6)
        if k in pts and pts[k] is not None and v is not None:
            diff = max(diff, abs(pts[k] - v))
        if v is not None or k not in pts:
            pts[k] = v
    return sorted(pts.items()), diff


def forward(pts, a, b):
    """Exact integral of the piecewise linear f over [a, b], or None if not covered (step 6)."""
    ts = [t for t, _ in pts]
    lo = max((i for i, t in enumerate(ts) if t <= a), default=None)
    hi = min((i for i, t in enumerate(ts) if t >= b), default=None)
    if lo is None or hi is None or any(pts[i][1] is None for i in range(lo, hi + 1)):
        return None

    def f(x):
        for i in range(lo, hi):
            (t0, v0), (t1, v1) = pts[i], pts[i + 1]
            if t0 <= x <= t1:
                return v0 + (v1 - v0) * (x - t0) / (t1 - t0) if t1 > t0 else v0
        return pts[hi][1]
    xs = [a] + [t for t in ts[lo:hi + 1] if a < t < b] + [b]
    F = sum((x1 - x0) * (f(x0) + f(x1)) / 2 for x0, x1 in zip(xs, xs[1:]))
    return 100 * (math.exp(F / 100) - 1)


def main(unz, out):
    sheets = load(unz)
    dates = sorted(sheets[SHEETS[0]])
    rows = []
    for s in csv.DictReader(open(os.path.join(ROOT, 'data', 'dates', 'selections.csv'))):
        o = int(s['origin'])
        y, m = map(int, s['s3_curve_month'].split('-'))
        ok = [d for d in dates if d.year == y and d.month == m
              and any(v is not None for _, v in sheets[SHEETS[0]][d] + sheets[SHEETS[1]].get(d, []))]
        if not ok:
            rows.append({'origin': o, 'note': 'no curve in the month'})
            continue
        d = max(ok)
        pts, diff = curve(sheets, d)
        shortest = min(t for t, v in pts if v is not None)
        for h in (2, 3, 4):
            t = o + h
            for variant, end in (('primary: ends 1 December t', dt.date(t, 12, 1)),
                                 ('sensitivity: ends 1 May t+1', dt.date(t + 1, 5, 1)),
                                 ('sensitivity: ends 1 September t', dt.date(t, 9, 1))):
                start = end.replace(year=end.year - 1)
                a, b = (start - d).days / 365.25, (end - d).days / 365.25
                v = forward(pts, a, b)
                rows.append({'origin': o, 'curve_date': d.isoformat(), 'h': h, 'target_year': t, 'variant': variant,
                             'tau_start': round(a, 4), 'tau_end': round(b, 4), 'shortest_maturity': round(shortest, 4),
                             'forward': '' if v is None else round(v, 4), 'covered': v is not None,
                             'max_short_long_diff': round(diff, 6)})
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['origin', 'curve_date', 'h', 'target_year', 'variant', 'tau_start', 'tau_end',
                                          'shortest_maturity', 'forward', 'covered', 'max_short_long_diff', 'note'])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r.get('variant', '').startswith('primary') or 'note' in r:
            print(r.get('origin'), r.get('curve_date'), r.get('h'), 'covered' if r.get('covered') else 'NOT covered',
                  'shortest', r.get('shortest_maturity'), 'tau_start', r.get('tau_start'), 'diff', r.get('max_short_long_diff'), r.get('note', ''))


if __name__ == '__main__':
    main(*sys.argv[1:3])
