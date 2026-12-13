#!/usr/bin/env python3
"""Compile the January, February and September labour market releases of 2010 to 2015 into first releases.

Reads RUN/<batch>/{A,B,settle}.json (blind double reading of each release's bulletin, PDF and tables). For
each release, the KAC3 value for its newest period (January: September-November of the year before;
February: October-December of the year before; September: May-July) is the single value both readers
found in every document of the release (after dropping '%' and 'per cent'), or a settle decision. Writes
data/compiled/ons_early_releases.csv. Reads no forecast.
Usage: compile_ons_early.py RUN BATCH [BATCH ...]
"""
import csv, datetime as dt, json, os, re, sys

ROOT = os.path.join(os.path.dirname(__file__), '..')
NEWEST = {'January': (-1, 11), 'February': (-1, 12), 'September': (0, 7)}


def norm(v):
    return re.sub(r'\s*(per cent|%)\s*$', '', v.strip())


def releases(path):
    x = json.load(open(path))
    return {r['release'].split('(')[0].strip(): r for r in (x['releases'] if isinstance(x, dict) else x)}


def main(run, *batches):
    rows = []
    for b in batches:
        A, B = releases(os.path.join(run, b, 'A.json')), releases(os.path.join(run, b, 'B.json'))
        sp = os.path.join(run, b, 'settle.json')
        dec = json.load(open(sp))['decisions'] if os.path.exists(sp) else []
        for name, a in A.items():
            mon, yr = name.split()[0], int(name.split()[1])
            dy, pm = NEWEST[mon]
            y = B.get(name)
            va = {norm(v['value']) for v in a['values']}
            vb = {norm(v['value']) for v in (y or {}).get('values', [])}
            date_a, date_b = a['release_date'].strip(), (y or {}).get('release_date', '').strip()
            note = []
            if len(va) == 1 and va == vb:
                value, status = va.pop(), 'agreed'
            else:
                d = [z for z in dec if name in z['item'] and 'date' not in z['item']]
                if not d:
                    sys.exit(f'{b} {name}: A={va} B={vb}, unsettled')
                value, status = norm(d[0]['value']), 'settled'
            if date_a != date_b:
                d = [z for z in dec if name in z['item'] and 'date' in z['item']]
                if not d:
                    sys.exit(f'{b} {name}: dates A={date_a} B={date_b}, unsettled')
                date_a = d[0]['value'].strip()
            released = dt.datetime.strptime(date_a, '%d %B %Y').date()
            kac3 = any('KAC3' in v['cdid'] for v in a['values'] + (y or {}).get('values', []))
            if a['correction'] and not a['correction'].lower().startswith('no correction'):
                note.append('correction notice: ' + ' '.join(a['correction'].split())[:160])
            rows.append({'release': name, 'release_date': released.isoformat(), 'series': 'KAC3',
                         'year': yr + dy, 'month': pm, 'value': value, 'reading': status,
                         'kac3_cdid_printed': kac3, 'documents': len(a['values']),
                         'status': 'first release', 'note': '; '.join(note)})
    rows.sort(key=lambda r: r['release_date'])
    out = os.path.join(ROOT, 'data', 'compiled', 'ons_early_releases.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), 'releases;', sum(not r['kac3_cdid_printed'] for r in rows), 'without a printed KAC3 CDID')


if __name__ == '__main__':
    main(*sys.argv[1:])
