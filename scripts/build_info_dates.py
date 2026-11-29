#!/usr/bin/env python3
"""Build data/dates/information_dates.csv from the blind double extraction of the OBR forewords.

Input: a folder with <unit>/A.json, <unit>/B.json and optional <unit>/settle.json for o2010..o2022 (the
private run folder; its quotes come from public OBR documents). Rule (registration, Data: Information date):
the date of the final pre-measures economy forecast; where the EFO states none, the date the OBR finalised
the forecast; a CPI or labour-market outturn the foreword says the OBR added later sets that component's
date. Status per origin: 'agreed' (A = B), 'settled' (a third reader decided from the text), or 'not stated'.

Usage: build_info_dates.py RUN_DIR OUT_CSV
"""
import csv, json, os, re, sys

DATE = re.compile(r'^\d{4}-\d{2}-\d{2}$')


def load(d, name):
    p = os.path.join(d, name)
    return json.load(open(p)) if os.path.exists(p) else None


def settled(s, field):
    """The value a settle decision gives for one field, if any."""
    for dec in (s or {}).get('decisions', []):
        if dec['field'].strip().startswith(field):
            return dec
    return None


def pick(a, b, s, field):
    va, vb = (a or {}).get(field, ''), (b or {}).get(field, '')
    if va == vb:
        return va, 'agreed', None
    dec = settled(s, field)
    if dec:
        return dec['value'].strip(), 'settled', dec
    return None, 'unsettled', None


def quote_for(x, date):
    for r in (x or {}).get('rounds', []):
        if r.get('date') == date:
            return r.get('quote', ''), r.get('file', ''), r.get('line', '')
    return '', '', ''


def main(run, out):
    rows, problems = [], []
    for o in range(2010, 2023):
        u = f'o{o}'
        a, b, s = (load(os.path.join(run, u), n) for n in ('A.json', 'B.json', 'settle.json'))
        if not a or not b:
            problems.append(f'{u}: missing extractor output')
            continue
        econ, st_e, dec_e = pick(a, b, s, 'final_pre_measures_economy_date')
        fin, st_f, dec_f = pick(a, b, s, 'finalised_date')
        if econ and DATE.match(econ):
            date, basis, status, dec = econ, 'final pre-measures economy forecast', st_e, dec_e
        elif econ == 'not stated' and fin and DATE.match(fin):
            date, basis, status, dec = fin, 'finalised (no pre-measures date stated)', st_f, dec_f
        else:
            date, basis, status, dec = '', 'not stated', f'econ {st_e}, finalised {st_f}', None
            problems.append(f'{u}: no information date (econ={econ!r} {st_e}; finalised={fin!r} {st_f})')
        adds = {}
        for x in (a, b):
            for ad in x.get('later_outturn_additions', []):
                if ad['component'] in ('cpi', 'labour_market'):
                    adds.setdefault(ad['component'], set()).add(ad['date'])
        if adds:
            problems.append(f'{u}: CPI or labour-market additions need a component date: {adds}')
        q, f, ln = (dec['quote'], dec['file'], dec['line']) if dec else quote_for(a, date)
        rows.append({'origin': o, 'information_date': date, 'basis': basis, 'double_entry': status,
                     'cpi_date': date, 'earnings_date': date, 'quote': ' '.join(str(q).split()),
                     'file': f, 'line': ln})
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({'rows': len(rows), 'problems': problems}, indent=1))
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:3]))
