#!/usr/bin/env python3
"""Build data/dates/information_dates.csv from the blind double extraction of the OBR forewords.

Input: a folder with <unit>/A.json, <unit>/B.json and optional <unit>/settle.json for o2010..o2022 (the
private run folder; its quotes come from public OBR documents). Rule (registration, Data: Information date):
the date of the final pre-measures economy forecast; where the EFO states none, the date the OBR finalised
the forecast; a CPI or labour-market outturn the foreword says the OBR added later sets that component's
date. Status per origin: 'agreed' (A = B), 'settled' (a third reader decided from the text), or 'not stated'.

A second reading (RUN2_DIR with C.json, D.json and settle.json covering some origins) replaces the first
reading's date for the origins it covers. We wrote the second reading's prompt after seeing the first
reading's results: both of its readers recorded "not stated" at five origins whose forewords describe the
pre-measures rounds without that exact phrase. The table keeps both readings' dates side by side.

Usage: build_info_dates.py RUN_DIR RUN2_DIR OUT_CSV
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


def second(run2):
    if not run2 or not os.path.isdir(run2):
        return {}
    c, d = load(run2, 'C.json'), load(run2, 'D.json')
    s = load(run2, 'settle.json') or {'decisions': []}
    out = {}
    for x in (c or {}).get('units', []):
        y = next((u for u in (d or {}).get('units', []) if u['unit'] == x['unit']), None)
        dec = [z for z in s['decisions'] if z['unit'] == x['unit'] and z['field'] == 'final_pre_measures_economy_date']
        if y and x['final_pre_measures_economy_date'] == y['final_pre_measures_economy_date']:
            val, status = x['final_pre_measures_economy_date'], 'agreed (second reading)'
        elif dec:
            val, status = dec[0]['value'], 'settled (second reading)'
        else:
            val, status = None, 'unsettled (second reading)'
        rnd = next((r for r in x['pre_measures_rounds'] if r['date'] == val), {})
        lm = [z for z in x['cpi_or_labour_market_after'] + (y or {}).get('cpi_or_labour_market_after', [])
              if z['included'] == 'added after']
        out[x['unit']] = {'date': val, 'status': status, 'quote': rnd.get('quote', ''), 'file': rnd.get('file', ''),
                          'line': rnd.get('line', ''), 'added_after': lm,
                          'not_included': sorted({z['component'] for z in x['cpi_or_labour_market_after']
                                                  if z['included'] == 'not included'})}
    return out


def main(run, run2, out):
    rows, problems = [], []
    two = second(run2)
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
        first_date, notes = date, ''
        if u in two:
            t = two[u]
            if t['added_after']:
                problems.append(f'{u}: second reading found CPI or labour-market data added after: {t["added_after"]}')
            if t['date'] and DATE.match(t['date']):
                if problems and problems[-1].startswith(f'{u}: no information date'):
                    problems.pop()
                date, basis, status = t['date'], 'final pre-measures economy forecast (second reading)', t['status']
                q, f, ln = t['quote'], t['file'], t['line']
            if t['not_included']:
                notes = 'forecast closed before: ' + ', '.join(t['not_included']) + ' data (document states)'
        rows.append({'origin': o, 'information_date': date, 'basis': basis, 'double_entry': status,
                     'cpi_date': date, 'earnings_date': date, 'first_reading_date': first_date or 'not stated',
                     'notes': notes, 'quote': ' '.join(str(q).split()), 'file': f, 'line': ln})
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({'rows': len(rows), 'problems': problems}, indent=1))
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:4]))
