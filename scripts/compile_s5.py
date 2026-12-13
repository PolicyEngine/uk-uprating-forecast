#!/usr/bin/env python3
"""Compile S5 (the Bank's Agents' pay survey) from the blind double reading.

For each survey year t from 2007 to 2022, z_S(t) is the expected average pay settlement for year t that
the early-year survey printed first ("as published"). Two blind readers recorded every venue that prints
the figure and chose the earliest; a third reader settled their only disagreements, which concerned the
file (a report's web page or its PDF, one release) and never a value. A year is kept only where both
readers' earliest figures agree. The venue, the date as printed and the publication date the data step
recorded (data/dates/editions.csv) go beside each value, with the origin selection that uses it
(data/dates/selections.csv) and any later restatement of the same survey's figure. Reads no outturn: the reports' reported settlements for the year before are not
expectations and are not recorded.
Usage: compile_s5.py RUN_DIR OUT_CSV   (this repository keeps OUT_CSV as data/compiled/s5_agents.csv)
"""
import csv, json, os, re, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
FIRST, LAST = 2007, 2022

# Notes on three years, from both readers' records; the value column is as first printed in each case.
NOTES = {
    2008: "The February 2009 Agents' summary later restates the 2008 survey as 3.5%; the February 2008 "
          "summary printed 3.3%, and neither says why they differ.",
    2009: "Excludes the roughly one quarter of respondents unsure about their 2009 settlement, as printed.",
    2011: "Printed as 'around 2.1%': the Agents' own estimate from answers given in ranges, not an average of "
          "stated settlements.",
}
LATER = {2008: ('as-2009', '3.5')}


def venue(fname):
    return re.sub(r'-(pdf\.txt|html\.html)$', '', fname)


def main(run, out):
    A = {y['year']: y for y in json.load(open(os.path.join(run, 'A.json')))['years']}
    B = {y['year']: y for y in json.load(open(os.path.join(run, 'B.json')))['years']}
    settle = {d['item']: d['value'] for d in json.load(open(os.path.join(run, 'settle.json')))['decisions']}
    sel = {int(r['origin']): r for r in csv.DictReader(open(os.path.join(ROOT, 'data', 'dates', 'selections.csv')))}
    eds = {r['key'].split(':')[0]: r for r in csv.DictReader(open(os.path.join(ROOT, 'data', 'dates', 'editions.csv')))
           if r['signal'] == 'S5'}
    rows = []
    for t in range(FIRST, LAST + 1):
        if t not in A or t not in B:
            sys.exit(f'{t}: a reader has no record')
        ea, eb = A[t]['earliest_number'], B[t]['earliest_number']
        if ea['value'] != eb['value'] or not ea['value']:
            sys.exit(f"{t}: readers' earliest figures differ ({ea['value']} against {eb['value']})")
        key = f'{t} earliest_number'
        if key in settle:
            fname, val = settle[key].split('|')
            if val != ea['value']:
                sys.exit(f'{t}: the settle decision changes the value')
        elif venue(ea['file']) == venue(eb['file']):
            fname = ea['file']
        else:
            sys.exit(f"{t}: readers' venues differ ({ea['file']} against {eb['file']}) and nothing settles them")
        v = venue(fname)
        doc = next(r['document'] for r in A[t]['reports'] + B[t]['reports'] if venue(r['file']) == v)
        also = sorted({venue(r['file']) for r in A[t]['reports'] + B[t]['reports']
                       if r['value'] == ea['value'] and venue(r['file']) != v and venue(r['file']).endswith(str(t))})
        e = eds.get(f's5-{t}')
        if e is None or not e['key'].split(':')[1].startswith(v):
            sys.exit(f"{t}: editions.csv names {e and e['key']}, the reading names {v}")
        published, origin_wave = e['published'], ''
        if t in sel:
            w = sel[t]['s5_wave']  # e.g. 's5-2018:ir-2018-02'
            if w != e['key'] or sel[t]['s5_published'] != published:
                sys.exit(f'{t}: selections.csv ({w}) and editions.csv ({e["key"]}) disagree')
            origin_wave = str(t)
        later = LATER.get(t)
        rows.append({'year': t, 'value': ea['value'], 'venue': v, 'document': doc,
                     'date_printed': re.sub(r'\s*[(;].*$', '', ea['date_printed']).strip(),
                     'published': published, 'origin_using_it_as_year_o': origin_wave, 'also_printed_in': ';'.join(also),
                     'later_restatement': f'{later[0]}: {later[1]}' if later else '', 'note': NOTES.get(t, '')})
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), 'waves', FIRST, '-', LAST)


if __name__ == '__main__':
    main(*sys.argv[1:])
