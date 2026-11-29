#!/usr/bin/env python3
"""Tabulate each origin's selections from its information date, with the registered selection rules.

Reads data/dates/information_dates.csv, data/dates/editions.csv, data/compiled/ons_first_release.csv
and, for releases before ONS's version archive, data/compiled/ons_early_releases.csv (KAC3) and
data/compiled/ons_early_cpi_dates.csv (January CPI); writes data/dates/selections.csv. It reads only dates (and, for z, which months ONS had released); it
reads no forecast or signal value and compares nothing with outturns.

- S2: latest listed-month HM Treasury edition published on or before the information date
  (editions.csv lists the February and November editions, May 2010 and August 2019; each May or August
  edition it omits precedes a listed November edition, so the rule could not select it).
- S3: the month whose last curve date the rule uses; the curve file fixes the day.
- S4: latest Bank report published strictly before the information date.
- z: the target month (January CPI; KAC3 for the three months to December) if first released on or
  before the component's date, else the latest month released by then. A target month with no documented
  first release (in the archive or the early-release tables) stays 'pending'. The early tables list only
  the January, February and September releases, so a fallback before October 2015 also stays 'pending'.
- S5: the year-o Agents' survey wave, if published on or before the information date (a wave dated only by
  month counts as published on the month's last day).
"""
import csv, datetime as dt, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from uprating_data.select import Edition, Release, month, prev_month, s2_edition, s4_report, s5_wave, z_period  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..')
D = os.path.join(ROOT, 'data', 'dates')


def day(s):
    return dt.date.fromisoformat(s)


def main():
    eds = list(csv.DictReader(open(os.path.join(D, 'editions.csv'))))
    s2 = [Edition(e['key'], day(e['published'])) for e in eds if e['signal'] == 'S2' and e['listed_month'] == 'yes']
    s4 = [Edition(e['key'], day(e['published'])) for e in eds if e['signal'] == 'S4']
    s5 = [Edition(e['key'], day(e['published']), wave_year=int(e['key'][3:7])) for e in eds if e['signal'] == 'S5']
    rel, status = [], {}
    for r in csv.DictReader(open(os.path.join(ROOT, 'data', 'compiled', 'ons_first_release.csv'))):
        s = {'D7G7': 'cpi', 'KAC3': 'kac3'}.get(r['series'])
        if s:
            pe = month(int(r['year']), int(r['month']))
            rel.append(Release(s, pe, day(r['earliest_archived_date'])))
            status[(s, pe)] = r['status']
    early = set()
    for r in csv.DictReader(open(os.path.join(ROOT, 'data', 'compiled', 'ons_early_releases.csv'))):
        if r['series'] == 'KAC3' and r['status'] == 'first release':
            pe = month(int(r['year']), int(r['month']))
            rel.append(Release('kac3', pe, day(r['release_date'])))
            status[('kac3', pe)] = 'first release'
            early.add(('kac3', pe))
    for r in csv.DictReader(open(os.path.join(ROOT, 'data', 'compiled', 'ons_early_cpi_dates.csv'))):
        pe = month(int(r['year']), int(r['month']))
        rel.append(Release('cpi', pe, day(r['release_date'])))
        status[('cpi', pe)] = 'first release'
        early.add(('cpi', pe))
    rows = []
    for o in csv.DictReader(open(os.path.join(D, 'information_dates.csv'))):
        y, info = int(o['origin']), day(o['information_date'])
        e2, e4 = s2_edition(info, s2), s4_report(info, s4)
        row = {'origin': y, 'information_date': info.isoformat(),
               's2_edition': e2.key if e2 else 'none', 's2_published': e2.published.isoformat() if e2 else '',
               's3_curve_month': prev_month(month(info.year, info.month)).strftime('%Y-%m'),
               's4_report': e4.key if e4 else 'none', 's4_published': e4.published.isoformat() if e4 else ''}
        e5 = s5_wave(y, info, s5)
        row['s5_wave'] = e5.key if e5 else 'none (S5 leaves this origin)'
        row['s5_published'] = e5.published.isoformat() if e5 else ''
        for s, col, comp in (('cpi', 'z_cpi_month', 'cpi_date'), ('kac3', 'z_kac3_month', 'earnings_date')):
            target = month(y, 1) if s == 'cpi' else month(y - 1, 12)
            documented = (s, target) in early or (target >= month(2015, 10) and status.get((s, target)) == 'first release')
            if not documented:
                row[col] = 'pending (first release not documented)'
                continue
            z = z_period(s, y, day(o[comp]), rel)
            if z.period_end != target and z.period_end < month(2015, 10):
                row[col] = 'pending (fallback month before the ONS archive)'
                continue
            row[col] = z.period_end.strftime('%Y-%m') + ('' if z.period_end == target else ' (fallback)')
        rows.append(row)
    with open(os.path.join(D, 'selections.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
