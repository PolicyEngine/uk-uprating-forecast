#!/usr/bin/env python3
"""Apply the registration's vintage Rule: list every value the arms need and how each is documented.

The as-published series is primary only if a first release is documented for every May-July value and
every KAC3 reading any arm's z uses (each origin's z month, substitute months included, in every year of
its history) from the first contemporaneous release that carried KAC3 to 2026, and the earliest available
vintage is documented for each earlier value. Otherwise every arm uses the latest vintage.

The needed set is derived, not typed in: July of 2001-2026 (May-July values: histories, scores and the
2026 jump-off); for each origin in data/dates/selections.csv, its z KAC3 month in each year 2001 to o-1;
for the autumn 2026 forward origin, z(2026)'s December reading in each year 2001-2025. KAC3 begins in
March 2001, so z(2002) is the first z reading. The first contemporaneous release carrying KAC3 is the
20 January 2010 labour market release (newest month November 2009; data/CHECKS.md), so a month from
November 2009 on needs a documented first release and an earlier one needs an earliest-vintage source.

KAC3 sources: data/compiled/ons_early_releases.csv (January, February and September releases 2010-2015),
data/compiled/ons_first_release.csv (ONS's version archive, months it documents as first releases) and
data/compiled/kac3_pre2010_earliest.csv (earliest available vintage before November 2009).
CPI (D7G7) months needed: September 1989-2026, each origin's z CPI month in each year 1990 to o, and
January 1990-2026 for the forward origin. A0M's CPI reading enters from its first transition, and the
earliest registered start year is 1989 (a sensitivity; the primary start is 1993), so z_c runs from 1990. The registration infers that ONS does not revise CPI; this
script records every needed CPI month whose value differs across the archived versions.

Writes data/dates/vintage_needed.csv and data/dates/missing_releases.csv; prints the choice. Exits 1 if
the Rule fails (the choice is then the latest vintage). Reads outturns only; compares no forecast.
"""
import csv, glob, json, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from uprating_data.ons import parse  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
C = os.path.join(ROOT, 'data', 'compiled')
D = os.path.join(ROOT, 'data', 'dates')
FIRST_CONTEMPORANEOUS = ('2010-01-20', (2009, 11))  # release date, its newest KAC3 month
FORWARD = {'origin': 'autumn 2026 (forward)', 'z_kac3': 12, 'z_cpi': 1, 'last_year': 2026}
Z_CPI_FIRST = 1990  # first transition under the 1989 start-year sensitivity


def rel(p):
    return os.path.relpath(p, ROOT)


def read(name):
    return list(csv.DictReader(open(os.path.join(C, name))))


def zmonth(s):
    m = re.match(r'^(\d{4})-(\d{2})', s)
    if not m:
        raise SystemExit(f'selections.csv has an unresolved z month: {s!r}')
    return int(m.group(2))


def needed():
    kac3, cpi = {}, {}
    add = lambda d, k, role: d.setdefault(k, []).append(role)
    for y in range(2001, 2027):
        add(kac3, (y, 7), 'May-July value')
    for y in range(1989, 2027):
        add(cpi, (y, 9), 'September CPI')
    sel = list(csv.DictReader(open(os.path.join(D, 'selections.csv'))))
    origins = [(int(r['origin']), zmonth(r['z_kac3_month']), zmonth(r['z_cpi_month'])) for r in sel]
    for o, mk, mc in origins:
        for y in range(2001, o):
            add(kac3, (y, mk), f'z reading, origin {o}' + (' (substitute month)' if mk != 12 else ''))
        for y in range(Z_CPI_FIRST, o + 1):
            yy = y if mc == 1 else y - 1  # December CPI substitute reads December of the year before
            add(cpi, (yy, mc), f'z reading, origin {o}' + (' (substitute month)' if mc != 1 else ''))
    for y in range(2001, FORWARD['last_year']):
        add(kac3, (y, FORWARD['z_kac3']), f"z reading, origin {FORWARD['origin']}")
    for y in range(Z_CPI_FIRST, FORWARD['last_year'] + 1):
        add(cpi, (y, FORWARD['z_cpi']), f"z reading, origin {FORWARD['origin']}")
    return kac3, cpi


def short(roles):
    """Collapse 'z reading, origin 2011' ... into one phrase per kind."""
    kinds, origins = [], []
    for r in roles:
        m = re.match(r'^z reading, origin (\d{4})( \(substitute month\))?$', r)
        if m:
            origins.append(int(m.group(1)))
        elif r not in kinds:
            kinds.append(r)
    if origins:
        o = sorted(set(origins))
        kinds.append(f'z reading, origins {o[0]}-{o[-1]}' if o == list(range(o[0], o[-1] + 1))
                     else 'z reading, origins ' + ', '.join(map(str, o)))
    return '; '.join(kinds)


def cpi_versions():
    vals = {}
    for p in glob.glob(os.path.join(ROOT, 'data', 'raw', 'ons-d7g7', 'd7g7-v*', '*.csv')):
        n = int(re.search(r'-v(\d+)', p).group(1))
        for ym, x in parse(open(p, encoding='utf-8-sig').read()).monthly.items():
            vals.setdefault(ym, []).append((n, x))
    return {k: sorted(v) for k, v in vals.items()}


def check_needed(kac3, cpi):
    """The needed set must cover what the registration names, whatever selections.csv says."""
    years = lambda d, m: sorted(y for (y, mm) in d if mm == m)
    assert years(kac3, 7) == list(range(2001, 2027)), 'May-July values must run 2001-2026'
    assert set(range(2001, 2026)) <= set(years(kac3, 12)), 'December readings must cover z(2002) to z(2026)'
    assert years(cpi, 9) == list(range(1989, 2027)), 'September CPI must run 1989-2026'
    assert set(range(Z_CPI_FIRST, 2027)) <= set(years(cpi, 1)), 'January CPI must cover z(1990) to z(2026)'
    for r in csv.DictReader(open(os.path.join(D, 'selections.csv'))):
        o, mk = int(r['origin']), zmonth(r['z_kac3_month'])
        assert all((y, mk) in kac3 for y in range(2001, o)), f'origin {o}: z month missing from a history year'
        mc = zmonth(r['z_cpi_month'])
        assert all(((y if mc == 1 else y - 1), mc) in cpi for y in range(Z_CPI_FIRST, o + 1)), \
            f'origin {o}: z CPI month missing from a history year'


def main():
    kac3, cpi = needed()
    check_needed(kac3, cpi)
    early = {(int(r['year']), int(r['month'])): r for r in read('ons_early_releases.csv')
             if r['series'] == 'KAC3' and r['status'] == 'first release'}
    arch = {(int(r['year']), int(r['month'])): r for r in read('ons_first_release.csv') if r['series'] == 'KAC3'}
    pre = {(int(r['year']), int(r['month'])): r for r in read('kac3_pre2010_earliest.csv')}
    first_ym = FIRST_CONTEMPORANEOUS[1]
    rows, missing, failures = [], [], []
    for ym in sorted(kac3):
        base = {'series': 'KAC3', 'year': ym[0], 'month': ym[1], 'roles': short(kac3[ym])}
        if ym >= first_ym:
            if ym in early:
                r = early[ym]
                rows.append({**base, 'status': 'first release', 'release_date': r['release_date'], 'value': r['value'],
                             'source': f"{r['release']} labour market release ({rel(os.path.join(C, 'ons_early_releases.csv'))})"})
            elif ym in arch and arch[ym]['status'] == 'first release':
                r = arch[ym]
                rows.append({**base, 'status': 'first release', 'release_date': r['earliest_archived_date'],
                             'value': r['value'], 'source': f"ONS KAC3 archive v{r['version']}"})
            else:
                failures.append(f'{ym[0]}-{ym[1]:02d}: no documented first release')
                missing.append({'kind': 'needed first release not documented', 'series': 'KAC3',
                                'period': f'{ym[0]}-{ym[1]:02d}', 'detail': short(kac3[ym])})
        else:
            if ym in pre:
                r = pre[ym]
                rows.append({**base, 'status': r['status'], 'release_date': r['source_date'], 'value': r['value'],
                             'source': f"{r['source']} ({r['location']}; {r['date_basis']})"})
                missing.append({'kind': 'before the first contemporaneous KAC3 release', 'series': 'KAC3',
                                'period': f'{ym[0]}-{ym[1]:02d}',
                                'detail': f"earliest available vintage: {r['source']}, {r['date_basis']}"})
            else:
                failures.append(f'{ym[0]}-{ym[1]:02d}: no earliest-vintage source')
                missing.append({'kind': 'earliest available vintage not found', 'series': 'KAC3',
                                'period': f'{ym[0]}-{ym[1]:02d}', 'detail': short(kac3[ym])})
    cv = cpi_versions()
    revised = []
    for ym in sorted(cpi):
        vs = cv.get(ym)
        if not vs:
            failures.append(f'CPI {ym[0]}-{ym[1]:02d}: in no archived version')
            continue
        first_v, first_x = vs[0]
        latest_v, latest_x = vs[-1]
        distinct = sorted({x for _, x in vs})
        status = 'same in every archived version' if len(distinct) == 1 else 'revised within the archive'
        rows.append({'series': 'D7G7', 'year': ym[0], 'month': ym[1], 'roles': short(cpi[ym]), 'status': status,
                     'release_date': '', 'value': first_x,
                     'source': f'ONS D7G7 archive v{first_v} (earliest archived version carrying it)'
                               + ('' if len(distinct) == 1 else f'; v{latest_v} reads {latest_x}')})
        if len(distinct) > 1:
            ch = [vs[i][0] for i in range(1, len(vs)) if vs[i][1] != vs[i - 1][1]]
            revised.append(f'{ym[0]}-{ym[1]:02d}')
            missing.append({'kind': 'CPI value revised within the archive', 'series': 'D7G7',
                            'period': f'{ym[0]}-{ym[1]:02d}',
                            'detail': f'v{first_v} {first_x}, v{latest_v} {latest_x} (changed at v{", v".join(map(str, ch))}); '
                                      f'{short(cpi[ym])}'})
    # Releases the sources lack, with why none carries a needed month.
    gaps = [
        ('KAC3', 'October and November 2009 labour market releases', 'not on disk; newest months August and September 2009, '
         'neither needed; July 2009 was first published in September 2009, which printed no KAC3'),
        ('KAC3', '2010-2015 releases other than January, February and September', 'not compiled; their newest months '
         '(January-June and August-October) are not July, November or December'),
        ('KAC3', 'November 2015 release (between archive v1 and v2)', 'newest month September 2015, not needed'),
        ('KAC3', 'October 2023 release (between archive v96 and v97)', 'newest month August 2023, not needed'),
        ('D7G7', 'CPI releases before October 2015', 'values not compiled: the archive shows no revision to any month '
         'from 1997 on across its versions; January 2010-2015 release dates in ons_early_cpi_dates.csv'),
    ]
    for s, what, why in gaps:
        missing.append({'kind': 'release absent from the sources, needed month unaffected', 'series': s,
                        'period': what, 'detail': why})
    for o_row in csv.DictReader(open(os.path.join(D, 'selections.csv'))):
        for col, s in (('z_kac3_month', 'KAC3'), ('z_cpi_month', 'D7G7')):
            if 'fallback' in o_row[col]:
                missing.append({'kind': 'substitute month', 'series': s, 'period': f"origin {o_row['origin']}",
                                'detail': f"z uses {o_row[col].split()[0]} (target month not first released by "
                                          f"{o_row['information_date']}); the same month in every history year"})
    with open(os.path.join(D, 'vintage_needed.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['series', 'year', 'month', 'roles', 'status', 'release_date', 'value', 'source'])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(D, 'missing_releases.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['kind', 'series', 'period', 'detail'])
        w.writeheader()
        w.writerows(missing)
    k = [r for r in rows if r['series'] == 'KAC3']
    summary = {
        'kac3_values_needed': len(k),
        'kac3_first_releases_documented': sum(r['status'] == 'first release' for r in k),
        'kac3_earliest_available': sum(r['status'].startswith('earliest') for r in k),
        'cpi_months_needed': sum(r['series'] == 'D7G7' for r in rows),
        'cpi_months_revised_within_archive': revised,
        'failures': failures,
        'choice': 'as published (primary); latest vintage as the sensitivity' if not failures
                  else 'latest vintage (the Rule fails); as published as the sensitivity',
    }
    print(json.dumps(summary, indent=1))
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
