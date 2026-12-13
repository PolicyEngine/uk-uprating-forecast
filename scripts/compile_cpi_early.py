#!/usr/bin/env python3
"""Date the January 2010-2015 CPI releases from their archived release pages.

ONS's D7G7 version archive starts in October 2015, so it cannot say when the January CPI figures for
2010-2015 first came out, which the z rule needs. Each release page (data/raw/ons-early/cpi-janYYYY-release,
an Internet Archive copy of the release-dated ONS URL) prints "Released:" followed by the date. This script
finds that line with a regular expression (one machine reading, no second reader), checks that the date
falls in February of the same year, and writes data/compiled/ons_early_cpi_dates.csv with the file, line
and quoted text. It reads release dates only, no values.
"""
import csv, datetime as dt, os, re, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RAW = os.path.join(ROOT, 'data', 'raw', 'ons-early')
OUT = os.path.join(ROOT, 'data', 'compiled', 'ons_early_cpi_dates.csv')
PAT = re.compile(r'Released:\s*(?:<[^>]+>\s*)*(\d{1,2} [A-Z][a-z]+ \d{4})')


def main():
    rows, problems = [], []
    for year in range(2010, 2016):
        path = os.path.join(RAW, f'cpi-jan{year}-release', 'index.html')
        lines = open(path, encoding='utf-8', errors='replace').read().split('\n')
        text = '\n'.join(lines)
        hits = list(PAT.finditer(text))
        dates = sorted({dt.datetime.strptime(m.group(1), '%d %B %Y').date() for m in hits})
        if len(dates) != 1:
            problems.append(f'January {year}: {len(dates)} distinct release dates {dates}')
            continue
        d = dates[0]
        if (d.year, d.month) != (year, 2):
            problems.append(f'January {year}: release date {d} is not in February {year}')
        m = hits[0]
        line = text[:m.start()].count('\n') + 1
        quote = ' '.join(re.sub(r'<[^>]+>', ' ', m.group(0)).split())
        rows.append({'release': f'January {year} CPI', 'series': 'D7G7', 'year': year, 'month': 1,
                     'release_date': d.isoformat(), 'file': os.path.relpath(path, ROOT), 'line': line,
                     'quote': quote, 'reading': 'one machine reading (regular expression)'})
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} release dates; problems: {problems}')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
