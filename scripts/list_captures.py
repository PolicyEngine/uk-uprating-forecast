#!/usr/bin/env python3
"""List when the Internet Archive captured each early ONS document, from the provenance log.

Several early bulletins and tables come from captures taken months or years after release. The URLs are
release-dated, so each copy holds that release's page, but a later silent edit would not show. Writes
data/compiled/ons_early_captures.csv: id, capture date (from the Wayback timestamp in the URL), URL.
"""
import csv, json, os, re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
rows = {}
for line in open(os.path.join(ROOT, 'data', 'provenance', 'fetch.jsonl')):
    r = json.loads(line)
    if r.get('component') != 'ons-early' or r.get('http_status') != '200':
        continue
    m = re.search(r'web\.archive\.org/web/(\d{4})(\d{2})(\d{2})\d*(?:id_)?/', r['url'])
    rows[r['id']] = {'id': r['id'], 'capture_date': f'{m.group(1)}-{m.group(2)}-{m.group(3)}' if m else 'live ONS page',
                     'url': r['url']}
out = os.path.join(ROOT, 'data', 'compiled', 'ons_early_captures.csv')
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['id', 'capture_date', 'url'])
    w.writeheader()
    w.writerows(sorted(rows.values(), key=lambda r: r['id']))
print(f'{len(rows)} documents')
