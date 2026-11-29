#!/usr/bin/env python3
"""Rewrite each record's licence field in data/provenance/fetch.jsonl to fetch.py's neutral public string.

Run only when no fetch is writing to the file. Keeps every other field and the record order."""
import json, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from fetch import public_licence  # noqa: E402

path = os.path.join(os.path.dirname(__file__), '..', 'data', 'provenance', 'fetch.jsonl')
recs = [json.loads(line) for line in open(path)]
changed = 0
for r in recs:
    new = public_licence(r)
    if r.get('licence') != new:
        r['licence'] = new
        changed += 1
tmp = path + '.tmp'
with open(tmp, 'w') as f:
    for r in recs:
        f.write(json.dumps(r) + '\n')
os.replace(tmp, path)
print(f'{len(recs)} records, {changed} licence fields rewritten')
