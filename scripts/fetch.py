#!/usr/bin/env python3
"""Fetch the data step's source files one at a time, hashing each.

Usage:
  python3 -I scripts/fetch.py --manifest FETCH.json --public-root data/raw --private-root PRIVATE/raw \
      --provenance data/provenance/fetch.jsonl [--private-provenance PRIVATE/fetch.jsonl] [--gate GATE.py] [--only ID ...]

FETCH.json is a list of objects: {"id", "component", "url", "target": "public"|"private", "licence",
"expected_bytes" (or null), "max_bytes" (optional cap)}. Each file lands in its own new, empty directory
<root>/<component>/<id>/. Public provenance records every file (public and private) by URL, time, size and
SHA-256; a private file's local path goes only to the private provenance log. The script never opens or
executes what it downloads. Each file downloads to <name>.part and is renamed only after
curl succeeds, so an interrupted run leaves no partial file for a rerun to skip. If --gate is given, it runs the gate before each file: exit 0 go, 10 wait 60 s
and retry (up to --max-wait-min), 20 stop.
"""
import argparse, datetime, hashlib, json, os, subprocess, sys, time

PUBLIC_LICENCE = {
    'obr': 'Open Government Licence v3.0 (logos excluded)',
    'hmt': 'Crown copyright; terms as stated on gov.uk and in each edition',
    'boe-s3': 'Bank of England; terms at https://www.bankofengland.co.uk/legal',
    'boe-s4': 'Bank of England; terms at https://www.bankofengland.co.uk/legal',
    'boe-s5': 'Bank of England; terms at https://www.bankofengland.co.uk/legal',
    'ons-early': 'Crown copyright; archived ONS page (Open Government Licence v3.0 assumed)',
}
PUBLIC_LICENCE_BY_ID = {
    'fer-pkg-forecasts': 'MIT (repository LICENSE, Bank of England)',
    'fer-pkg-outturns': 'MIT (repository LICENSE, Bank of England)',
    'fanplot-cpiinternet-xls': 'third-party copy (CRAN package fanplot); the data are the Bank of England\'s',
}


def public_licence(item):
    """A neutral licence string for the public provenance log; manifest notes never reach it."""
    if item['id'] in PUBLIC_LICENCE_BY_ID:
        return PUBLIC_LICENCE_BY_ID[item['id']]
    c = item['component']
    if c in PUBLIC_LICENCE:
        return PUBLIC_LICENCE[c]
    if c.startswith('ons'):
        return 'Open Government Licence v3.0'
    return 'not stated'


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

def gate(cmd, add_mb, who, max_wait_min, line=None, peak_gb=None, budget_mb=None):
    if not cmd:
        return True
    extra = ((['--line', line] if line else []) + (['--peak-gb', str(peak_gb)] if peak_gb else [])
             + (['--budget-mb', str(budget_mb)] if budget_mb else []))
    waited = 0
    while True:
        rc = subprocess.run([sys.executable, '-I', cmd, '--add-mb', f'{add_mb:.1f}', '--who', who] + extra).returncode
        if rc == 0:
            return True
        if rc == 20 or waited >= max_wait_min:
            return False
        time.sleep(60)
        waited += 1

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--public-root', required=True)
    ap.add_argument('--private-root', required=True)
    ap.add_argument('--provenance', required=True)
    ap.add_argument('--private-provenance')
    ap.add_argument('--gate')
    ap.add_argument('--max-wait-min', type=int, default=30)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--sleep', type=float, default=0.0)
    ap.add_argument('--gate-line', choices=['small', 'full'])
    ap.add_argument('--gate-peak-gb', type=float)
    ap.add_argument('--gate-budget-mb', type=float, help="the gate's cap on the data roots' total size")
    ap.add_argument('--retries', type=int, default=4, help='extra tries after HTTP 429/5xx, backing off 60, 120, 240 s ...')
    a = ap.parse_args()
    items = json.load(open(a.manifest))
    if a.only:
        items = [i for i in items if i['id'] in set(a.only)]
    os.makedirs(os.path.dirname(a.provenance), exist_ok=True)
    done = 0
    for it in items:
        root = a.public_root if it['target'] == 'public' else a.private_root
        d = os.path.join(root, it['component'], it['id'])
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.endswith('.part'):
                    os.remove(os.path.join(d, f))  # an interrupted download; fetch again
        if os.path.exists(d) and os.listdir(d):
            print(f"skip {it['id']}: {d} already holds files")
            continue
        exp = it.get('expected_bytes') or 10_000_000
        cap = it.get('max_bytes') or max(int(exp * 1.5), 2_000_000)
        if not gate(a.gate, cap / 1e6, f"fetch:{it['id']}", a.max_wait_min, a.gate_line, a.gate_peak_gb,
                    a.gate_budget_mb):
            print(f"HELD at {it['id']}: gate refused; stopping"); break
        os.makedirs(d, exist_ok=True)
        name = it.get('filename') or os.path.basename(it['url'].split('?')[0].rstrip('/')) or 'index.html'
        out = os.path.join(d, name)
        part = out + '.part'
        tries = 0
        while True:
            t = now()
            p = subprocess.run(['curl', '-fsSL', '--max-time', '300', '--max-filesize', str(cap), '-o', part,
                                '-w', '%{http_code} %{url_effective} %{content_type}', it['url']],
                               capture_output=True, text=True)
            code = (p.stdout.split(' ', 1) + [''])[0]
            if p.returncode == 0 or tries >= a.retries or not (code == '429' or code.startswith('5')
                                                              or p.returncode in (7, 28, 35, 52, 56)):
                break
            if os.path.exists(part):
                os.remove(part)
            time.sleep(60 * 2 ** tries)
            tries += 1
        rec = {'id': it['id'], 'component': it['component'], 'url': it['url'], 'target': it['target'],
               'licence': public_licence(it), 'fetched_at': t, 'curl_rc': p.returncode,
               'retries': tries}
        if p.returncode == 0 and os.path.exists(part):
            os.replace(part, out)
            code, eff, ctype = (p.stdout.split(' ', 2) + ['', '', ''])[:3]
            rec.update({'http_status': code, 'final_url': eff, 'content_type': ctype,
                        'bytes': os.path.getsize(out), 'sha256': sha256(out), 'file': name})
            done += 1
        else:
            rec['error'] = ((p.stderr or '').strip() + ' ' + (p.stdout or '').strip()).strip()[:300]
            if os.path.exists(part):
                os.remove(part)
        with open(a.provenance, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        if a.private_provenance and it['target'] == 'private':
            os.makedirs(os.path.dirname(a.private_provenance), exist_ok=True)
            with open(a.private_provenance, 'a') as f:
                f.write(json.dumps({**rec, 'local_path': out}) + '\n')
        print(json.dumps({k: rec.get(k) for k in ('id', 'http_status', 'bytes', 'sha256', 'error')}))
        if a.sleep:
            time.sleep(a.sleep)
    print(f'fetched {done} file(s)')

if __name__ == '__main__':
    main()
