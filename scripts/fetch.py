#!/usr/bin/env python3
"""Fetch the data step's source files one at a time, hashing each.

Usage:
  python3 -I scripts/fetch.py --manifest FETCH.json --public-root data/raw --private-root PRIVATE/raw \
      --provenance data/provenance/fetch.jsonl [--private-provenance PRIVATE/fetch.jsonl] [--gate GATE.py] [--only ID ...]

FETCH.json is a list of objects: {"id", "component", "url", "target": "public"|"private", "licence",
"expected_bytes" (or null), "max_bytes" (optional cap)}. Each file lands in its own new, empty directory
<root>/<component>/<id>/. Public provenance records every file (public and private) by URL, time, size and
SHA-256; a private file's local path goes only to the private provenance log. The script never opens or
executes what it downloads. If --gate is given, it runs the gate before each file: exit 0 go, 10 wait 60 s
and retry (up to --max-wait-min), 20 stop.
"""
import argparse, datetime, hashlib, json, os, subprocess, sys, time

def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

def gate(cmd, add_mb, who, max_wait_min):
    if not cmd:
        return True
    waited = 0
    while True:
        rc = subprocess.run([sys.executable, '-I', cmd, '--add-mb', f'{add_mb:.1f}', '--who', who]).returncode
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
    a = ap.parse_args()
    items = json.load(open(a.manifest))
    if a.only:
        items = [i for i in items if i['id'] in set(a.only)]
    os.makedirs(os.path.dirname(a.provenance), exist_ok=True)
    done = 0
    for it in items:
        root = a.public_root if it['target'] == 'public' else a.private_root
        d = os.path.join(root, it['component'], it['id'])
        if os.path.exists(d) and os.listdir(d):
            print(f"skip {it['id']}: {d} already holds files")
            continue
        exp = it.get('expected_bytes') or 10_000_000
        cap = it.get('max_bytes') or max(int(exp * 1.5), 2_000_000)
        if not gate(a.gate, cap / 1e6, f"fetch:{it['id']}", a.max_wait_min):
            print(f"HELD at {it['id']}: gate refused; stopping"); break
        os.makedirs(d, exist_ok=True)
        name = os.path.basename(it['url'].split('?')[0].rstrip('/')) or 'index.html'
        out = os.path.join(d, name)
        t = now()
        p = subprocess.run(['curl', '-fsSL', '--max-time', '300', '--max-filesize', str(cap), '-o', out,
                            '-w', '%{http_code} %{url_effective} %{content_type}', it['url']],
                           capture_output=True, text=True)
        rec = {'id': it['id'], 'component': it['component'], 'url': it['url'], 'target': it['target'],
               'licence': it.get('licence', 'not stated'), 'fetched_at': t, 'curl_rc': p.returncode}
        if p.returncode == 0 and os.path.exists(out):
            code, eff, ctype = (p.stdout.split(' ', 2) + ['', '', ''])[:3]
            rec.update({'http_status': code, 'final_url': eff, 'content_type': ctype,
                        'bytes': os.path.getsize(out), 'sha256': sha256(out), 'file': name})
            done += 1
        else:
            rec['error'] = (p.stderr or p.stdout).strip()[:300]
            if os.path.exists(out):
                os.remove(out)
        with open(a.provenance, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        if a.private_provenance and it['target'] == 'private':
            os.makedirs(os.path.dirname(a.private_provenance), exist_ok=True)
            with open(a.private_provenance, 'a') as f:
                f.write(json.dumps({**rec, 'local_path': out}) + '\n')
        print(json.dumps({k: rec.get(k) for k in ('id', 'http_status', 'bytes', 'sha256', 'error')}))
    print(f'fetched {done} file(s)')

if __name__ == '__main__':
    main()
