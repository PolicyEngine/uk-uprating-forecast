import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cells():
    return list(csv.DictReader(open(ROOT / 'data' / 'signal_family.csv')))


def test_the_committed_list_is_what_the_script_derives(tmp_path):
    before = (ROOT / 'data' / 'signal_family.csv').read_bytes()
    subprocess.run([sys.executable, str(ROOT / 'scripts' / 'signal_family.py')], check=True, capture_output=True)
    assert (ROOT / 'data' / 'signal_family.csv').read_bytes() == before


def test_cell_counts():
    n = {}
    for r in cells():
        n[r['signal']] = n.get(r['signal'], 0) + 1
    assert n == {'S1': 52, 'S2': 50, 'S3': 24, 'S4': 26, 'S5': 52}


def test_every_cell_covers_a_variable_within_the_registered_horizons():
    hs = {'S1': {1, 2, 3, 4}, 'S2': {1, 2, 3, 4}, 'S3': {2, 3, 4}, 'S4': {1, 2}, 'S5': {1, 2, 3, 4}}
    for r in cells():
        assert r['cpi'] == '1' or r['earnings'] == '1'
        assert int(r['h']) in hs[r['signal']]
        assert int(r['target_year']) == int(r['origin']) + int(r['h']) <= 2026
    assert all(r['earnings'] == '0' for r in cells() if r['signal'] == 'S3')
