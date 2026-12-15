"""Checkpoint integrity and publication (REGISTRATION.md, Outputs and On failure)."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from uprating_model import records


def test_canonical_seal():
    row = {"seed": [95, 0], "arm": "A0"}
    expected = hashlib.sha256(b'{"arm":"A0","seed":[95,0]}').hexdigest()
    assert records.digest(row) == expected
    sealed = records.seal(row)
    assert "sha256" not in row
    assert sealed == {**row, "sha256": expected}
    assert records.seal({**row, "sha256": "stale"}) == sealed
    with pytest.raises(ValueError):
        records.seal({"stat": np.nan})


def test_verified_load(tmp_path):
    path = tmp_path / "fits" / "2010.json"
    row = {"origin": 2010, "passed": True}
    sealed = records.write(path, row)
    assert path.stat().st_mode & 0o777 == 0o644
    assert records.load(path) == sealed == records.seal(row)
    for invalid in (row, {**sealed, "passed": False}, [], None):
        path.write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError, match="checksum mismatch"):
            records.load(path)


def test_array_hash_covers_npy_bytes(tmp_path):
    path = tmp_path / "paths" / "2010.pairs.npy"
    array = np.arange(12, dtype=">f8").reshape(3, 4).T
    checksum = records.write_array(path, array)
    assert path.stat().st_mode & 0o777 == 0o644
    assert checksum == records.sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    stored = np.load(path, allow_pickle=False)
    assert stored.dtype.str == "<f8" and stored.flags.c_contiguous
    np.testing.assert_array_equal(stored, array)
    assert records.write_array(path, stored.copy()) == checksum


def test_bytes_reach_the_disk_before_the_rename(tmp_path, monkeypatch):
    """A power loss must not leave a sealed name on an empty file (Outputs)."""
    steps, replace = [], Path.replace
    monkeypatch.setattr(records.os, "fsync", lambda fd: steps.append("sync"))
    monkeypatch.setattr(Path, "replace", lambda a, b: steps.append("rename") or replace(a, b))
    records.write(tmp_path / "fit.json", {"passed": True})
    records.write_array(tmp_path / "fit.npy", np.zeros(3))
    assert steps == ["sync", "rename"] * 2


def test_array_hash_without_file():
    """Changing the draw block size must leave the w digest intact (Forecast draws)."""
    array = np.arange(70, dtype=">f8").reshape(10, 7).T
    expected = hashlib.sha256(array.astype("<f8").tobytes()).hexdigest()
    for n in (1, 3, 7):
        assert records.array_sha256(array[i:i+n] for i in range(0, len(array), n)) == expected


@pytest.mark.parametrize("name,write,value", [
    ("fit.json", records.write, {"passed": False}),
    ("fit.npy", records.write_array, np.zeros((2, 4))),
])
def test_interrupted_replace(tmp_path, monkeypatch, name, write, value):
    path = tmp_path / name
    path.write_bytes(b"previous")

    def interrupt(temp, target):
        assert target == path and temp.parent == path.parent
        assert temp.stat().st_size > 0
        raise OSError("interrupted")

    monkeypatch.setattr(Path, "replace", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        write(path, value)
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]
