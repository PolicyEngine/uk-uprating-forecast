"""Checkpoint integrity and publication (REGISTRATION.md, Outputs and On failure)."""

import hashlib
import io
import json
import os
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
    """A power loss must not leave a sealed name on an empty or private file (Outputs)."""
    steps, replace = [], Path.replace

    def sync(fd):
        stat = os.fstat(fd)
        steps.append((stat.st_size, stat.st_mode & 0o777))

    def rename(temp, target):
        steps.append((temp.stat().st_size, "renamed"))
        return replace(temp, target)

    monkeypatch.setattr(records.os, "fsync", sync)
    monkeypatch.setattr(Path, "replace", rename)
    for name, write, value in (("fit.json", records.write, {"passed": True}),
                               ("fit.npy", records.write_array, np.zeros(3))):
        write(tmp_path / name, value)
        size = (tmp_path / name).stat().st_size
        # The whole file is written and readable before the sync, and the sync precedes the rename.
        assert size > 0 and steps == [(size, 0o644), (size, "renamed")]
        steps.clear()


def test_cleanup_keeps_the_first_error(tmp_path, monkeypatch):
    """Report the write that failed, not the tidying after it (REGISTRATION.md, On failure)."""
    def fail(message):
        def raiser(*args, **kwargs):
            raise OSError(message)
        return raiser

    monkeypatch.setattr(records.os, "fsync", fail("no space"))
    monkeypatch.setattr(Path, "unlink", fail("no such file"))
    with pytest.raises(OSError, match="no space"):
        records.write(tmp_path / "fit.json", {"passed": True})
    assert not (tmp_path / "fit.json").exists()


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


def test_temporaries_carry_a_reserved_name(tmp_path, monkeypatch):
    """Cleanup may remove only what a killed write of ours left (REGISTRATION.md, On failure)."""
    seen = []
    replace = Path.replace

    def rename(temp, target):
        seen.append(temp.name)
        return replace(temp, target)

    monkeypatch.setattr(Path, "replace", rename)
    records.write(tmp_path / "a.json", {"passed": True})
    records.write_array(tmp_path / "a.npy", np.zeros(2))
    assert len(seen) == 2 and all(records.is_temporary(name) for name in seen)
    for name in ("notes.tmp", "tmpabc.tmp", "a.json", ".partial-x.json", "RUN.json.tmp",
                 "x/RUN.json.abc.txt"):
        assert not records.is_temporary(tmp_path / name)
    assert records.is_temporary(tmp_path / "RUN.json.abc123.tmp")
    assert records.is_temporary(tmp_path / f"{records.TEMP_PREFIX}abc.tmp")


def test_returned_hashes_describe_the_bytes_written(tmp_path, monkeypatch):
    """A file swapped just after the rename must not lend the record its hash (Outputs)."""
    replace = Path.replace

    def swap(temp, target):
        result = replace(temp, target)
        Path(target).write_bytes(b"swapped")
        return result

    monkeypatch.setattr(Path, "replace", swap)
    array = np.arange(4.0)
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    assert records.write_array(tmp_path / "a.npy", array) == hashlib.sha256(buffer.getvalue()).hexdigest()
    sealed, digest = records.write_sealed(tmp_path / "a.json", {"passed": True})
    text = json.dumps(sealed, sort_keys=True, indent=1, allow_nan=False) + "\n"
    assert digest == hashlib.sha256(text.encode()).hexdigest() != records.sha256(tmp_path / "a.json")
