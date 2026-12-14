"""Checkpoint directories and registered records (REGISTRATION.md, On failure)."""

import fcntl
import json
import os

import pytest

from uprating_model import runs


def _summary(run, attempts, digest="a"):
    return {"provenance": {"code": {"commit": "x", "digest": digest}}, "run": run,
            "attempts": [{"attempt": a} for a in attempts]}


def test_identity_ignores_commit_and_tree_status():
    a = {"code": {"commit": "1", "uncommitted_changes": False, "digest": "d"}, "inputs": {"digest": "i"}}
    b = {"code": {"commit": "2", "uncommitted_changes": True, "digest": "d"}, "inputs": {"digest": "i"}}
    assert runs.identity(a) == runs.identity(b)
    assert runs.identity(a) != runs.identity({**a, "inputs": {"digest": "j"}})


def test_publish_keeps_every_attempt(tmp_path):
    record = tmp_path / "sbc.json"
    runs.publish(record, _summary("r", [0]), tmp_path, True)
    runs.publish(record, _summary("r", [0, 1]), tmp_path, True)
    with pytest.raises(ValueError, match="reports attempts"):
        runs.publish(record, _summary("r", [0]), tmp_path, True)
    with pytest.raises(ValueError, match="another checkpoint directory"):
        runs.publish(record, _summary("s", [0, 1]), tmp_path, True)
    # A change of identity reruns everything and replaces the record.
    runs.publish(record, _summary("s", [0], digest="b"), tmp_path, True)
    assert json.loads(record.read_text())["run"] == "s"
    assert runs.publish(record, _summary("t", [0]), tmp_path, False) == tmp_path / "summary.json"
    assert json.loads(record.read_text())["run"] == "s"
    assert not list(tmp_path.glob("*.tmp"))


def test_validation_attempts_are_pairs():
    summary = {"checks": {"1": {"attempts": [{"attempt": 0}, {"attempt": 1}]},
                          "3": {"attempts": [{"attempt": 0}]}}}
    assert runs.attempts(summary) == {("1", 0), ("1", 1), ("3", 0)}


def test_claim_recovers_from_an_interrupted_marker_and_refuses_a_second_run(tmp_path):
    root = tmp_path / "repo"
    out = tmp_path / "out"
    out.mkdir()
    (out / "RUN.json.abc.tmp").write_text("{")
    run = runs.claim(out, "sbc", {"code": {"digest": "d"}}, root)
    assert runs.claim(out, "sbc", {"code": {"commit": "other", "digest": "d"}}, root) == run
    busy = tmp_path / "busy"
    busy.mkdir()
    fd = os.open(busy / runs.LOCK, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        with pytest.raises(ValueError, match="another run"):
            runs.claim(busy, "sbc", {}, root)
    finally:
        os.close(fd)
