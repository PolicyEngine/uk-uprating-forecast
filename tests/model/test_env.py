"""Import isolation and provenance (REGISTRATION.md, Software and seeds)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from uprating_model import env


def test_explicit_source_required(monkeypatch):
    monkeypatch.delenv("UPRATING_TRIPLE_LOCK_SRC", raising=False)
    with pytest.raises(RuntimeError, match="UPRATING_TRIPLE_LOCK_SRC"):
        env.check_triple_lock()


def test_wrong_import(monkeypatch):
    monkeypatch.setenv("UPRATING_TRIPLE_LOCK_SRC", str(Path(env.__file__).parent))
    monkeypatch.setitem(sys.modules, "triple_lock", SimpleNamespace(__file__=__file__))
    with pytest.raises(AssertionError, match="outside"):
        env.check_triple_lock()


def test_wrong_revision(monkeypatch):
    monkeypatch.setenv("UPRATING_TRIPLE_LOCK_SRC", str(Path(__file__).parent))
    monkeypatch.setitem(sys.modules, "triple_lock", SimpleNamespace(__file__=__file__))
    monkeypatch.setattr(env.subprocess, "check_output", lambda *a, **kw: "0" * 40)
    with pytest.raises(AssertionError, match="HEAD"):
        env.check_triple_lock()


def test_pinned_import(triple_lock):
    assert json.loads(json.dumps(triple_lock)) == {
        "file": str(env.triple_lock_src() / "triple_lock" / "__init__.py"),
        "head": "87bb3894d647b592a494ad8fc3a0e46e122e0a9d",
        "module": "src/triple_lock/__init__.py",
    }


def test_code_digest_tracks_content(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    first = env.code_digest(tmp_path)
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    assert env.code_digest(tmp_path) != first
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    assert env.code_digest(tmp_path) == first


def test_dirty_pinned_checkout(monkeypatch):
    """B1's builders and stored draws must be those at 87bb389 (REGISTRATION.md, Checks before any fit)."""
    monkeypatch.setenv("UPRATING_TRIPLE_LOCK_SRC", str(Path(__file__).parent))
    monkeypatch.setitem(sys.modules, "triple_lock", SimpleNamespace(__file__=__file__))
    commands = []

    def output(cmd, **kwargs):
        commands.append(cmd)
        return env.TRIPLE_LOCK_HEAD if "rev-parse" in cmd else " M data/b1/sensitivity.json\n"

    monkeypatch.setattr(env.subprocess, "check_output", output)
    with pytest.raises(AssertionError, match="local changes"):
        env.check_triple_lock()
    status = commands[-1]
    assert "--no-optional-locks" in status and "--untracked-files=all" in status
    assert status[-3:] == list(env.PINNED_PATHS)


def test_package_must_come_from_this_checkout(tmp_path):
    root = Path(env.__file__).resolve().parents[2]
    env.check_package(root)
    with pytest.raises(AssertionError, match="not"):
        env.check_package(tmp_path)


def test_inputs_digest_and_worker_check(tmp_path):
    for d in env.INPUT_DIRS:
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "src").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "data/dates/vintage_needed.csv").write_text("a\n1\n")
    first = env.inputs_digest(tmp_path)
    (tmp_path / "data/dates/vintage_needed.csv").write_text("a\n2\n")
    assert env.inputs_digest(tmp_path) != first
    (tmp_path / "data/unit-tests.json").write_text("{}")  # outputs are not inputs
    second = env.inputs_digest(tmp_path)
    (tmp_path / "data/unit-tests.json").write_text("[]")
    assert env.inputs_digest(tmp_path) == second
    root = Path(env.__file__).resolve().parents[2]
    env.check_worker(root, env.code_digest(root), env.inputs_digest(root))
    with pytest.raises(AssertionError, match="differ"):
        env.check_worker(root, env.code_digest(root), first)
    with pytest.raises(AssertionError, match="differ"):
        env.check_worker(root, "0" * 64, env.inputs_digest(root))
