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
    }
