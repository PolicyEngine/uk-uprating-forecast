"""Verify the pinned import before reading data (REGISTRATION.md, Software and seeds)."""

import hashlib
import os
import subprocess
from pathlib import Path

TRIPLE_LOCK_HEAD = "87bb3894d647b592a494ad8fc3a0e46e122e0a9d"


def triple_lock_src() -> Path:
    """Require an explicit source directory (REGISTRATION.md, Software and seeds)."""
    src = os.environ.get("UPRATING_TRIPLE_LOCK_SRC")
    if not src:
        raise RuntimeError("Set UPRATING_TRIPLE_LOCK_SRC to the pinned source directory")
    return Path(src).expanduser().resolve(strict=True)


PINNED_PATHS = ("src", "scripts", "data")
"""The pinned checkout's code and data, which must match 87bb389 exactly."""


def check_triple_lock() -> dict[str, str]:
    """Check and record the imported file, HEAD and a clean tree (REGISTRATION.md, Software and seeds).

    B1's builders and stored draws must be those at 87bb389, so any local change
    to the checkout's code or data, staged, unstaged or untracked, stops the run.
    """
    src = triple_lock_src()
    import triple_lock

    path = Path(triple_lock.__file__).resolve(strict=True)
    if not path.is_relative_to(src):
        raise AssertionError(f"Imported {path} outside UPRATING_TRIPLE_LOCK_SRC ({src})")
    head = subprocess.check_output(
        ["git", "-C", str(path.parent), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != TRIPLE_LOCK_HEAD:
        raise AssertionError(f"Unexpected triple_lock HEAD {head}, expected {TRIPLE_LOCK_HEAD}")
    changes = subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(src.parent), "status", "--porcelain",
         "--untracked-files=all", "--", *PINNED_PATHS], text=True
    )
    if changes.strip():
        raise AssertionError(f"The pinned checkout has local changes:\n{changes}")
    return {"file": str(path), "head": head, "module": path.relative_to(src.parent).as_posix()}


def check_package(root) -> None:
    """Require that uprating_model is imported from root/src (REGISTRATION.md, On failure)."""
    import uprating_model

    package = Path(uprating_model.__file__).resolve().parent
    if package != (Path(root) / "src" / "uprating_model").resolve():
        raise AssertionError(f"uprating_model imported from {package}, not {root}/src")


def _digest(root, paths) -> str:
    root = Path(root)
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def code_digest(root) -> str:
    """SHA-256 of the fitting code as it stands, committed or not (REGISTRATION.md, On failure).

    Covers every .py file under src/ and scripts/, by relative path and content, so a resumed
    run never reuses fits made by different code at the same commit.
    """
    root = Path(root)
    return _digest(root, [*(root / "src").rglob("*.py"), *(root / "scripts").rglob("*.py")])


INPUT_DIRS = ("data/dates", "data/compiled")
"""The data step's inputs that the fits and gates read."""


def inputs_digest(root) -> str:
    """SHA-256 of every file under the input directories (REGISTRATION.md, On failure)."""
    root = Path(root)
    return _digest(root, [p for d in INPUT_DIRS for p in (root / d).rglob("*") if p.is_file()])


def check_worker(root, code, data) -> None:
    """Refuse to fit in a worker whose code or inputs differ from the parent's record."""
    check_package(root)
    if code_digest(root) != code or inputs_digest(root) != data:
        raise AssertionError("worker code or inputs differ from the run's provenance")
