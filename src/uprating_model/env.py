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


def check_triple_lock() -> dict[str, str]:
    """Check and record the imported file and HEAD (REGISTRATION.md, Software and seeds)."""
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
    return {"file": str(path), "head": head, "module": str(path.relative_to(src.parent))}


def code_digest(root) -> str:
    """SHA-256 of the fitting code as it stands, committed or not (REGISTRATION.md, On failure).

    Covers every .py file under src/ and scripts/, by relative path and content, so a resumed
    run never reuses fits made by different code at the same commit.
    """
    root = Path(root)
    digest = hashlib.sha256()
    for path in sorted([*(root / "src").rglob("*.py"), *(root / "scripts").glob("*.py")]):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()
