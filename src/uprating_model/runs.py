"""Checkpoint directories and the registered records (REGISTRATION.md, On failure and Outputs).

Fits are interchangeable only under one identity: the fitting code's and the
inputs' digests, the pinned checkout, the runtime and, for SBC, the conditioning
observations. The commit and tree status are kept as metadata, so a commit that
changes no fitting code or input neither blocks a resume nor permits a rerun.

A checkpoint directory belongs to one runner and one identity, carries a run id,
and lies outside everything the identity digests. A registered record in data/
is written only from a complete run. Under an unchanged identity it may be
replaced only from the directory that wrote it and only by a record that keeps
every attempt it reported, so "the record reports both runs"; after a change of
identity a complete rerun replaces it ("every check reruns").
"""

import fcntl
import hashlib
import json
import os
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

PROTECTED = ("src", "scripts", "tests", "data")
MARKER = "RUN.json"
LOCK = ".lock"
_HELD = {}


def identity(provenance):
    """The parts of a run's provenance that make two fits interchangeable."""
    provenance = provenance or {}
    ident = {key: provenance[key] for key in ("inputs", "triple_lock", "software", "conditioning")
             if key in provenance}
    ident["code"] = (provenance.get("code") or {}).get("digest")
    return ident


def write(path, record):
    """Publish only complete JSON files, through a temporary file of the writer's own."""
    path = Path(path)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(record, indent=1, allow_nan=False) + "\n")
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def _lock(path, wait):
    """An exclusive lock on path, held until released or the process ends."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except BlockingIOError:
        os.close(fd)
        raise ValueError(f"another run is using {Path(path).parent}") from None
    return fd


def claim(out, runner, provenance, root):
    """Bind a checkpoint directory to one runner and identity before any fit; return its run id."""
    out, root = Path(out).resolve(), Path(root).resolve()
    for name in PROTECTED:
        if out.is_relative_to(root / name):
            raise ValueError(f"--out must lie outside {name}/, which the run's record covers")
    out.mkdir(parents=True, exist_ok=True)
    if out not in _HELD:
        _HELD[out] = _lock(out / LOCK, wait=False)
    marker = out / MARKER
    expected = {"runner": runner, "identity": identity(provenance)}
    if marker.exists():
        record = json.loads(marker.read_text(encoding="utf-8"))
        if record["runner"] != runner:
            raise ValueError(f"{out} belongs to the {record['runner']} runner; use a fresh --out directory")
        if record["identity"] != expected["identity"]:
            raise ValueError(f"provenance changed: {out} holds fits from other code, inputs or "
                             "conditioning data; use a fresh --out directory")
        return record["run"]
    # No fit is written before the marker, so only temporary files can precede it.
    if any(p.name != LOCK and not p.name.endswith(".tmp") for p in out.iterdir()):
        raise ValueError(f"{out} is not empty and holds no {MARKER}; use a fresh --out directory")
    run = uuid.uuid4().hex
    write(marker, {**expected, "run": run})
    return run


def attempts(summary):
    """The attempts a record reports: SBC's numbers, or (check, attempt) pairs for validation."""
    if "checks" in summary:
        return {(check, a["attempt"]) for check, c in summary["checks"].items() for a in c["attempts"]}
    return {a["attempt"] for a in summary.get("attempts", [])}


@contextmanager
def _guarded(path):
    """Serialise every check-then-replace of one registered record."""
    name = hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()[:16]
    fd = _lock(Path(tempfile.gettempdir()) / f"uprating-{name}.lock", wait=True)
    try:
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def publish(path, summary, out, registered):
    """Write the registered record, or the run's own summary in --out; return the path written.

    An incomplete run or a subset writes summary.json in --out. A complete run is
    refused if, under the same identity, the record came from another directory or
    reported an attempt this run does not.
    """
    path = Path(path)
    if not registered:
        local = Path(out) / "summary.json"
        write(local, summary)
        return local
    with _guarded(path):
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if identity(old.get("provenance")) == identity(summary["provenance"]):
                if old.get("run") != summary.get("run"):
                    raise ValueError(f"{path.name} was written from another checkpoint directory with the "
                                     "same code and inputs; resume that directory instead")
                if not attempts(old) <= attempts(summary):
                    raise ValueError(f"{path.name} reports attempts this run does not; resume the "
                                     "directory that holds them")
        write(path, summary)
    return path
