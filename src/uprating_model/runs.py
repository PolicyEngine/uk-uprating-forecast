"""Checkpoint directories and the registered records (REGISTRATION.md, On failure and Outputs).

A checkpoint directory belongs to one runner and one provenance, and lies outside
everything the run's record digests. A registered record in data/ is written only
from a complete run, and never replaced by one that reports fewer attempts under
the same provenance, so "the record reports both runs".
"""

import json
from pathlib import Path

PROTECTED = ("src", "scripts", "tests", "data")
MARKER = "RUN.json"


def write(path, record):
    """Publish only complete JSON files (REGISTRATION.md, Outputs)."""
    path = Path(path)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def claim(out, runner, provenance, root):
    """Bind a checkpoint directory to one runner and provenance before any fit."""
    out, root = Path(out).resolve(), Path(root).resolve()
    for name in PROTECTED:
        if out.is_relative_to(root / name):
            raise ValueError(f"--out must lie outside {name}/, which the run's record covers")
    out.mkdir(parents=True, exist_ok=True)
    marker = out / MARKER
    record = {"runner": runner, "provenance": provenance}
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8")) != record:
            raise ValueError(f"provenance changed: {out} holds fits from another runner, code or "
                             "inputs; use a fresh --out directory")
    elif any(out.iterdir()):
        raise ValueError(f"{out} is not empty and holds no {MARKER}; use a fresh --out directory")
    else:
        write(marker, record)


def _attempts(summary):
    """How many attempts a record reports, over SBC's list or each validation check's."""
    return len(summary.get("attempts", [])) + sum(
        len(check.get("attempts", [])) for check in summary.get("checks", {}).values())


def publish(path, summary, out, registered):
    """Write the registered record, or the run's own summary in --out (REGISTRATION.md, Outputs).

    Returns the path written.
    """
    path = Path(path)
    if not registered:
        local = Path(out) / "summary.json"
        write(local, summary)
        return local
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("provenance") == summary["provenance"] and _attempts(old) > _attempts(summary):
            raise ValueError(f"{path.name} already reports more attempts from the same code and "
                             "inputs; resume that run's --out directory instead")
    write(path, summary)
    return path
