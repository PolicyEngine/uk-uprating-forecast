#!/usr/bin/env python3
"""Run the B1 sampler checks (REGISTRATION.md, Checks before any fit).

Use --out DIR, outside the repository's src/, scripts/, tests/ and data/, for the
resumable fit records and draws. After review, use --attempt 1 with the same
directory to rerun failed checks. A code change requires a fresh directory and a
full rerun. An incomplete run writes summary.json in --out. A complete run writes
data/validation.json, covering every attempt, and is refused if that record,
under the same code and inputs, came from another directory or reports an
attempt this run does not.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

# Set these before importing numpy here and in spawned workers.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import scipy

from uprating_model import env, runs, validation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "validation.json"


def _provenance():
    """Identify the two repositories, inputs and runtime (REGISTRATION.md, Software and seeds)."""
    env.check_package(ROOT)
    tl = env.check_triple_lock()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src", "scripts", "tests"], cwd=ROOT, text=True
    )
    return {
        "code": {"commit": commit, "uncommitted_changes": bool(dirty),
                 "digest": env.code_digest(ROOT)},
        "inputs": {"digest": env.inputs_digest(ROOT)},
        "triple_lock": {"head": tl["head"], "module": tl.get("module")},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__},
    }


def _write(path, record):
    """Publish complete JSON atomically (REGISTRATION.md, Outputs)."""
    runs.write(path, record)


def _path(out, check, origin, attempt):
    """One completion marker per validation seed (REGISTRATION.md, Software and seeds)."""
    return out / f"{check}-{origin}-a{attempt}.json"


def _run(out, job, provenance):
    """Write the draws before the fit record (REGISTRATION.md, Outputs)."""
    path = _path(out, *job)
    record = validation.fit_registered(*job, path.with_suffix(".npy"))
    _write(path, {**record, "provenance": provenance})
    return record


def _completed(out, provenance):
    """Resume verified fits from either attempt (REGISTRATION.md, Checks before any fit)."""
    records = {}
    for check, origins in validation.ORIGINS.items():
        for origin in origins:
            for attempt in (0, 1):
                job = check, origin, attempt
                path = _path(out, *job)
                if not path.exists():
                    continue
                record = json.loads(path.read_text(encoding="utf-8"))
                if runs.identity(record.pop("provenance")) != runs.identity(provenance):
                    raise ValueError(f"Provenance changed since {path.name}. Use a fresh --out directory.")
                if (record["check"], record["origin"], record["attempt"]) != job:
                    raise ValueError(f"Wrong fit in {path.name}")
                digest = hashlib.sha256(path.with_suffix(".npy").read_bytes()).hexdigest()
                if digest != record["draws_sha256"]:
                    raise ValueError(f"Draws disagree with {path.name}")
                records[job] = record
    for check in {c for c, _, a in records if a == 1}:
        first = _status(records, check, 0)
        if not first["complete"] or first["passed"]:
            raise ValueError(f"Missing failed attempt 0 for check {check}")
    return records


def _status(records, check, attempt):
    """Require the entire check, including all origins (REGISTRATION.md, Checks before any fit)."""
    fits = [r for (c, _, a), r in records.items() if c == check and a == attempt]
    count = sum(len(r["comparisons"]) for r in fits)
    complete = len(fits) == len(validation.ORIGINS[check]) and count == {1: 39, 2: 42, 3: 182}[check]
    return {"attempt": attempt, "complete": complete, "n_comparisons": count,
            "passed": complete and all(r["passed"] for r in fits)}


def _summary(records, provenance):
    """Report both runs and judge the latest attempt (REGISTRATION.md, Checks before any fit)."""
    checks = {}
    for check in validation.ORIGINS:
        tried = sorted({a for c, _, a in records if c == check})
        checks[str(check)] = {**_status(records, check, tried[-1] if tried else 0),
                              "attempts": [_status(records, check, a) for a in tried]}
    return {
        "passed": all(c["passed"] for c in checks.values()),
        "complete": all(c["complete"] for c in checks.values()),
        "n_comparisons": sum(c["n_comparisons"] for c in checks.values()),
        "checks": checks, "provenance": provenance,
        "fits": [records[job] for job in sorted(records)],
    }


def main(argv=None):
    """Dispatch missing fits and write data/validation.json (REGISTRATION.md, Outputs)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checks", type=int, nargs="+", choices=tuple(validation.ORIGINS))
    parser.add_argument("--attempt", type=int, choices=(0, 1), default=0)
    parser.add_argument("--workers", type=int, default=4, help="worker processes (capped at 4)")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")

    provenance = _provenance()
    run = runs.claim(args.out, "validation", provenance, ROOT)
    records = _completed(args.out, provenance)
    eligible = set(validation.ORIGINS)
    if args.attempt == 1:
        first = {c: _status(records, c, 0) for c in eligible}
        eligible = {c for c, status in first.items() if status["complete"] and not status["passed"]}
        if not eligible or (args.checks and not set(args.checks) <= eligible):
            parser.error("attempt 1 requires a completed, failed attempt 0 for each requested check")
    checks = sorted(set(args.checks or eligible))
    jobs = [(c, o, args.attempt) for c in checks for o in validation.ORIGINS[c]
            if (c, o, args.attempt) not in records]
    if jobs:
        with ProcessPoolExecutor(
            max_workers=min(4, args.workers, len(jobs)),
            initializer=env.check_worker,
            initargs=(str(ROOT), provenance["code"]["digest"], provenance["inputs"]["digest"]),
        ) as pool:
            pending = {pool.submit(_run, args.out, job, provenance): job for job in jobs}
            for future in as_completed(pending):
                job = pending[future]
                result = records[job] = future.result()
                passed = sum(c["passed"] for c in result["comparisons"])
                print(f"{_path(args.out, *job).stem}  kept {result['kept']}  "
                      f"{passed}/{len(result['comparisons'])} passed", flush=True)
    summary = {**_summary(records, provenance), "run": run}
    print(f"wrote {runs.publish(OUT, summary, args.out, summary['complete'])}")
    return 0 if all(summary["checks"][str(c)]["passed"] for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
