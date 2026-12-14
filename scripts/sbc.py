#!/usr/bin/env python3
"""Run simulation-based calibration (REGISTRATION.md, Checks before any fit).

Run with PYTHONPATH=src:$UPRATING_TRIPLE_LOCK_SRC and --out pointing to the
replication directory, outside the repository's src/, scripts/, tests/ and data/.
Repeat the command to resume. An incomplete run or a subset writes summary.json
in --out. A complete run of the full registered configuration writes
data/sbc.json, and is refused if that record, under the same code and inputs,
came from another directory or reports an attempt this run does not.
Exit 1 if any requested group fails its checks.
"""

import os

# Spawned workers inherit these limits before they import numpy.
if __name__ in ("__main__", "__mp_main__"):
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import argparse
import json
import multiprocessing
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy

from uprating_model import env, inputs, runs, sbc, seeds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sbc.json"
MAX_WORKERS = 4


def _arguments(argv):
    """Select the requested subset (REGISTRATION.md, Checks before any fit)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=sbc.ARMS, default=sbc.ARMS)
    parser.add_argument("--origins", type=int, nargs="+", choices=sbc.ORIGINS, default=sbc.ORIGINS)
    parser.add_argument("--reps", type=int, default=sbc.REPS)
    parser.add_argument("--attempt", type=int, choices=(0, 1), default=0)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = parser.parse_args(argv)
    if not 1 <= args.reps <= sbc.REPS:
        parser.error(f"--reps must be between 1 and {sbc.REPS}")
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.workers = min(MAX_WORKERS, args.workers)
    return args


def _provenance():
    """Check the pinned import and record code, inputs and versions (REGISTRATION.md, Software and seeds).

    The conditioning pair s(1993) of each origin is part of the record, so a
    resumed run never mixes replications conditioned on different observations.
    """
    env.check_package(ROOT)
    triple_lock = env.check_triple_lock()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src", "scripts", "tests"], cwd=ROOT, text=True
    )
    return {
        "code": {"commit": commit.strip(), "uncommitted_changes": bool(dirty),
                 "digest": env.code_digest(ROOT)},
        "inputs": {"digest": env.inputs_digest(ROOT)},
        "conditioning": {str(origin): _initial(origin).tolist() for origin in sbc.ORIGINS},
        "triple_lock": {"head": triple_lock["head"], "module": triple_lock.get("module")},
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }


def _initial(origin):
    """Keep only the conditioning pair (REGISTRATION.md, Checks before any fit)."""
    data = inputs.arm_data(origin, "as_published")
    if data["s"].shape != (origin - 1993, 2):
        raise ValueError(f"unexpected history length at origin {origin}")
    return data["s"][0].copy()


def _write(path, record):
    """Publish only complete JSON files (REGISTRATION.md, Outputs)."""
    runs.write(path, record)


def _attempt_one_started(out):
    """Whether any SBC attempt-1 replication is saved (REGISTRATION.md, On failure)."""
    return any(any(out.glob(f"{arm}-*-a1.json")) for arm in sbc.ARMS)


def _read(path, arm, origin, r, attempt, provenance=None):
    """Check the saved seed, chain lengths and code (REGISTRATION.md, Checks before any fit).

    A replication fitted by other code is never reused: after a code change every
    check reruns, so it needs a fresh --out directory.
    """
    row = json.loads(path.read_text(encoding="utf-8"))
    identity = row["arm"], row["origin"], row["replication"], row["attempt"]
    if identity != (arm, origin, r, attempt) or row["seed"] != seeds.sbc(*identity):
        raise ValueError(f"wrong SBC replication in {path.name}")
    kept = sbc.KEPT * (4 if row["rerun"] else 1)
    if (row["adapt"], row["kept"], row["thin"]) != (sbc.ADAPT, kept, 1):
        raise ValueError(f"wrong SBC chain lengths in {path.name}")
    if provenance is not None and runs.identity(row.get("provenance")) != runs.identity(provenance):
        raise ValueError(f"provenance of {path.name} differs; use a fresh --out directory")
    return row


def _scan(args, provenance, attempt):
    """Saved replications of one attempt and the missing ones (REGISTRATION.md, Outputs)."""
    groups = {(arm, origin): [] for arm in args.arms for origin in args.origins}
    pending = {}
    for arm, origin in groups:
        for r in range(args.reps):
            path = args.out / f"{arm}-{origin}-{r}-a{attempt}.json"
            if path.exists():
                groups[arm, origin].append(_read(path, arm, origin, r, attempt, provenance))
            else:
                pending[arm, origin, r] = path
    return groups, pending


def _full(args):
    """Whether this is the registered configuration (REGISTRATION.md, Checks before any fit)."""
    return (args.reps, set(args.arms), set(args.origins)) == (sbc.REPS, set(sbc.ARMS), set(sbc.ORIGINS))


def _summary(args, groups, attempt):
    """Judge one attempt; only a full run gives a verdict (REGISTRATION.md, Checks before any fit)."""
    results = {}
    for (arm, origin), rows in groups.items():
        rows.sort(key=lambda row: row["replication"])
        results[f"{arm}/{origin}"] = sbc.gate(arm, rows)
    complete = _full(args) and all(len(rows) == args.reps for rows in groups.values())
    passed = all(result["passed"] for result in results.values())
    return {"attempt": attempt, "complete": complete,
            "passed": passed if complete else None, "groups": results}


def _run(args, provenance):
    """Resume, run and judge, keeping both attempts (REGISTRATION.md, Checks before any fit).

    Attempt 1 is the one registered rerun: it needs a complete, failed attempt 0
    from the same code in the same directory, and the record reports both runs.
    """
    run = runs.claim(args.out, "sbc", provenance, ROOT)
    earlier = []
    if args.attempt == 0 and _attempt_one_started(args.out):
        raise ValueError("attempt 1 has started in this directory; resume it with --attempt 1")
    if args.attempt == 1:
        if not _full(args):
            raise ValueError("attempt 1 reruns the whole check")
        first, missing = _scan(args, provenance, 0)
        if missing:
            raise ValueError("attempt 1 needs a complete attempt 0 in the same --out directory")
        first = _summary(args, first, 0)
        if first["passed"]:
            raise ValueError("attempt 0 passed; there is nothing to rerun")
        earlier.append(first)

    groups, pending = _scan(args, provenance, args.attempt)

    def collect(row):
        key = row["arm"], row["origin"]
        groups[key].append(row)
        n = len(groups[key])
        if n % 20 == 0:
            print(f"{key[0]} {key[1]}  {n}/{args.reps}", flush=True)

    if pending:
        initial = {o: np.array(provenance["conditioning"][str(o)]) for o in sorted({o for _, o, _ in pending})}
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(pending)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=env.check_worker,
            initargs=(str(ROOT), provenance["code"]["digest"], provenance["inputs"]["digest"]),
        ) as pool:
            futures = {
                pool.submit(sbc.replication, arm, o, r, initial[o], args.attempt): path
                for (arm, o, r), path in pending.items()
            }
            for future in as_completed(futures):
                row = future.result()
                row["provenance"] = provenance
                _write(futures[future], row)
                collect(row)

    latest = _summary(args, groups, args.attempt)
    return {
        "gate": "sbc", "attempt": args.attempt, "complete": latest["complete"],
        "passed": latest["passed"], "groups": latest["groups"],
        "attempts": [*earlier, latest], "provenance": provenance, "run": run,
    }


def main(argv=None):
    """Write the calibration gate (REGISTRATION.md, Outputs)."""
    args = _arguments(argv)
    provenance = _provenance()
    seeds.assert_unique(seeds.all_registered())
    summary = _run(args, provenance)
    written = runs.publish(OUT, summary, args.out, _full(args) and summary["complete"])
    print(f"wrote {written}")
    for key, group in summary["groups"].items():
        status = "pass" if group["passed"] else "FAIL"
        print(f"{key}  {status}  {len(group['reruns'])} reruns, {len(group['misses'])} misses")
    return int(any(not group["passed"] for group in summary["groups"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
