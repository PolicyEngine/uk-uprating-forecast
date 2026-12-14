#!/usr/bin/env python3
"""Run simulation-based calibration (REGISTRATION.md, Checks before any fit).

Run with PYTHONPATH=src:$UPRATING_TRIPLE_LOCK_SRC and --out pointing to the
replication directory. Repeat the command to resume. The summary in
data/sbc.json reports the registered overall result only for a complete run.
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

from uprating_model import env, inputs, sbc, seeds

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
    """Check the pinned import and record versions (REGISTRATION.md, Software and seeds)."""
    triple_lock = env.check_triple_lock()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src", "scripts", "tests"], cwd=ROOT, text=True
    )
    return {
        "code": {"commit": commit.strip(), "uncommitted_changes": bool(dirty)},
        "triple_lock": {"head": triple_lock["head"]},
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
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _read(path, arm, origin, r, attempt):
    """Check the saved seed and chain lengths (REGISTRATION.md, Checks before any fit)."""
    row = json.loads(path.read_text(encoding="utf-8"))
    identity = row["arm"], row["origin"], row["replication"], row["attempt"]
    if identity != (arm, origin, r, attempt) or row["seed"] != seeds.sbc(*identity):
        raise ValueError(f"wrong SBC replication in {path.name}")
    kept = sbc.KEPT * (4 if row["rerun"] else 1)
    if (row["adapt"], row["kept"], row["thin"]) != (sbc.ADAPT, kept, 1):
        raise ValueError(f"wrong SBC chain lengths in {path.name}")
    return row


def _run(args, provenance):
    """Resume and collect results in replication order (REGISTRATION.md, Checks before any fit)."""
    args.out.mkdir(parents=True, exist_ok=True)
    groups = {(arm, origin): [] for arm in args.arms for origin in args.origins}
    pending = {}

    def collect(row):
        key = row["arm"], row["origin"]
        groups[key].append(row)
        n = len(groups[key])
        if n % 20 == 0:
            print(f"{key[0]} {key[1]}  {n}/{args.reps}", flush=True)

    for arm, origin in groups:
        for r in range(args.reps):
            path = args.out / f"{arm}-{origin}-{r}-a{args.attempt}.json"
            if path.exists():
                collect(_read(path, arm, origin, r, args.attempt))
            else:
                pending[arm, origin, r] = path

    if pending:
        initial = {o: _initial(o) for o in sorted({o for _, o, _ in pending})}
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(pending)),
            mp_context=multiprocessing.get_context("spawn"),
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

    results = {}
    fit_versions = []
    for (arm, origin), rows in groups.items():
        rows.sort(key=lambda row: row["replication"])
        results[f"{arm}/{origin}"] = sbc.gate(arm, rows)
        # The summary can be generated on a different commit from the fits.
        for row in rows:
            if row["provenance"] not in fit_versions:
                fit_versions.append(row["provenance"])
    complete = args.reps == sbc.REPS and len(groups) == len(sbc.ARMS) * len(sbc.ORIGINS)
    passed = all(result["passed"] for result in results.values())
    return {
        "gate": "sbc", "attempt": args.attempt, "complete": complete,
        "passed": passed if complete else None, "groups": results,
        "provenance": {**provenance, "fits": fit_versions},
    }


def main(argv=None):
    """Write the calibration gate (REGISTRATION.md, Outputs)."""
    args = _arguments(argv)
    provenance = _provenance()
    seeds.assert_unique(seeds.all_registered())
    summary = _run(args, provenance)
    _write(OUT, summary)
    for key, group in summary["groups"].items():
        status = "pass" if group["passed"] else "FAIL"
        print(f"{key}  {status}  {len(group['reruns'])} reruns, {len(group['misses'])} misses")
    return int(any(not group["passed"] for group in summary["groups"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
