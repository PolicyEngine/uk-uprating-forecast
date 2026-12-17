#!/usr/bin/env python3
"""Fit the A0M forward pool for REGISTRATION.md, Power simulation.

Use --out DIR outside src/, scripts/, tests/ and data/. A failed convergence
gate, or a pool with no draw below spectral radius 0.98, leaves the draws and
diagnostics for inspection and exits with status 1.
"""

import argparse
import hashlib
import math
import os
import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
import scipy

from uprating_model import arms, diagnostics, env, frozen, inputs, params, runs

ROOT = Path(__file__).resolve().parents[1]


def _provenance():
    """Verify both packages and identify the fit (REGISTRATION.md, Software and seeds)."""
    env.check_package(ROOT)
    pinned = env.check_triple_lock()
    measured = frozen.check(ROOT)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
    dirty = subprocess.check_output(
        ["git", "--no-optional-locks", "status", "--porcelain", "--", "src", "scripts", "tests"],
        cwd=ROOT, text=True,
    )
    return {
        "code": {"commit": commit.strip(), "uncommitted_changes": bool(dirty),
                 "digest": env.code_digest(ROOT)},
        "inputs": {"digest": env.inputs_digest(ROOT)},
        "frozen": measured,
        "triple_lock": {"head": pinned["head"], "module": pinned["module"]},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__},
    }


def _record(fit):
    """Keep failed attempts, writing undefined diagnostics as null (REGISTRATION.md, Outputs)."""
    record = {k: v for k, v in fit.items() if k != "draws"}
    for key in ("diagnostics", "first_diagnostics"):
        if key in fit:
            record[key] = {
                name: {stat: value if math.isfinite(value) else None for stat, value in stats.items()}
                for name, stats in fit[key].items()
            }
    return record


def _save(path, draws, record):
    """Link complete files into place without replacing either (REGISTRATION.md, Outputs)."""
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        np.save(staged, np.ascontiguousarray(draws, dtype="<f8"), allow_pickle=False)
        record["draws_sha256"] = hashlib.sha256(staged.read_bytes()).hexdigest()
        runs.write(staged.with_suffix(".json"), record)
        path.hardlink_to(staged)
        path.with_suffix(".json").hardlink_to(staged.with_suffix(".json"))


def main(argv=None):
    """Run the registered forward fit once (REGISTRATION.md, Power simulation)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args(argv).out.resolve()
    provenance = _provenance()
    run = runs.claim(out, "forward", provenance, ROOT)
    path = out / "forward-A0M.npy"
    for target in (path, path.with_suffix(".json")):
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {target}")

    data = inputs.arm_data(2026, "as_published", forward=True)
    fit = arms.fit_registered("A0M", data, 2026, 0)
    draws = fit["draws"]
    retained = len(diagnostics.retained(draws, "A0M")[0])
    record = {
        **_record(fit), "run": run, "provenance": provenance,
        "chains": len(draws), "parameters": params.names("A0M"),
        "retained": retained, "usable": bool(fit["passed"] and retained > 0),
        "s1993": data["s"][0].tolist(),
    }
    _save(path, draws, record)
    print(f"wrote {path} and {path.with_suffix('.json')}")
    return 0 if record["usable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
