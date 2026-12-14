#!/usr/bin/env python3
"""Run the eight unit gates before any fit and write data/unit-tests.json (REGISTRATION.md, Checks before any fit).

Gates 1, 3 and 4 compare the library with the scipy reference side (src/uprating_model/gates/reference.py),
written apart from likelihood.py; gate 2 checks that A0M reduces to A0; gate 5 the diagnostics' layouts; gate 6
the origin draws against their closed forms; gate 7 the floor count; gate 8 every arm's inputs against the
data step's values. Gates 1-4 and 6 run on the as-published 2010 and 2022 data sets, gate 4's S5 arm on the same
data sets with the Agents' survey readings and its B1 arm on A1' at that origin. Seeds: [20261207, gate, data
set]. Reads no forecast error and computes no score.

Needs UPRATING_TRIPLE_LOCK_SRC set to the src directory of a uk-triple-lock checkout at 87bb389, and
PYTHONPATH=src:$UPRATING_TRIPLE_LOCK_SRC. Exits 1 if any gate fails.
Usage: unit_gates.py
"""
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy

from uprating_model import env, inputs, likelihood, params, posterior
from uprating_model.gates import diagnostics as gate_diagnostics
from uprating_model.gates import generator as gate_generator
from uprating_model.gates import inputs as gate_inputs
from uprating_model.gates import models as gate_models
from uprating_model.gates import reference

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "unit-tests.json"
DATA_SETS = (2010, 2022)
VINTAGE = "as_published"


def _plain(value):
    """JSON form of numpy values; NaN becomes null."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def _worst(g):
    """One number per gate: the largest absolute difference (gates 1-4, 8), the smallest KS p-value
    (gate 6), the count of failed checks (gate 5) or the floor-frequency difference (gate 7)."""
    if g["gate"] in (3, 4):
        parts = g["cases"] if g["gate"] == 3 else g["arms"]
        return max(c["worst"]["abs_error"] for c in parts.values())
    return g["worst"]["abs_error"] if isinstance(g["worst"], dict) else g["worst"]


def _differences_only(gate4):
    """A1''s likelihood reads the OBR's error record: keep its differences, not its log densities."""
    for name, case in gate4["arms"].items():
        if name.startswith("B1/"):
            case["worst"] = {k: v for k, v in case["worst"].items() if k in ("draw", "abs_error")}
    return gate4


def _layouts():
    """The three independent copies of each arm's column names agree."""
    for arm in ("A0", "A0M", "S5", "B1"):
        lib = tuple(params.names(arm))
        if tuple(reference.NAMES[arm]) != lib or tuple(gate_diagnostics.ARM_NAMES[arm]) != lib:
            raise AssertionError(f"Column names for {arm} differ between modules")


def main():
    tl = env.check_triple_lock()
    _layouts()
    lib = {"params": params, "likelihood": likelihood, "posterior": posterior}
    gates = {}
    for ds in DATA_SETS:
        data = inputs.arm_data(ds, VINTAGE)
        data_s5 = inputs.arm_data(ds, VINTAGE, with_survey=True)
        b1 = inputs.a1prime_data(ds, VINTAGE)
        gates[f"1/{ds}"] = {**reference.gate1(lib, data, ds), "seed": [20261207, 1, ds]}
        gates[f"2/{ds}"] = gate_models.gate2(data, ds)
        gates[f"3/{ds}"] = {**reference.gate3(lib, data, ds), "seed": [20261207, 3, ds]}
        gates[f"4/{ds}"] = {**_differences_only(reference.gate4(lib, data, data_s5, b1, ds)),
                            "seed": [20261207, 4, ds]}
        gates[f"6/{ds}"] = gate_generator.gate6(data_s5)
    gates["5"] = gate_diagnostics.gate_5()
    gates["7"] = gate_inputs.gate7()
    gates["8"] = gate_inputs.gate8()

    tl_file = Path(tl["file"])
    dirty = _git("status", "--porcelain", "--", "src", "scripts", "tests")
    record = {
        "passed": all(g["passed"] for g in gates.values()),
        "summary": {k: {"passed": g["passed"], "worst": _worst(g)} for k, g in gates.items()},
        "vintage": VINTAGE,
        "data_sets": list(DATA_SETS),
        "code": {"commit": _git("rev-parse", "HEAD"), "uncommitted_changes": bool(dirty),
                 "digest": env.code_digest(ROOT)},
        "triple_lock": {
            "head": tl["head"],
            "module": str(tl_file.relative_to(Path(env.triple_lock_src()).parent)),
        },
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "gates": gates,
    }
    OUT.write_text(json.dumps(_plain(record), indent=1, allow_nan=False) + "\n", encoding="utf-8")
    for key, g in record["summary"].items():
        print(f"gate {key}: {'pass' if g['passed'] else 'FAIL'} (worst {g['worst']})")
    print(f"wrote {OUT.relative_to(ROOT)}; all passed: {record['passed']}")
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
