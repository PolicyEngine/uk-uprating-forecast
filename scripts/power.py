#!/usr/bin/env python3
"""Run the six phases of REGISTRATION.md, Power simulation.

Point --forward at the forward-A0M files and --out at an independent checkpoint
directory. Repeat the command to resume. --stop-after 1 through 6 stops after
the null search, calibration, gain searches, scenarios, iid sensitivity or
plug-in check. Only the completed run writes power.json, always in --out.

Checkpoints hold CHUNK replications each, written once all of them finish, with
each replication's modes as exact little-endian float64 in base64. load() reads
one back.
"""

import os

if __name__ in ("__main__", "__mp_main__"):
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import argparse
import base64
import hashlib
import io
import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path

import numpy as np

from uprating_model import env, inference, inputs, params, power, runs, seeds

if __package__:
    from . import fit_forward
else:
    import fit_forward

ROOT = Path(__file__).resolve().parents[1]
SEARCH_REPS = 1_000
SCENARIO_REPS = 500
CHECK_REPS = 20
MAX_WORKERS = 4
CHUNK = 50
UNREACHED = "not reached in [0, 1]"
TARGETS = inference.CELLS.sum(axis=1)


def _pack(row):
    """Store a row's modes exactly and compactly (REGISTRATION.md, Outputs)."""
    if "modes" not in row:
        return row
    modes = np.asarray(row["modes"], dtype="<f8")
    return {**row, "modes": {"shape": list(modes.shape),
                             "float64": base64.b64encode(modes.tobytes()).decode("ascii")}}


def _unpack(row):
    """Inverse of _pack (REGISTRATION.md, Outputs)."""
    if "modes" not in row:
        return row
    stored = row["modes"]
    modes = np.frombuffer(base64.b64decode(stored["float64"]), dtype="<f8")
    return {**row, "modes": modes.reshape(stored["shape"]).tolist()}


def _digest(record):
    """SHA-256 of a record's canonical JSON (REGISTRATION.md, Outputs)."""
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def seal(record):
    """Add the checksum every checkpoint is read back against (REGISTRATION.md, Outputs)."""
    record = {k: v for k, v in record.items() if k != "sha256"}
    return {**record, "sha256": _digest(record)}


def load(path):
    """The decoded replications of one sealed checkpoint (REGISTRATION.md, Outputs)."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.pop("sha256", None) != _digest(record):
        raise ValueError(f"checksum mismatch in {path}")
    return [_unpack(row) for row in record["rows"]]


def _pool(path, digest):
    """Check the exact bytes used for the pool (REGISTRATION.md, Power simulation)."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("forward-A0M.npy SHA-256 disagrees with the forward record")
    draws = np.load(io.BytesIO(raw), allow_pickle=False)
    if (draws.ndim != 3 or draws.shape[2] != len(params.names(power.ARM))
            or not np.isfinite(draws).all()):
        raise ValueError("expected finite A0M forward chains")
    pool = power.pool(draws)
    if not len(pool):
        raise ValueError("no stable forward draws")
    return pool


# Verify once per spawned worker. The parent always rechecks the file on resume.
_worker_pool = lru_cache(maxsize=1)(_pool)


def _forward(directory):
    """Bind the pool and conditioning pair to the run (REGISTRATION.md, Software and seeds)."""
    provenance = fit_forward._provenance()
    path = directory / "forward-A0M.npy"
    record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if record.get("passed") is not True or record.get("usable") is not True:
        raise ValueError("the forward fit did not pass the convergence gate")
    if record.get("seed") != seeds.arm_fit(2026, power.ARM, 0):
        raise ValueError("the forward record is not the registered forward fit's seed")
    # The forward fit and this run must share code, inputs, software and frozen modules.
    fitted = record.get("provenance") or {}
    if (runs.identity(fitted) != runs.identity(provenance)
            or fitted.get("frozen") != provenance["frozen"]):
        raise ValueError("the forward fit's provenance differs from this checkout's")
    digest = record["draws_sha256"]
    pool = _pool(path, digest)
    if record.get("retained", len(pool)) != len(pool):
        raise ValueError("wrong retained count in forward record")
    names = list(params.names(power.ARM))
    if record.get("parameters", names) != names:
        raise ValueError("wrong parameter order in forward record")
    initial = np.asarray(record["s1993"], dtype=np.float64)
    if initial.shape != (2,) or not np.isfinite(initial).all():
        raise ValueError("expected a finite forward s1993 pair")
    # The pair conditions every replication: take it from the verified inputs, not the record alone.
    verified = inputs.arm_data(2026, "as_published", forward=True)["s"][0]
    if not np.array_equal(initial, np.asarray(verified, dtype=np.float64)):
        raise ValueError("the forward record's s(1993) differs from the inputs'")
    # runs.identity includes inputs and conditioning in every checkpoint comparison.
    provenance["inputs"].update(forward_sha256=digest, pool_size=len(pool),
                                frozen=provenance.pop("frozen"))
    provenance["conditioning"] = {"s1993": initial.tolist()}
    return (path, digest, initial), provenance


def _replication(forward, seed, saved):
    """Rebuild the five streams and reuse any saved modes (REGISTRATION.md, Software and seeds)."""
    path, digest, initial = forward
    return power.Replication(seed, _worker_pool(path, digest), initial,
                             modes=None if saved is None else saved["modes"])


def _mean(cells):
    """Give every test-B year equal weight (REGISTRATION.md, Per target year)."""
    return float(inference.target_years(cells, inference.CELLS)[1].mean())


def _pair(forward, lam, iid, row):
    """Return one search replication's two means (REGISTRATION.md, Power simulation)."""
    rep = _replication(forward, row["seed"], row)
    result = rep.evaluate("base", lam, iid=iid)
    return _mean(result["delta"]), _mean(result["base"])


def _value(executor, forward, rows, g, lam, iid):
    """Aggregate in replication order (REGISTRATION.md, Power simulation)."""
    pairs = executor.map(partial(_pair, forward, lam, iid), rows)
    delta, base = zip(*pairs)
    mean = math.fsum(delta) / len(rows)
    return -100 * mean / (math.fsum(base) / len(rows)) if g else mean


def _statistics(delta, kappa=1.0):
    """Keep each subset only with all its target years (REGISTRATION.md, Plug-in check)."""
    delta = np.asarray(delta, dtype=np.float64)
    ok = np.isfinite(delta)
    result = {}
    for name, mask in inference.SUBSETS.items():
        subset = mask & ok
        if not np.array_equal(np.unique(TARGETS[subset]), np.unique(TARGETS[mask])):
            result[name] = None
            continue
        s = inference.summary(np.where(ok, delta, 0), subset=subset, kappa=kappa)
        result[name] = {k: float(s[k]) for k in ("statistic", "se", "low", "high")}
        result[name].update(m=s["m"], verdict=s["verdict"].item())
    return result


def _simulate(forward, key, saved):
    """Fit once or replay an earlier phase (REGISTRATION.md, Power simulation)."""
    rep = _replication(forward, key["seed"], saved)
    if key["kind"] == "search":
        return rep.record()
    form, lam = key["form"], key["lambda"]
    if key["kind"] == "check":
        checked = power.mcmc_check(rep, form, lam)
        delta = checked["delta"]
        row = {"fits": checked["fits"]}
    else:
        scores = rep.evaluate(form, lam, iid=key["iid"])
        delta = scores["delta"]
        if not np.isfinite(delta).all():
            raise ValueError("nonfinite plug-in difference")
        if saved is None:
            row = rep.record()
        elif key["iid"]:
            # The original row keeps the modes and their record; store them once.
            row = {"seed": saved["seed"], "index": saved["index"]}
        else:
            # Replay cannot recover the optimiser's success flag.
            row = saved
        row.update(delta_bar=_mean(delta), base_score=_mean(scores["base"]))
    return {**row, "statistics": _statistics(delta),
            "delta": [float(x) if np.isfinite(x) else None for x in delta]}


def _modes(rows):
    """Count original fits, including misses (REGISTRATION.md, Power simulation)."""
    modes = [m for row in rows for m in row["mode_info"].values()]
    kept = [m["laplace_kept"] for m in modes]
    return {
        "count": len(modes), "optimiser_misses": sum(not m["success"] for m in modes),
        "spectral_radius_ge_098": sum(m["spectral_radius"] >= 0.98 for m in modes),
        "laplace_kept_min": min(kept), "laplace_kept_median": float(np.median(kept)),
        "laplace_extended": sum(m["laplace_blocks"] > 1 for m in modes),
        "laplace_blocks_max": max(m["laplace_blocks"] for m in modes),
        "laplace_uncut": sum(m["laplace_uncut"] for m in modes),
        "hessian_floored": sum(m["hessian_floored"] for m in modes),
    }


def _bisect(evaluate, target):
    """Check both ends before halving (REGISTRATION.md, Power simulation)."""
    lo, hi = 0.0, 1.0
    left = evaluate(lo, hi, lo) - target
    right = evaluate(lo, hi, hi) - target
    if left == 0 or right == 0:
        return lo if left == 0 else hi
    if (left > 0) == (right > 0):
        return None
    while hi - lo >= 0.001:
        mid = (lo + hi) / 2
        value = evaluate(lo, hi, mid) - target
        if value == 0:
            return mid
        if (left > 0) == (value > 0):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _calibrate(rows):
    """Determine all three critical values (REGISTRATION.md, Calibration rule)."""
    result = {}
    for name in inference.SUBSETS:
        stats = [r["statistics"][name] for r in rows]
        x = np.array([s["statistic"] for s in stats])
        se = np.array([s["se"] for s in stats])
        centre = 0.0 if name == "test_b" else float(x.mean())
        m = stats[0]["m"]
        c, shares = inference.critical_value(x, se, m, centre=centre)
        result[name] = {"centre": centre, "c_star": c, "kappa": inference.kappa(c, m),
                        "nominal_shares": shares}
    return result


def _intervals(rows, kappa):
    """Use summary's own endpoints even at the calibration boundary (REGISTRATION.md, Calibration rule)."""
    if kappa == 1:
        return [r["statistics"] for r in rows]
    return [_statistics(r["delta"], kappa) for r in rows]


def _report(rows, kappa):
    """Summarise each statistic at one width (REGISTRATION.md, Power simulation)."""
    if kappa is None:
        return None
    intervals = _intervals(rows, kappa)
    result = {"kappa": kappa}
    for name in inference.SUBSETS:
        stats = [s[name] for s in intervals]
        x = np.array([s["statistic"] for s in stats])
        low, high = ([s[key] for s in stats] for key in ("low", "high"))
        result[name] = {
            "mean": float(x.mean()),
            "mc_se": float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None,
            "shares": inference.shares([s["verdict"] for s in stats]),
            "coverage": inference.coverage(low, high, x.mean()),
        }
    return result


def _comparison(rows, plugin, kappa):
    """Pair complete-year checks with the original plug-in verdicts (REGISTRATION.md, Plug-in check)."""
    if kappa is None:
        return None
    checks, originals = _intervals(rows, kappa), _intervals(plugin, kappa)
    result = {"kappa": kappa}
    for name in inference.SUBSETS:
        pairs = [(c[name], p[name]) for c, p in zip(checks, originals, strict=True)]
        valid = [(c, p) for c, p in pairs if c is not None]
        ratios = [(c["high"] - c["low"]) / (p["high"] - p["low"])
                  if c is not None and p["high"] > p["low"] else None for c, p in pairs]
        widths = [x for x in ratios if x is not None]
        result[name] = {
            "excluded": len(rows) - len(valid),
            "excluded_replications": [i for i, (c, _) in enumerate(pairs) if c is None],
            "agreement": (sum(c["verdict"] == p["verdict"] for c, p in valid) / len(valid)
                          if valid else None),
            "width_ratios": ratios,
            "median_width_ratio": float(np.median(widths)) if widths else None,
            "mean_delta": float(np.mean([c["statistic"] for c, _ in valid])) if valid else None,
        }
    return result


@dataclass
class _Run:
    """Parent-owned checkpoints for one identity (REGISTRATION.md, Outputs)."""

    out: Path
    run: str
    provenance: dict
    forward: tuple
    executor: ProcessPoolExecutor

    def _read(self, path, key):
        """Refuse a changed, misfiled or incompatible checkpoint (REGISTRATION.md, On failure)."""
        row = json.loads(self._inside(path).read_text(encoding="utf-8"))
        if row.pop("sha256", None) != _digest(row):
            raise ValueError(f"checksum mismatch in {path}")
        if runs.identity(row.pop("provenance")) != runs.identity(self.provenance):
            raise ValueError(f"provenance changed in {path}")
        if row.pop("run") != self.run or any(row[k] != v for k, v in key.items()):
            raise ValueError(f"wrong power checkpoint in {path}")
        return row

    def _write(self, path, row):
        """Replace only whole, sealed records (REGISTRATION.md, Outputs)."""
        runs.write(self._inside(path), seal({**row, "run": self.run, "provenance": self.provenance}))

    def _directory(self, iid):
        """Separate the two sets of results (REGISTRATION.md, Sensitivities)."""
        return self.out / "iid" if iid else self.out

    def _inside(self, path):
        """Refuse a path that resolves outside --out (REGISTRATION.md, Outputs)."""
        if not path.resolve().is_relative_to(self.out.resolve()):
            raise ValueError(f"{path} resolves outside {self.out}")
        return path

    def _rows(self, kind, group, count, form=None, lam=None, iid=False, original=None):
        """Dispatch missing jobs and restore replication order (REGISTRATION.md, Software and seeds)."""
        directory = self._inside(self._directory(iid) / f"{kind}-{group}")
        directory.mkdir(parents=True, exist_ok=True)
        self._inside(directory)
        seed = seeds.lambda_search if kind == "search" else seeds.power
        keys = [{"kind": kind, "seed": seed(group, r), "form": form, "lambda": lam, "iid": iid}
                for r in range(count)]
        rows = [None] * count
        pending = {}
        for start in range(0, count, CHUNK):
            stop = min(start + CHUNK, count)
            path = directory / f"{start}.json"
            if path.exists():
                stored = self._read(path, {"start": start, "stop": stop})["rows"]
                if len(stored) != stop - start or any(
                        row.get(k) != v for r, row in zip(range(start, stop), stored)
                        for k, v in keys[r].items()):
                    raise ValueError(f"wrong power checkpoint in {path}")
                rows[start:stop] = [_unpack(row) for row in stored]
                continue
            for r in range(start, stop):
                saved = None
                if original is not None:
                    saved = {k: original[r][k] for k in ("seed", "index", "modes", "mode_info")}
                pending[self.executor.submit(_simulate, self.forward, keys[r], saved)] = r
        for future in as_completed(pending):
            r = pending[future]
            rows[r] = {**keys[r], **future.result()}
            start = r - r % CHUNK
            stop = min(start + CHUNK, count)
            if all(row is not None for row in rows[start:stop]):
                self._write(directory / f"{start}.json", {
                    "start": start, "stop": stop, "rows": [_pack(row) for row in rows[start:stop]]})
        return rows

    def search(self, g, iid=False):
        """Replay the log before doing any new bisection work (REGISTRATION.md, Power simulation)."""
        rows = self._rows("search", g, SEARCH_REPS)
        path = self._directory(iid) / f"search-{g}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        target = power.GAINS[g] if g else 0.0
        key = {"g": g, "iid": iid, "target": target, "replications": len(rows)}
        log = self._read(path, key)["steps"] if path.exists() else []
        result = {**key, "steps": log, "modes": _modes(rows)}
        index = 0

        def evaluate(lo, hi, lam):
            nonlocal index
            step = {"bracket": [lo, hi], "lambda": lam}
            if index == len(log):
                value = _value(self.executor, self.forward, rows, g, lam, iid)
                log.append({**step, "value": value})
                self._write(path, result)
            saved = log[index]
            if any(saved[k] != v for k, v in step.items()) or not math.isfinite(saved["value"]):
                raise ValueError(f"wrong search step in {path}")
            index += 1
            return saved["value"]

        lam = _bisect(evaluate, target)
        if index != len(log):
            raise ValueError(f"unexpected extra steps in {path}")
        result.update({"lambda": lam, "status": UNREACHED if lam is None else "reached",
                       "end_values": [step["value"] for step in log[:2]]})
        self._write(path, result)
        return result

    def scenario(self, s, block, iid=False, original=None):
        """Use this sensitivity's own roots and calibration (REGISTRATION.md, Power simulation)."""
        form, lam = power.SCENARIOS[s]
        result = block["scenarios"][s] = {"form": form}
        if lam is None:
            search = block["searches"][0 if s == 0 else s - 4]
            lam = search["lambda"]
            if lam is None:
                result.update({"lambda": None, "status": UNREACHED,
                               "end_values": search["end_values"], "replications": 0})
                return None
        rows = self._rows("scenario", s, SCENARIO_REPS, form, lam, iid, original)
        if s == 0:
            block["calibration"] = _calibrate(rows)
            self._write(self._directory(iid) / "calibration.json",
                        {"iid": iid, "calibration": block["calibration"]})
        kappa = block["calibration"]["test_b"]["kappa"] if block["calibration"] else None
        result.update({
            "lambda": lam, "replications": len(rows),
            "modes": _modes(original if original is not None else rows),
            "mean_gain_percent": (-100 * math.fsum(r["delta_bar"] for r in rows)
                                  / math.fsum(r["base_score"] for r in rows)),
            "nominal": _report(rows, 1.0), "calibrated": _report(rows, kappa),
        })
        return rows

    def check(self, s, block, original):
        """Use only primary scenarios for the full fits (REGISTRATION.md, Plug-in check)."""
        scenario = block["scenarios"][s]
        if original is None:
            return {"status": UNREACHED}
        plugin = original[:CHECK_REPS]
        rows = self._rows("check", s, len(plugin), scenario["form"], scenario["lambda"],
                          original=plugin)
        kappa = block["calibration"]["test_b"]["kappa"] if block["calibration"] else None
        return {
            "replications": len(rows), "fits": [row["fits"] for row in rows],
            "nominal": _comparison(rows, plugin, 1.0),
            "calibrated": _comparison(rows, plugin, kappa),
        }

    def execute(self, stop):
        """Run the six phases in order (REGISTRATION.md, Power simulation)."""
        primary = {"searches": {0: self.search(0)}, "scenarios": {}, "calibration": None}
        if stop == 1:
            return
        original = {0: self.scenario(0, primary)}
        if stop == 2:
            return
        for g in power.GAINS:
            primary["searches"][g] = self.search(g)
        if stop == 3:
            return
        for s in power.SCENARIOS:
            if s:
                original[s] = self.scenario(s, primary)
        if stop == 4:
            return
        iid = {"searches": {}, "scenarios": {}, "calibration": None}
        for g in primary["searches"]:
            iid["searches"][g] = self.search(g, iid=True)
        for s in power.SCENARIOS:
            self.scenario(s, iid, iid=True, original=original[s])
        if stop == 5:
            return
        checks = {s: self.check(s, primary, original[s]) for s in (0, 3)}
        self._write(self.out / "power.json", {**primary, "iid": iid, "checks": checks,
                                               "complete": True})


def main(argv=None):
    """Verify the inputs before starting any worker (REGISTRATION.md, Software and seeds)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--stop-after", type=int, choices=range(1, 7), default=6)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    forward, provenance = _forward(args.forward.resolve())
    seeds.assert_unique(seeds.all_registered())
    out = args.out.resolve()
    # runs.claim opens .lock and reads RUN.json: refuse either if it leads outside --out.
    for name in (".lock", "RUN.json"):
        target = out / name
        if target.is_symlink() or (target.exists() and not target.resolve().is_relative_to(out)):
            raise ValueError(f"{target} resolves outside {out}")
    run = runs.claim(out, "power", provenance, ROOT)
    executor = ProcessPoolExecutor(
        max_workers=min(args.workers, MAX_WORKERS), mp_context=multiprocessing.get_context("spawn"),
        initializer=env.check_worker,
        initargs=(str(ROOT), provenance["code"]["digest"], provenance["inputs"]["digest"]),
    )
    try:
        _Run(out, run, provenance, forward, executor).execute(args.stop_after)
    finally:
        executor.shutdown(cancel_futures=True)
    print(f"completed phase {args.stop_after} in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
