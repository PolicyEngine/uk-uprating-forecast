#!/usr/bin/env python3
"""Fit arms and seal forecast draws without scoring (REGISTRATION.md, Outputs).

Repeat with the same --out to resume. The first core run imports the A0M pool
from --a0m-forward. Sensitivities reuse k0 histories, building missing ones.
After a completed base run, --doubled extends all five primary seed sets.
"""

import os

if __name__ in ("__main__", "__mp_main__"):
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"

import argparse
import hashlib
import io
import json
import multiprocessing
import platform
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from queue import SimpleQueue

import numpy as np

from uprating_model import (
    arms, configs, diagnostics, env, generator, inputs, params, records, runs, seeds,
)
from uprating_model.inference import CELLS

if __package__:
    from . import fit_forward
else:
    import fit_forward

ROOT = Path(__file__).resolve().parents[1]
MAX_WORKERS = 4
N_DRAWS = 2500
SETS = tuple(f"k{k}" for k in range(5))
TRUNCATED = ("k0-s12", "k0d-s12")  # Reported beside every verdict, so it doubles with k0.
ORIGINAL = {cfg + "d": cfg for cfg in SETS}
MAPPINGS = ("primary", "by_target_year")
FORWARD_SHA256 = "e654b7d4be69b2f52f5a50390a750153e0ededb9427c527bc52322bd5870d2fe"
FORWARD_RECORD_SHA256 = "529f48b5d2ed0477a02a871f96796c0e79261069179c008bf224b46a08f62aaa"
IMPORTED = configs.Fit("fwd", "A0M", "A0M", origins=(2026,))
SIGNAL_FILES = {
    "S2": ("dates/selections.csv", "compiled/s2_hmt_averages.csv"),
    "S3": ("compiled/s3_forwards.csv", "compiled/s3_wedge.csv"),
    "S4": ("compiled/s4_cpi.csv", "compiled/s4_awe.csv"),
}
# CPI cells by horizon for the alternative forward windows (data/SIGNAL_FAMILY.md).
S3_COVERAGE = {"eight_month": {2: 8, 3: 12, 4: 13}, "september": {3: 10, 4: 13}}
FINDER = ".DS_Store"


def _provenance():
    """Bind the runtime and inputs to the run (REGISTRATION.md, Software and seeds)."""
    provenance = fit_forward._provenance()
    dirty = subprocess.check_output(
        ["git", "--no-optional-locks", "status", "--porcelain"], cwd=ROOT, text=True)
    if dirty.strip() or provenance["code"]["uncommitted_changes"]:
        raise ValueError("the working tree must be clean")
    # The system version is a record only. The identity covers the software, not the machine.
    provenance["platform"] = platform.platform()
    build = np.show_config(mode="dicts")["Build Dependencies"]
    provenance["software"].update({name: build[name] for name in ("blas", "lapack")})
    data = env.triple_lock_src().parent / "data"
    provenance["inputs"].update(
        forward_sha256=FORWARD_SHA256,
        obr_forecast_errors_sha256=records.sha256(data / "obr_forecast_errors.csv"),
        obr_central_forecast_sha256=records.sha256(data / "obr_central_forecast.csv"),
        signal_family_sha256=records.sha256(ROOT / "data" / "signal_family.csv"),
        signals={path: records.sha256(ROOT / "data" / path)
                 for files in SIGNAL_FILES.values() for path in files},
    )
    return provenance


def _public(record):
    """Refuse a local path or host name before it reaches a record (REGISTRATION.md, Outputs).

    Platform and library names can match a host. Still check their paths.
    """
    def without_build(value):
        if isinstance(value, dict):
            return {k: without_build(v) for k, v in value.items()
                    if k not in ("platform", "blas", "lapack")}
        if isinstance(value, (list, tuple)):
            return [without_build(v) for v in value]
        return value

    text = json.dumps(record, ensure_ascii=False)
    host = rf"(?<!\w){re.escape(platform.node() or str(Path.home()))}(?!\w)"
    if '"/' in text or str(Path.home()) in text or re.search(host, json.dumps(without_build(record), ensure_ascii=False)):
        raise ValueError("a record names a local path or host")


def _fit_inputs(fit, origin, data):
    """Keep file digests only, excluding observations (REGISTRATION.md, Outputs)."""
    if fit.model == "B1" and "sources" not in data:
        # The B1 likelihood dictionary drops the file inventory. Request just
        # its two input blocks, without the scoring targets of input_record.
        data = inputs._b1_data(origin, fit.vintage, prime=fit.arm == "A1prime", record=True)
    files = data["sources"]["input_sha256"]
    return {**files, "forward-A0M.npy": FORWARD_SHA256} if fit == IMPORTED else files


def _settings(fit):
    """Record what distinguishes a refit (REGISTRATION.md, Sensitivities)."""
    return {"model": fit.model, "vintage": fit.vintage, "start": fit.start, "priors": fit.priors,
            "nu_fixed": fit.nu_fixed}


def _recheck(store):
    """Refuse code or inputs that changed after the claim (REGISTRATION.md, On failure)."""
    if runs.identity(_provenance()) != runs.identity(store.provenance):
        raise ValueError("the code or inputs changed during the run")


def _code_files():
    """Hash each source file, so a later step can show which ones changed (REGISTRATION.md, Outputs)."""
    return {path.relative_to(ROOT).as_posix(): records.sha256(path)
            for folder in ("src", "scripts") for path in sorted((ROOT / folder).rglob("*.py"))}


def _check_coverage(matrices, forward):
    """Check finite cells against the fixed family (REGISTRATION.md, Signals and Sensitivities)."""
    family = inputs._index(ROOT / "data/signal_family.csv",
                           lambda r: (r["signal"], int(r["origin"]), int(r["h"])))
    for (source, variant), matrix in matrices.items():
        finite = np.isfinite(matrix)
        valid = finite.shape == (len(CELLS), 2)
        if valid and source == "OBR":
            valid = finite.all()
        elif valid and source == "S3" and variant in S3_COVERAGE:
            counts = Counter(CELLS[finite[:, 0], 1])
            valid = not finite[:, 1].any() and counts == S3_COVERAGE[variant]
        elif valid:
            rows = (family.get((source, origin, h), {}) for origin, h in CELLS)
            expected = [(r.get("cpi") == "1", r.get("earnings") == "1") for r in rows]
            valid = np.array_equal(finite, expected)
        if not valid:
            raise ValueError(f"wrong forecast coverage for {source} variant {variant}")
    if forward.shape != (4, 2) or not np.isfinite(forward).all():
        raise ValueError("wrong forecast coverage for OBR forward")


class _Inputs:
    """Collect inputs before the first fit (REGISTRATION.md, On failure).

    B1's file inventory comes from a second read of the same files as its likelihood.
    Later phases use the copies held here.
    """

    def __init__(self, store, fits, shifts, combos, forecasts):
        self.data, self.files, self.code_files = {}, {}, _code_files()
        vintages = {}
        for fit in fits:
            vintages[fit.cfg, fit.arm] = fit.vintage
            for origin in fit.origins:
                name = _name("fits", fit, origin)
                data = configs.data(fit, origin)
                self.files[name] = _fit_inputs(fit, origin, data)
                if name in store.rows and store.rows[name]["input_sha256"] != self.files[name]:
                    raise ValueError(f"input files changed since {name}")
                self.data[name] = {key: _frozen(value) for key, value in data.items()
                                   if key != "sources"}
        self.matrices = {
            (source, variant): _frozen(forecasts.signal_matrix(source, variant=variant))
            for source, variant in {(job.source, job.variant) for job in shifts} - {("OBR", None)}}
        self.matrices["OBR", None] = _frozen(forecasts.obr_matrix())
        self.forward = _frozen(forecasts.obr_forward())
        _check_coverage(self.matrices, self.forward)
        targets = {(vintages[job.base_cfg, job.base], job.treatment) for job in shifts}
        # The forward weights learn from k0's forecasts on the measured outturns.
        targets.update((vintages["k0", fit.arm], "measured") for fit in fits if fit.cfg == "fwd")
        self.outturns = {key: _frozen(combos.y_matrix(*key)) for key in targets}


def _frozen(value):
    """Keep a phase from editing what the next one reads (REGISTRATION.md, On failure)."""
    if isinstance(value, np.ndarray):
        value = value.copy()
        value.setflags(write=False)
    return value


def _forecast_inputs(store, source):
    """Identify the files behind f (REGISTRATION.md, Data and Signals)."""
    files = store.provenance["inputs"]
    if source in SIGNAL_FILES:
        return {"signal_family.csv": files["signal_family_sha256"],
                **{path: files["signals"][path] for path in SIGNAL_FILES[source]}}
    name = "obr_central_forecast" if source == "forward" else "obr_forecast_errors"
    return {name + ".csv": files[name + "_sha256"]}


def _forward_fit(directory):
    """Verify the existing A0M pool (REGISTRATION.md, Forward distributions)."""
    path = directory / "forward-A0M.npy"
    raw = path.with_suffix(".json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != FORWARD_RECORD_SHA256:
        raise ValueError("wrong A0M forward record SHA-256")
    row = json.loads(raw)
    if row.get("seed") != IMPORTED.seed(2026):
        raise ValueError("wrong A0M forward seed")
    if row.get("parameters") != list(params.names("A0M")):
        raise ValueError("wrong A0M forward parameter order")
    try:
        passed = (row["passed"] is True and row["usable"] is True
                  and set(row["diagnostics"]) == set(row["parameters"])
                  and len(row["accept"]) == 4
                  and diagnostics.convergence_gate(row["diagnostics"], row["accept"]))
    except (KeyError, TypeError, ValueError):
        passed = False
    if not passed:
        raise ValueError("A0M forward fit failed the gate")
    if not isinstance(row.get("provenance"), dict) or not row.get("run"):
        raise ValueError("missing A0M forward provenance")
    raw = path.read_bytes()
    if row.get("draws_sha256") != FORWARD_SHA256 or hashlib.sha256(raw).hexdigest() != FORWARD_SHA256:
        raise ValueError("wrong A0M forward SHA-256")
    draws = np.load(io.BytesIO(raw), allow_pickle=False)
    if draws.ndim != 3 or draws.shape[0] != 4 or draws.shape[2] != len(row["parameters"]):
        raise ValueError("wrong A0M forward layout")
    if (row.get("chains") != draws.shape[0] or type(row.get("thin")) is not int
            or row["thin"] < 1 or row.get("kept") != draws.shape[1] * row["thin"]):
        raise ValueError("wrong A0M forward counts")
    count = len(diagnostics.retained(draws, "A0M")[0])
    if not count or row.get("retained") != count:
        raise ValueError("wrong A0M forward retained count")
    # Check the imported fields before adding the runner's own "arm" key.
    _public(row)
    row.pop("s1993", None)
    row.update(original_provenance=row.pop("provenance"), original_run=row.pop("run"),
               cfg="fwd", arm="A0M", origin=2026, **_settings(IMPORTED))
    _explain_undefined(row)
    return row, draws


def _array_files(name):
    """Map each checkpoint to its fixed siblings (REGISTRATION.md, Outputs)."""
    if name.startswith("paths/"):
        return {"pairs": name + ".pairs.npy", "means": name + ".means.npy"}
    if name.startswith("uniforms/"):
        return {"uniforms": name + ".npy"}
    if name.startswith(tuple(f"combos/{cfg}/" for cfg in TRUNCATED)):
        return {"pairs": name + ".npy", "beta": name + ".beta.npy"}
    return {"draws" if name.startswith("fits/") else "pairs": name + ".npy"}


class _Store:
    """Parent-owned, verified records for one identity (REGISTRATION.md, On failure)."""

    def __init__(self, out, provenance):
        self.out = out.resolve()
        self.provenance = provenance
        for name in (runs.LOCK, runs.MARKER):
            self.path(name)
        marker = self.out / runs.MARKER
        if self.out.exists() and not marker.exists():
            for path in self.out.iterdir():
                if path.name != runs.LOCK and not records.is_temporary(path):
                    raise ValueError(f"unexpected file before claim: {path.name}")
        self.run = runs.claim(self.out, "arms", provenance, ROOT)
        self.hashes = {runs.MARKER: records.sha256(marker)}
        if marker.stat().st_mode & 0o777 != 0o644:
            marker.chmod(0o644)
        self.rows = {}
        self.summary = {}
        for path in list(self.out.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"symlink or path outside --out: {path.relative_to(self.out)}")
            if path.is_file() and records.is_temporary(path):
                # Left by a write that was killed. The claim's lock excludes a live writer.
                path.unlink()
                continue
            if path.suffix == ".tmp":
                raise ValueError(f"unexpected file: {path.relative_to(self.out)}")
            if path.suffix != ".json" or path == marker:
                continue
            filename = path.relative_to(self.out).as_posix()
            raw = path.read_bytes()
            row = records.verified(raw, filename)
            self.hashes[filename] = hashlib.sha256(raw).hexdigest()
            if row.get("run") != self.run or runs.identity(row.get("provenance")) != runs.identity(
                    self.provenance):
                raise ValueError(f"wrong run or provenance in {filename}")
            if filename == "arms.json":
                self.summary = row
                continue
            name = filename.removesuffix(".json")
            for field, sibling in _array_files(name).items():
                array = self.path(sibling)
                if not array.is_file() or records.sha256(array) != row.get(field + "_sha256"):
                    raise ValueError(f"array checksum mismatch in {sibling}")
                self.hashes[sibling] = row[field + "_sha256"]
            if name == "fits/fwd/A0M/2026" and row["draws_sha256"] != FORWARD_SHA256:
                raise ValueError("wrong local A0M forward SHA-256")
            self.rows[name] = row
        for filename, checksum in self.summary.get("records", {}).items():
            if self.rows.get(filename.removesuffix(".json"), {}).get("sha256") != checksum:
                raise ValueError(f"missing or changed record {filename}")

    def path(self, filename):
        """Confine all checkpoint reads and writes (REGISTRATION.md, Outputs)."""
        path = self.out / filename
        if not path.resolve().is_relative_to(self.out) or path.is_symlink():
            raise ValueError(f"{filename} resolves outside --out")
        return path

    def get(self, name, **key):
        """Reject a misplaced checkpoint (REGISTRATION.md, On failure)."""
        row = self.rows.get(name)
        if row is not None and any(row.get(k) != v for k, v in key.items()):
            raise ValueError(f"wrong checkpoint key in {name}")
        return row

    def save(self, name, row, **arrays):
        """Commit the seal last so an interrupted write can resume (REGISTRATION.md, Outputs)."""
        files = _array_files(name)
        if name in self.rows or files.keys() != arrays.keys():
            raise ValueError(f"unexpected checkpoint write for {name}")
        for field, value in arrays.items():
            filename = files[field]
            self.hashes[filename] = records.write_array(self.path(filename), value)
        hashes = {field + "_sha256": self.hashes[path] for field, path in files.items()}
        if any(key in row and row[key] != digest for key, digest in hashes.items()):
            raise ValueError(f"copied array checksum mismatch in {name}")
        filename = name + ".json"
        self.rows[name], self.hashes[filename] = records.write_sealed(self.path(filename), {
            **row, **hashes, "run": self.run, "provenance": self.provenance})

    def array(self, name, field):
        """Verify the bytes actually used, without unpickling (REGISTRATION.md, Outputs)."""
        filename = _array_files(name)[field]
        raw = self.path(filename).read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.hashes[filename]:
            raise ValueError(f"array checksum mismatch in {filename}")
        return np.load(io.BytesIO(raw), allow_pickle=False)

    def _verify_files(self):
        """Check the exact set of saved files before publication (REGISTRATION.md, Outputs)."""
        missing = set(self.hashes)
        for path in self.out.rglob("*"):
            name = path.relative_to(self.out).as_posix()
            if path.is_symlink():
                raise ValueError(f"symlink under --out: {name}")
            # Finder writes this when someone opens the folder. It is never published.
            if not path.is_file() or name in ("manifest.sha256", runs.LOCK) or path.name == FINDER:
                continue
            if name not in self.hashes:
                raise ValueError(f"unexpected file: {name}")
            if records.sha256(path) != self.hashes[name]:
                raise ValueError(f"checksum mismatch in {name}")
            missing.remove(name)
        if missing:
            raise ValueError(f"missing file: {min(missing)}")

    def manifest(self):
        """Reuse all verified file digests, including on resume (REGISTRATION.md, Outputs)."""
        self._verify_files()
        manifest = self.path("manifest.sha256")
        text = "".join(f"{digest}  ./{name}\n" for name, digest in sorted(self.hashes.items()))
        if not manifest.exists() or manifest.read_bytes() != text.encode():
            records.write_text(manifest, text)
        return hashlib.sha256(text.encode()).hexdigest()

    def resume(self, stages):
        """Recover an interrupted publication without including a later partial stage (Outputs)."""
        if not set(stages).issubset(self.summary.get("stages", ())):
            return False
        if len(self.rows) == len(self.summary["records"]):
            self.manifest()
        return True

    def finish(self, stages, code_files):
        """Publish the index only after checking its inventory and files (REGISTRATION.md, Outputs)."""
        stages = sorted(set(self.summary.get("stages", ())) | set(stages))
        complete = {"core", "sensitivities"}.issubset(stages)
        if complete:
            _check_inventory(self, *_plan("all")[:2])
        self._verify_files()
        failed = [name for name, row in sorted(self.rows.items())
                  if name.startswith("fits/") and not row["passed"]]
        counts = Counter(name.split("/")[0] for name in self.rows)
        index = {name + ".json": row["sha256"] for name, row in self.rows.items()}
        if self.summary.get("records") != index or self.summary.get("stages") != stages:
            self.summary, self.hashes["arms.json"] = records.write_sealed(self.path("arms.json"), {
                "run": self.run, "provenance": self.provenance, "stages": stages,
                "complete": complete, "not_tested": configs.NOT_TESTED,
                "counts": dict(counts), "failed_fits": failed, "records": index,
                "code_files": code_files})
        print(f"{len(index)} records, {len(failed)} failed fits, manifest {self.manifest()}")


def _plan(stage, doubled=False):
    """Select stages including reused histories (REGISTRATION.md, Sensitivities)."""
    fits = configs.fits()
    shifts = configs.combinations()
    if doubled:
        fits = [replace(fit, cfg=fit.cfg + "d") for fit in fits if fit.cfg in SETS]
        names = {**{cfg: cfg + "d" for cfg in SETS}, TRUNCATED[0]: TRUNCATED[1]}
        shifts = [replace(job, cfg=names[job.cfg], base_cfg=job.base_cfg + "d")
                  for job in shifts if job.cfg in names]
        return fits, shifts, ["doubled"]

    stages = ["core", "sensitivities"] if stage == "all" else [stage]

    def include(cfg):
        return ("sensitivities" if "-s" in cfg else "core") in stages

    shifts = [job for job in shifts if include(job.cfg)]
    required = {(job.base_cfg, job.base) for job in shifts}
    fits = [fit for fit in fits if include(fit.cfg) or (fit.cfg, fit.arm) in required]
    if "core" in stages:
        fits.append(IMPORTED)
    return fits, shifts, stages


def _name(phase, fit, origin):
    """Use the registered arm label even for B1 (REGISTRATION.md, Outputs)."""
    return f"{phase}/{fit.cfg}/{fit.arm}/{origin}"


def _uniforms(fit, origin):
    """Share uniforms across backtest fits (REGISTRATION.md, Forecast draws)."""
    return f"uniforms/k{fit.k}{'d' if fit.cfg in ORIGINAL else ''}/{origin}"


def _original(store, fit, origin):
    """Look up the sealed base result (REGISTRATION.md, Monte Carlo check)."""
    original = replace(fit, cfg=ORIGINAL[fit.cfg])
    name = _name("fits", original, origin)
    row = store.get(name, cfg=original.cfg, arm=fit.arm, origin=origin, seed=fit.seed(origin))
    if row is None:
        raise ValueError(f"missing original fit for {name}")
    return row


def _passed(store, fit, origin):
    """A base failure has no doubled fit or cells (REGISTRATION.md, Fitting)."""
    if fit.cfg in ORIGINAL and not _original(store, fit, origin)["passed"]:
        return False
    return store.rows[_name("fits", fit, origin)]["passed"]


def _check_inventory(store, fits, shifts):
    """Require every scheduled result except gate drops (REGISTRATION.md, Outputs)."""
    groups = defaultdict(list)
    for job in shifts:
        groups[job.base_cfg, job.base].append(job)
    required = set()
    for fit in fits:
        for origin in fit.origins:
            if not fit.forward:
                required.add(_uniforms(fit, origin))
            if fit.cfg in ORIGINAL and not _original(store, fit, origin)["passed"]:
                continue
            name = _name("fits", fit, origin)
            required.add(name)
            if not store.rows.get(name, {}).get("passed"):
                continue
            if fit.forward:
                required.add(f"forward/{fit.arm}" + ("-s14" if fit.s == 14 else ""))
                if fit.cfg == "fwd":
                    required.update(f"forward/{fit.arm}-{m}" for m in MAPPINGS)
            else:
                required.add(_name("paths", fit, origin))
                required.update(f"combos/{job.cfg}/{job.treatment}/{job.arm}/{origin}"
                                for job in groups[fit.cfg, fit.arm])
    missing = required.difference(store.rows)
    if missing:
        raise ValueError(f"incomplete run, missing {min(missing)}")


def _fit_jobs(store, fits):
    """Double only successful fits, respecting prior reruns (REGISTRATION.md, Fitting)."""
    for fit in fits:
        for origin in fit.origins:
            name = _name("fits", fit, origin)
            key = dict(cfg=fit.cfg, arm=fit.arm, origin=origin, seed=fit.seed(origin))
            if store.get(name, **key):
                continue
            if fit == IMPORTED:
                raise ValueError("missing imported A0M forward fit")
            kept, reruns = arms.KEPT, True
            if fit.cfg in ORIGINAL:
                row = _original(store, fit, origin)
                if not row["passed"]:
                    continue
                kept, reruns = 2 * row["kept"], not row["rerun"]
            yield name, key, fit, kept, reruns


def _fit_record(fit, result):
    """Label failed gates and undefined diagnostics (REGISTRATION.md, Fitting)."""
    row = fit_forward._record(result)
    row["gate_passed"] = row["passed"]
    row.update(_settings(fit))
    row["parameters"] = params.names(fit.model, nu_fixed=fit.nu_fixed)
    row["retained"] = len(diagnostics.retained(result["draws"], fit.model)[0])
    if not row["retained"]:
        row.update(passed=False, failure="no draws below spectral radius 0.98")
    elif not row["passed"]:
        row["failure"] = "convergence gate failed"
    _explain_undefined(row)
    return row


def _explain_undefined(row):
    """Identify null diagnostics on either attempt (REGISTRATION.md, Fitting)."""
    undefined = [f"{key}.{param}.{stat}" for key in ("diagnostics", "first_diagnostics")
                 for param, stats in row.get(key, {}).items()
                 for stat, value in stats.items() if value is None]
    if undefined:
        row["undefined_diagnostics"] = dict.fromkeys(undefined, "non-finite chain diagnostic")


def _fits(store, fits, workers, given):
    """Submit one fit per free worker and write in the parent (REGISTRATION.md, Fitting)."""
    provenance = store.provenance
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=env.check_worker,
        initargs=(str(ROOT), provenance["code"]["digest"], provenance["inputs"]["digest"]),
    ) as executor:
        pending, failed = {}, []
        completed = SimpleQueue()

        def done(future):
            if not future.cancelled() and future.exception() is not None:
                failed.append(future)
            completed.put(future)

        def check_failure():
            if failed:
                failed[0].result()

        def collect():
            # Refill one slot at a time so a longer rerun cannot stall the other workers.
            future = completed.get()
            check_failure()
            name, key, fit = pending.pop(future)
            result = future.result()
            if result["seed"] != key["seed"]:
                raise ValueError(f"wrong fit seed for {name}")
            row = {**key, **_fit_record(fit, result)}
            check_failure()
            try:
                store.save(name, row, draws=result["draws"])
            finally:
                # A worker may have failed before a later write error.
                check_failure()

        try:
            for name, key, fit, kept, reruns in _fit_jobs(store, fits):
                key["input_sha256"] = given.files[name]
                check_failure()
                future = executor.submit(
                    arms.fit, fit.model, given.data[name], key["seed"], adapt=arms.ADAPT, kept=kept,
                    thin=arms.THIN, priors=fit.priors, nu_fixed=fit.nu_fixed, reruns=reruns)
                pending[future] = name, key, fit
                future.add_done_callback(done)
                # A fit still waiting when one fails would start anyway, so none may wait.
                if len(pending) == workers:
                    collect()
            while pending:
                collect()
        except BaseException:
            # A full disk, say, should stop new fits. Those already running finish unsaved.
            executor.shutdown(cancel_futures=True)
            raise


def _picked(store, fit, origin, n):
    """Apply the radius discard before evenly spaced selection (REGISTRATION.md, Forecast draws)."""
    draws = store.array(_name("fits", fit, origin), "draws")
    retained = diagnostics.retained(draws, fit.model)[0]
    rows = retained[diagnostics.pick(len(retained), n)]
    return params.unpack(fit.model, rows, nu_fixed=fit.nu_fixed), len(retained)


def _route(fit):
    """Use the CPI-only law throughout that sensitivity (REGISTRATION.md, Sensitivities)."""
    if fit.s == 24:
        from uprating_model import one_reading

        return one_reading
    return generator


def _weights(fit, p, data, uniforms, chunk=128):
    """Transform a bounded number of draws at a time (REGISTRATION.md, Log-score w paths)."""
    route = _route(fit)
    for start in range(0, len(uniforms), chunk):
        block = slice(start, start + chunk)
        params_block = {key: value[block] for key, value in p.items()}
        w = route.forecast_weights(fit.model, params_block, data, uniforms[block])
        if w.shape != uniforms[block].shape or not np.isfinite(w).all():
            raise ValueError("invalid forecast weights")
        if fit.s == 24:
            # A missing earnings reading must not propagate NaNs into the
            # conditional Gaussians. Discard these components after validation.
            means, cov = route.gaussian_components(fit.model, params_block, data, w)
            if not np.isfinite(means).all() or not np.isfinite(cov).all():
                raise ValueError("non-finite one-reading components")
        yield w


def _paths(store, fits, n, given):
    """Share one draw of all four streams per origin and set (REGISTRATION.md, Forecast draws)."""
    groups = defaultdict(list)
    for fit in fits:
        if not fit.forward:
            for origin in fit.origins:
                groups[origin, fit.k].append(fit)
    for (origin, k), group in groups.items():
        seed = seeds.forecast_paths(origin, k)
        name = _uniforms(group[0], origin)
        key = dict(origin=origin, k=k, seed=seed, pick=n)
        pending = []
        for fit in group:
            if not _passed(store, fit, origin):
                continue
            path = _name("paths", fit, origin)
            meta = dict(key, cfg=fit.cfg, arm=fit.arm, uniforms=name)
            if not store.get(path, **meta):
                pending.append((fit, path, meta))
        sealed = store.get(name, **key)
        if sealed and not pending:
            continue
        u, z, _, uniforms = generator.crn(origin, k, n_draws=n)
        if sealed:
            uniforms = store.array(name, "uniforms")
        else:
            store.save(name, key, uniforms=uniforms)
        for fit, path, meta in pending:
            p, count = _picked(store, fit, origin, n)
            data = given.data[_name("fits", fit, origin)]
            f = given.matrices["OBR", None][CELLS[:, 0] == origin] if fit.model == "B1" else None
            pairs, means = _route(fit).paths(fit.model, p, data, u, z, f)
            digest = records.array_sha256(_weights(fit, p, data, uniforms))
            source = store.rows[_name("fits", fit, origin)]["input_sha256"]
            if fit.model == "B1":
                source = {**source, **_forecast_inputs(store, "OBR")}
            store.save(path, {**meta, "R": count, "pick_rule": "floor(i*R/pick)",
                              "w_sha256": digest, "input_sha256": source}, pairs=pairs, means=means)


def _history(store, fit):
    """Form the plug-in means on passed cells only (REGISTRATION.md, A2, A2M)."""
    mu = np.full((len(CELLS), 2), np.nan)
    var_mu = np.full_like(mu, np.nan)
    for origin in fit.origins:
        if _passed(store, fit, origin):
            name = _name("paths", fit, origin)
            here = CELLS[:, 0] == origin
            mu[here] = store.array(name, "pairs").mean(axis=(0, 1))
            var_mu[here] = store.array(name, "means").var(axis=0)
    return mu, var_mu


def _beta_record(mean, chol):
    """Keep only the weight distribution (REGISTRATION.md, A2, A2M and the weight on the OBR)."""
    return {"beta_mean": mean.tolist(), "beta_chol": chol.tolist()}


def _combinations(store, fits, shifts, n, combos, given):
    """Learn in calendar order, with a separate likelihood per signal (REGISTRATION.md, A2, A2M)."""
    groups = defaultdict(list)
    for job in shifts:
        groups[job.base_cfg, job.base].append(job)
    for fit in fits:
        jobs = groups[fit.cfg, fit.arm]
        if fit.forward or not jobs:
            continue
        history = None
        for origin in fit.origins:
            if not _passed(store, fit, origin):
                continue
            seed = seeds.forecast_paths(origin, fit.k)
            pending = []
            for job in jobs:
                name = f"combos/{job.cfg}/{job.treatment}/{job.arm}/{origin}"
                key = dict(cfg=job.cfg, arm=job.arm, treatment=job.treatment, origin=origin,
                           seed=seed, base=job.base, base_cfg=job.base_cfg, kind=job.kind,
                           source=job.source, variant=job.variant)
                if not store.get(name, **key):
                    pending.append((name, key, job))
            if not pending:
                continue
            if history is None:
                history = _history(store, fit)
            mu, var_mu = history
            here = CELLS[:, 0] == origin
            earlier = (CELLS.sum(axis=1) < origin) & np.isfinite(mu).all(axis=1)
            p, count = _picked(store, fit, origin, n)
            data = given.data[_name("fits", fit, origin)]
            pairs = store.array(_name("paths", fit, origin), "pairs")
            z_beta = generator.crn(origin, fit.k, n_draws=n)[2]
            learned = {}
            options = {"covariance": _route(fit).error_covariance} if fit.s == 24 else {}
            sources = store.rows[_name("fits", fit, origin)]["input_sha256"]
            for name, key, job in pending:
                f = given.matrices[job.source, job.variant]
                option = (job.treatment, job.source, job.variant, job.b_mu, job.independent)
                if option not in learned:
                    y = given.outturns[fit.vintage, job.treatment]
                    learned[option] = combos.learn(
                        fit.arm, p, data, earlier, mu, var_mu, y, f,
                        b_mu=job.b_mu, independent=job.independent, **options)
                mean, chol, used = learned[option]
                extra = {}
                if job.kind == "truncated":
                    weights, sampling = combos.truncated(mean, chol, z_beta, seed)
                    extra["beta"] = weights
                    posterior = dict(proposal_mean=mean.tolist(), proposal_chol=chol.tolist(),
                                     beta_mean=weights.mean(axis=0).tolist(),
                                     beta_sd=weights.std(axis=0).tolist(), **sampling)
                    combined = combos.shift(pairs, mu[here], f[here], mean, chol, z_beta,
                                            kind=job.kind, weights=weights)
                else:
                    combined = combos.shift(pairs, mu[here], f[here], mean, chol, z_beta,
                                            kind=job.kind)
                    if job.kind in ("one", "mean"):
                        chol = np.zeros_like(chol)
                    if job.kind == "one":
                        mean, used = np.ones_like(mean), [[], []]
                    posterior = _beta_record(mean, chol)
                source = {**sources, **_forecast_inputs(store, job.source)}
                store.save(name, {**key, "R": count, "pick": n, "used": used,
                                  "input_sha256": source, **posterior}, pairs=combined, **extra)


def _forward(store, fits, combos, given):
    """Share mapping normals and leave latest paths standalone (Forward distributions)."""
    for fit in fits:
        if not fit.forward or not _passed(store, fit, 2026):
            continue
        base = fit.arm
        source = _name("fits", fit, 2026)
        row = store.rows[source]
        name = f"forward/{base}" + ("-s14" if fit.s == 14 else "")
        key = dict(cfg=fit.cfg, arm=base, origin=2026, seed=seeds.forecast_paths(2026, 0),
                   fit_seed=fit.seed(2026), fit_sha256=row["draws_sha256"])
        # Commit the base last. A completed base never needs regeneration for Z_beta.
        mappings = {}
        if fit.cfg == "fwd":
            for mapping in MAPPINGS:
                label = f"{name}-{mapping}"
                meta = dict(key, mapping=mapping, treatment="measured", base_cfg=fit.cfg,
                            history_cfg="k0", cfg="fwd" if mapping == "primary" else "k0-s25")
                if not store.get(label, **meta):
                    mappings[label] = meta
        if store.get(name, **key):
            if mappings:
                raise ValueError(f"missing forward mapping for {base}")
            continue
        rows = diagnostics.retained(store.array(source, "draws"), base)[0]
        p_all = params.unpack(base, rows)
        data = given.data[source]
        pairs, z_beta = generator.forward(base, p_all, data, 0, return_z_beta=True)
        retained = {"R": len(rows), "pick_rule": "all"}
        if mappings:
            history = next(item for item in fits if item.cfg == "k0" and item.arm == base)
            mu, var_mu = _history(store, history)
            y = given.outturns[history.vintage, "measured"].copy()
            y[~np.isfinite(mu)] = np.nan
            sources = {**row["input_sha256"], **_forecast_inputs(store, "OBR"),
                       **_forecast_inputs(store, "forward")}
            for label, meta in mappings.items():
                combined, mean, chol = combos.forward(
                    base, p_all, data, pairs, z_beta, mu, var_mu, y, given.matrices["OBR", None],
                    given.forward, meta["mapping"])
                store.save(label, {**meta, **retained, "input_sha256": sources,
                                   **_beta_record(mean, chol)}, pairs=combined)
                del combined
        store.save(name, {**key, **retained, "input_sha256": row["input_sha256"]}, pairs=pairs)
        del pairs, z_beta


def _check_callables(fits, shifts, combos, forecasts):
    """Resolve the selected plan before claiming any output (REGISTRATION.md, Forecast draws)."""
    def require(module, label, *names):
        for name in names:
            if not callable(getattr(module, name, None)):
                raise ValueError(f"missing callable {label}.{name}")

    require(forecasts, "forecasts", "obr_matrix", "obr_forward")
    if any(job.source != "OBR" for job in shifts):
        require(forecasts, "forecasts", "signal_matrix")
    if shifts or any(fit.cfg == "fwd" for fit in fits):
        require(combos, "combos", "y_matrix")
    if shifts:
        require(combos, "combos", "learn", "shift")
    if any(job.kind == "truncated" for job in shifts):
        require(combos, "combos", "truncated")
    if any(fit.cfg == "fwd" for fit in fits):
        require(combos, "combos", "forward")
    if any(fit.forward for fit in fits):
        require(generator, "generator", "forward")
    if any(not fit.forward for fit in fits):
        require(generator, "generator", "crn")
    if any(not fit.forward and fit.s != 24 for fit in fits):
        require(generator, "generator", "paths", "forecast_weights")
    if any(fit.s == 24 for fit in fits):
        from uprating_model import one_reading

        require(one_reading, "one_reading", "paths", "forecast_weights",
                "gaussian_components", "error_covariance")


def main(argv=None):
    """Verify identity before any work, and publish completed phases (REGISTRATION.md, Outputs)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--stage", choices=("core", "sensitivities", "all"), default="all")
    parser.add_argument("--a0m-forward", type=Path)
    parser.add_argument("--doubled", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.doubled and args.stage == "sensitivities":
        parser.error("--doubled applies to k0 through k4")
    if args.out.resolve().is_relative_to(ROOT):
        # Its files would make the tree dirty, which stops the run after the fits.
        parser.error("--out must lie outside the repository")

    provenance = _provenance()
    _public(provenance)
    fits, shifts, stages = _plan(args.stage, args.doubled)
    from uprating_model import combos, forecasts

    _check_callables(fits, shifts, combos, forecasts)
    imported = _name("fits", IMPORTED, 2026)
    external = None
    if "core" in stages and not (args.out / (imported + ".json")).exists():
        if args.a0m_forward is None:
            parser.error("--a0m-forward is required to import the A0M forward fit")
        external = _forward_fit(args.a0m_forward)
    if args.doubled and not (args.out / "arms.json").is_file():
        raise ValueError("--doubled requires a completed base run under --out")
    store = _Store(args.out, provenance)
    if args.doubled:
        if (store.summary.get("complete") is not True
                or not {"core", "sensitivities"}.issubset(store.summary.get("stages", ()))):
            raise ValueError("--doubled requires a completed base run under --out")
        _check_inventory(store, *_plan("all")[:2])
    if store.resume(stages):
        _check_inventory(store, fits, shifts)
        return 0

    seeds.assert_unique(seeds.all_registered())
    given = _Inputs(store, fits, shifts, combos, forecasts)
    _recheck(store)
    if external is not None:
        row, draws = external
        store.save(imported, {**row, "input_sha256": given.files[imported]}, draws=draws)
    n = N_DRAWS * (2 if args.doubled else 1)
    _fits(store, fits, min(args.workers, MAX_WORKERS), given)
    _recheck(store)
    _paths(store, fits, n, given)
    _recheck(store)
    _combinations(store, fits, shifts, n, combos, given)
    _recheck(store)
    _forward(store, fits, combos, given)
    _recheck(store)
    _check_inventory(store, fits, shifts)
    store.finish(stages, given.code_files)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
