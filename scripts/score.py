#!/usr/bin/env python3
"""Score a committed, complete arm run (REGISTRATION.md, Scores and Outputs).

Repeat with the same private --out to resume. After committing the extended
draw manifest, --doubled adds the five doubled sets to the original results.
"""

import os

if __name__ in ("__main__", "__mp_main__"):
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"

import argparse
import csv
import hashlib
import io
import json
import linecache
import multiprocessing
import re
import subprocess
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from uprating_model import (
    combos, configs, diagnostics, env, forecasts, generator, inference, inputs, params, records, runs,
)
from uprating_model.inference import CELLS, SUBSETS

if __package__:
    from . import fit_arms
else:
    import fit_arms

ROOT = Path(__file__).resolve().parents[1]
SCORING_ONLY = {
    "scripts/score.py", "scripts/score_check.py", "src/uprating_model/cell_scores.py",
    "src/uprating_model/contrasts.py", "src/uprating_model/score_reference.py",
}
MANIFEST = "manifest.sha256"
REJECTED = "REJECTED.json"
FINDER = ".DS_Store"  # Finder writes it when someone opens the folder. It is never published.
OUTPUTS = ("scores.json", "beta.json", "contrasts.json", "forward.json", "provenance.json")
TREATMENTS = ("measured", "suspended")
VARIABLES = ("cpi", "earnings")
METRICS = ("energy", "log")
PRIMARY = "A2M-A0M"
EX_2021 = PRIMARY + "_ex_2021"
TARGETS = CELLS.sum(axis=1)
SIGNAL_NOTES = {
    "S1": "The readings were selected after earlier results on this record.",
    "S3": "The Bank's current estimates of past curves, not the curves as published at the time.",
}


def _table(name):
    """Use only a hash table committed at HEAD (REGISTRATION.md, Forecast draws)."""
    return subprocess.check_output(
        ["git", "--no-optional-locks", "show", "HEAD:data/" + name], cwd=ROOT,
        text=True, stderr=subprocess.DEVNULL)


def _calibration(path):
    """Verify the primary power checkpoint (REGISTRATION.md, Calibration rule)."""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    lines = _table("POWER_HASHES.md").splitlines()
    if not any(line.split("|")[1].strip(" `") == "calibration.json" and digest in line
               for line in lines if line.startswith("|")):
        raise ValueError("unregistered calibration.json")
    row = records.verified(raw, path)
    if row["iid"] is not False:
        raise ValueError("invalid iid field in calibration.json")
    kappas = {name: row["calibration"][name]["kappa"] for name in SUBSETS}
    if not all(np.isfinite(k) and k > 0 for k in kappas.values()):
        raise ValueError("invalid kappa in calibration.json")
    return digest, kappas, {key: row[key] for key in ("provenance", "run") if key in row}


def _inside(root, name):
    """Keep reads and atomic writes inside one directory (REGISTRATION.md, Outputs)."""
    path = root / name
    if not path.is_relative_to(root) or path.resolve() != path:
        raise ValueError("invalid checkpoint path")
    return path


def _manifest(raw):
    """Parse the sorted arm file format (REGISTRATION.md, Forecast draws)."""
    files = {}
    for line in raw.decode().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  \./(.+)", line)
        if not match or match[2] in files or Path(match[2]).as_posix() != match[2]:
            raise ValueError("invalid manifest.sha256")
        files[match[2]] = match[1]
    return files


def _array(root, rows, name, field):
    """Verify the bytes actually used, even after preflight (REGISTRATION.md, Forecast draws)."""
    path = fit_arms._array_files(name)[field]
    raw = _inside(root, path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != rows[name][field + "_sha256"]:
        raise ValueError(f"array checksum mismatch in {path}")
    return np.load(io.BytesIO(raw), allow_pickle=False)


class _Arms:
    """Read-only view of the committed draw inventory (REGISTRATION.md, Outputs)."""

    def __init__(self, root, current):
        self.root = root
        raw = _inside(root, MANIFEST).read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        if self.digest not in re.findall(r"\b[0-9a-f]{64}\b", _table("DRAW_HASHES.md")):
            raise ValueError("unregistered manifest.sha256")
        files = _manifest(raw)
        loaded = {}
        for name, expected in files.items():
            path = _inside(root, name)
            if name.endswith(".json"):
                raw = path.read_bytes()
                actual = hashlib.sha256(raw).hexdigest()
                loaded[name] = (json.loads(raw) if name == runs.MARKER
                                else records.verified(raw, path))
            else:
                actual = records.sha256(path)
            if actual != expected:
                raise ValueError(f"checksum mismatch in {name}")

        self.summary = summary = loaded.pop("arms.json")
        if summary["complete"] is not True:
            raise ValueError("incomplete arms.json")
        marker = loaded.pop(runs.MARKER)
        self.provenance = previous = summary["provenance"]
        self.run = summary["run"]
        if (marker["runner"] != "arms" or marker["run"] != self.run
                or marker["identity"] != runs.identity(previous)):
            raise ValueError("wrong identity in arms.json")
        before, after = summary["code_files"], fit_arms._code_files()
        self.changes = {name: {"arms": before.get(name), "score": after.get(name)}
                        for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
        if self.changes.keys() - SCORING_ONLY:
            raise ValueError("source file mismatch in arms.json")
        if not self.changes and current["code"]["digest"] != previous["code"]["digest"]:
            raise ValueError("code digest mismatch in arms.json")
        if runs.identity(dict(current, code=previous["code"])) != runs.identity(previous):
            raise ValueError("input or environment mismatch in arms.json")

        if summary["records"] != {name: row["sha256"] for name, row in loaded.items()}:
            raise ValueError("record inventory mismatch in arms.json")
        self.rows = {}
        for filename, row in loaded.items():
            if (row["run"] != self.run
                    or runs.identity(row["provenance"]) != runs.identity(previous)):
                raise ValueError(f"wrong identity in {filename}")
            name = filename.removesuffix(".json")
            for field, path in fit_arms._array_files(name).items():
                if path not in files or files[path] != row[field + "_sha256"]:
                    raise ValueError(f"missing or changed array for {name}")
            self.rows[name] = row
        if self.rows["fits/fwd/A0M/2026"]["draws_sha256"] != previous["inputs"]["forward_sha256"]:
            raise ValueError("wrong imported forward fit")

    def get(self, name, **key):
        """Match the arm runner's key checks (REGISTRATION.md, Outputs)."""
        row = self.rows.get(name)
        if row is not None and any(row[k] != v for k, v in key.items()):
            raise ValueError(f"wrong record in {name}")
        return row

    def array(self, name, field):
        """Load a manifest-backed array (REGISTRATION.md, Forecast draws)."""
        return _array(self.root, self.rows, name, field)


def _count(cfg):
    """Double only the Monte Carlo sets (REGISTRATION.md, Monte Carlo check)."""
    return fit_arms.N_DRAWS * (2 if cfg.split("-")[0] in fit_arms.ORIGINAL else 1)


@dataclass
class _Job:
    """One retained pool, shared by all shifts at this origin (Forecast draws)."""

    root: Path
    fit: configs.Fit
    origin: int
    rows: dict
    pending: tuple

    def arrays(self, cfg, treatment, arm):
        """Bind each score to its array inputs (REGISTRATION.md, Outputs)."""
        names = [fit_arms._name("fits", self.fit, self.origin),
                 fit_arms._name("paths", self.fit, self.origin),
                 fit_arms._uniforms(self.fit, self.origin)]
        if arm != self.fit.arm:
            names.append(f"combos/{cfg}/{treatment}/{arm}/{self.origin}")
        return {path: self.rows[name][field + "_sha256"] for name in names
                for field, path in fit_arms._array_files(name).items() if field != "means"}


def _jobs(store, fits, shifts):
    """Validate sources and group combinations before reading targets (REGISTRATION.md, Scores)."""
    fit_arms._check_inventory(store, fits, shifts)
    groups = defaultdict(list)
    for shift in shifts:
        groups[shift.base_cfg, shift.base].append(shift)
    for fit in fits:
        for origin in fit.origins:
            if fit.cfg in fit_arms.ORIGINAL and not fit_arms._original(store, fit, origin)["passed"]:
                continue
            name = fit_arms._name("fits", fit, origin)
            settings = json.loads(json.dumps(fit_arms._settings(fit)))
            row = store.get(name, cfg=fit.cfg, arm=fit.arm, origin=origin, **settings)
            if (type(row["passed"]) is not bool
                    or row["parameters"] != list(params.names(fit.model, nu_fixed=fit.nu_fixed))):
                raise ValueError(f"invalid fit fields in {name}")
            if fit.forward or not row["passed"]:
                continue
            n = _count(fit.cfg)
            path = fit_arms._name("paths", fit, origin)
            uniform = fit_arms._uniforms(fit, origin)
            rows = {name: row, uniform: store.get(uniform, origin=origin, k=fit.k, pick=n),
                    path: store.get(path, origin=origin, cfg=fit.cfg, arm=fit.arm, uniforms=uniform,
                                    pick=n, R=row["retained"])}
            keys = [(fit.cfg, t, fit.arm) for t in TREATMENTS]
            for c in groups[fit.cfg, fit.arm]:
                combo = f"combos/{c.cfg}/{c.treatment}/{c.arm}/{origin}"
                rows[combo] = store.get(combo, cfg=c.cfg, arm=c.arm, origin=origin,
                                        base=fit.arm, base_cfg=fit.cfg, treatment=c.treatment,
                                        source=c.source, variant=c.variant, kind=c.kind, pick=n)
                keys.append((c.cfg, c.treatment, c.arm))
            yield _Job(store.root, fit, origin, rows, tuple(keys))


def _weights(route, fit, p, data, u):
    """Replay the arm runner's scale transformation once (REGISTRATION.md, Log-score w paths)."""
    w = np.empty_like(u)
    for i in range(0, len(w), 128):
        block = slice(i, i + 128)
        part = {key: value[block] for key, value in p.items()}
        w[block] = route.forecast_weights(fit.model, part, data, u[block])
    return w


def _components(route, fit, p, data, w, f=None, **kwargs):
    """Keep the one-reading recursion in bounded blocks (REGISTRATION.md, Sensitivities)."""
    if fit.s != 24:
        return route.gaussian_components(fit.model, p, data, w, f, **kwargs)
    means = np.empty((*w.shape[:2], 4, 2))
    cov = np.empty((*means.shape, 2))
    for i in range(0, len(w), 128):
        block = slice(i, i + 128)
        part = {key: value[block] for key, value in p.items()}
        means[block], cov[block] = route.gaussian_components(
            fit.model, part, data, w[block], f, **kwargs)
    return means, cov


def _score(pairs, y, origin, suspended, means, cov, shift=None):
    """Score whole paths and each eligible marginal (REGISTRATION.md, Scores and Treatments)."""
    from uprating_model import cell_scores

    if suspended:
        pairs = cell_scores.suspend(pairs, origin)
        y = y.copy()
        if 1 <= 2021 - origin <= 4:
            y[2020 - origin, 1] = y[2020 - origin, 0]
    cells = {}
    for i, target in enumerate(y):
        cpi_only = suspended and origin + i + 1 == 2021
        d = 1 if cpi_only else 2
        x = pairs[:, :, i, :d]
        energy = cell_scores.energy(x.swapaxes(0, 1), target[:d])
        centre = means[:, :, i]
        if shift is not None:
            centre = centre + shift[:, None, i]
        log, concentration = cell_scores.log_score(centre, cov[:, :, i], target, cpi_only=cpi_only)
        crps, inside, mean = [None, None], [None, None], [None, None]
        for k in range(d):
            values = x[:, :, k].reshape(-1)
            crps[k] = cell_scores.crps(values, float(target[k]))
            inside[k] = cell_scores.interval_80(values, float(target[k]))
            mean[k] = float(values.mean())
        cells[str(i + 1)] = dict(energy=energy, log=log, concentration=concentration,
                                 crps=crps, inside_80=inside, mean=mean)
    return dict(cells=cells, path=cell_scores.path_scores(pairs, y, origin),
                rule=cell_scores.rule_statistics(pairs, y, origin, suspended))


def _worker(job):
    """Reconstruct one fit and score both treatments and its shifts (REGISTRATION.md, Scores)."""
    fit, o = job.fit, job.origin
    n = _count(fit.cfg)
    name = fit_arms._name("fits", fit, o)
    path = fit_arms._name("paths", fit, o)
    meta = job.rows[path]
    if (meta["uniforms"] != fit_arms._uniforms(fit, o) or meta["pick"] != n
            or meta["R"] != job.rows[name]["retained"]):
        raise ValueError(f"invalid path fields in {path}")
    chains = _array(job.root, job.rows, name, "draws")
    retained = diagnostics.retained(chains, fit.model)[0]
    if len(retained) != meta["R"]:
        raise ValueError(f"retained count mismatch in {path}")
    nu_fixed = 30 if fit.s == 23 else None
    p = params.unpack(fit.model, retained[diagnostics.pick(len(retained), n)], nu_fixed=nu_fixed)
    data = configs.data(fit, o)
    if fit.s == 24:
        from uprating_model import one_reading as route
    else:
        route = generator
    w = _weights(route, fit, p, data, _array(job.root, job.rows, meta["uniforms"], "uniforms"))
    if w.shape != (n, 200, 5) or records.array_sha256([w]) != meta["w_sha256"]:
        raise ValueError(f"w_sha256 mismatch in {path}")

    base = _array(job.root, job.rows, path, "pairs")
    mu = base.mean(axis=(0, 1))
    here = CELLS[:, 0] == o
    obr = forecasts.obr_matrix()[here]
    targets = inputs.scoring_outturns(o, fit.vintage)
    y = np.array([targets[str(o + h)] for h in range(1, 5)], dtype=np.float64)
    output = {}
    signals = {}
    for cfg, treatment, arm in job.pending:
        kwargs = {}
        shift = None
        if arm == fit.arm:
            pairs = base
            if fit.model == "B1":
                kwargs["f"] = obr
        else:
            combo = f"combos/{cfg}/{treatment}/{arm}/{o}"
            row = job.rows[combo]
            if (row["base_cfg"], row["base"], row["treatment"]) != (fit.cfg, fit.arm, treatment):
                raise ValueError(f"wrong combination source in {combo}")
            pairs = _array(job.root, job.rows, combo, "pairs")
            f = obr
            if row["source"] != "OBR":
                key = row["source"], row["variant"]
                if key not in signals:
                    signals[key] = forecasts.signal_matrix(key[0], variant=key[1])[here]
                f = np.where(np.isnan(signals[key]), mu, signals[key])
            if row["kind"] == "truncated":
                # Condition on each accepted vector. Do not integrate the Gaussian proposal.
                accepted = _array(job.root, job.rows, combo, "beta")
                shift = accepted.swapaxes(1, 2) * (f - mu)
            else:
                mean = np.asarray(row["beta_mean"])
                chol = np.asarray(row["beta_chol"])
                if row["kind"] in ("one", "mean"):
                    chol = np.zeros_like(chol)
                if row["kind"] == "one":
                    mean = np.ones_like(mean)
                kwargs = dict(f=f, mu_B=mu, beta_mean=mean, beta_chol=chol)
        if pairs.shape != (n, 2, 4, 2):
            raise ValueError(f"invalid pairs in {cfg}")
        means, cov = _components(route, fit, p, data, w, **kwargs)
        scored = _score(pairs, y, o, treatment == "suspended", means, cov, shift)
        del means, cov
        output[cfg, treatment, arm] = dict(
            cfg=cfg, arm=arm, treatment=treatment, origin=o, arrays=job.arrays(cfg, treatment, arm),
            w_sha256=meta["w_sha256"], **scored)
    return output


class _Output:
    """Parent-only sealed score records (REGISTRATION.md, Outputs)."""

    def __init__(self, root, arms, current, calibration, jobs, doubled):
        if root.is_relative_to(arms.root) or arms.root.is_relative_to(root):
            raise ValueError("overlapping output and draw directories")
        self.root = root
        self.identity = dict(arms_run=arms.run, arms_code=arms.provenance["code"]["digest"],
                             inputs=current["inputs"]["digest"], calibration=calibration,
                             scoring_code=current["code"]["digest"])
        for name in (runs.LOCK, runs.MARKER):
            _inside(root, name)
        if root.exists() and not (root / runs.MARKER).exists():
            if any(p.name != runs.LOCK and not records.is_temporary(p) for p in root.iterdir()):
                raise ValueError("unclaimed score directory is not empty, use a fresh --out")
        self.run = runs.claim(root, "score", dict(current, conditioning=self.identity), ROOT)
        if _inside(root, REJECTED).exists():
            raise ValueError("scoring inputs changed during this run, use a fresh --out")
        self.header = {"run": self.run, "identity": self.identity}
        self.cells = defaultdict(dict)
        self.paths = {}
        self.pending = []
        for job in jobs:
            for cfg, t, arm in job.pending:
                name = f"cells/{cfg}/{t}/{arm}/{job.origin}.json"
                self.paths[name] = (job, (cfg, t, arm))
        manifest = _inside(root, MANIFEST)
        previous = _manifest(manifest.read_bytes()) if manifest.exists() else {}
        files = {}
        self.published = {}
        for path in root.rglob("*"):
            if path.is_symlink():
                raise ValueError("symlink in score output")
            name = path.relative_to(root).as_posix()
            if not path.is_file() or name in (runs.LOCK, MANIFEST, REJECTED) or path.name == FINDER:
                continue
            if records.is_temporary(path):
                path.unlink()
                continue
            if name != runs.MARKER and name not in OUTPUTS and name not in self.paths:
                raise ValueError(f"unexpected file in score output: {name}")
            raw = path.read_bytes()
            files[name] = hashlib.sha256(raw).hexdigest()
            if name == runs.MARKER:
                continue
            row = records.verified(raw, path)
            if any(row[k] != v for k, v in self.header.items()):
                raise ValueError(f"wrong score identity in {name}")
            if name in OUTPUTS:
                if row["file"] != name or (row["doubled"] and not doubled):
                    raise ValueError(f"wrong summary in {name}")
                if row["doubled"] == doubled:
                    self.published[name] = row
            else:
                job, key = self.paths[name]
                cfg, t, arm = key
                source = job.rows[fit_arms._name("paths", job.fit, job.origin)]
                if ((row["cfg"], row["treatment"], row["arm"]) != key
                        or row["origin"] != job.origin or row["arrays"] != job.arrays(*key)
                        or row["w_sha256"] != source["w_sha256"]):
                    raise ValueError(f"score inputs changed in {name}")
                self.cells[key][job.origin] = row
        if manifest.exists() and files != previous:
            raise ValueError("score manifest mismatch")
        for job in jobs:
            job.pending = tuple(key for key in job.pending if job.origin not in self.cells[key])
            if job.pending:
                self.pending.append(job)
        if self.pending:
            self.published.clear()
        self.complete = bool(previous) and self.published.keys() == set(OUTPUTS)
        if not self.complete:
            # An extension invalidates the old publication before the first new record.
            manifest.unlink(missing_ok=True)
        self.doubled = doubled

    def save(self, job, rows):
        """Publish only missing records (REGISTRATION.md, Scores)."""
        if rows.keys() != set(job.pending):
            raise ValueError("incomplete score job")
        for key, row in rows.items():
            cfg, t, arm = key
            name = f"cells/{cfg}/{t}/{arm}/{job.origin}.json"
            self.cells[key][job.origin] = records.write(
                _inside(self.root, name), {**row, **self.header})

    def summary(self, name, build, *args):
        """Reuse verified summaries after an interrupted publication (REGISTRATION.md, Outputs)."""
        if name in self.published:
            return self.published.pop(name)
        body = build(*args)
        return records.write(_inside(self.root, name), {
            **body, **self.header, "file": name, "doubled": self.doubled})

    def finish(self):
        """Publish the manifest last (REGISTRATION.md, Outputs)."""
        files = sorted([runs.MARKER, *self.paths, *OUTPUTS])
        text = "".join(f"{records.sha256(_inside(self.root, name))}  ./{name}\n" for name in files)
        records.write_text(_inside(self.root, MANIFEST), text)


def _dispatch(out, current, workers):
    """Bound live jobs and write only in the parent (REGISTRATION.md, Scores)."""
    if not out.pending:
        return
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=env.check_worker,
        initargs=(str(ROOT), current["code"]["digest"], current["inputs"]["digest"]),
    ) as pool:
        pending = {}

        def collect():
            future = next(as_completed(pending))
            job = pending.pop(future)
            out.save(job, future.result())

        try:
            for job in out.pending:
                pending[pool.submit(_worker, job)] = job
                if len(pending) == 2 * workers:
                    collect()
            while pending:
                collect()
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def _csv(name):
    """Read a dated selection or coverage table (REGISTRATION.md, Data)."""
    with (ROOT / "data" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _masks():
    """Read the fixed signal sets, including both S3 windows (REGISTRATION.md, Multiplicity)."""
    covered = defaultdict(set)
    for row in _csv("signal_family.csv"):
        covered[row["signal"]].add((int(row["origin"]), int(row["h"])))
    for row in _csv("dates/s3_coverage.csv"):
        if row["covered"] == "True":
            for s, variant in (("k0-s19", "eight_month"), ("k0-s20", "september")):
                if row["variant"] == forecasts._S3_FORWARD[variant]:
                    covered[s].add((int(row["origin"]), int(row["h"])))
    return {key: np.array([tuple(cell) in values for cell in CELLS])
            for key, values in covered.items()}


def _registered(masks, cfg, name):
    """Restrict only the contrast's own cells (REGISTRATION.md, Signals)."""
    if name == EX_2021:
        return TARGETS != 2021
    if name == "S3" and cfg in ("k0-s19", "k0-s20"):
        return masks[cfg]
    return masks[name] if name in ("S1", "S2", "S3", "S4", "S5") else inference.TEST_B


def _values(rows, field, width=None):
    """Align per-origin fields with the full cell grid (REGISTRATION.md, Scores)."""
    shape = (len(CELLS),) if width is None else (len(CELLS), width)
    values = np.full(shape, np.nan)
    for i, (origin, h) in enumerate(CELLS):
        if origin in rows:
            values[i] = rows[origin]["cells"][str(h)][field]
    return values


def _average(x):
    """Leave unsupported horizons unavailable (REGISTRATION.md, Scores)."""
    finite = x[np.isfinite(x)]
    return float(finite.mean()) if len(finite) else None


def _target_mean(x, mask):
    """Weight target years equally (REGISTRATION.md, Paired differences and inference)."""
    keep = mask & np.isfinite(x)
    if not keep.any():
        return {"mean": None, "part_2021_23": None, "reason": "no scored cells"}
    years, means = inference.target_years(x[keep], CELLS[keep])
    part = means[(years >= 2021) & (years <= 2023)].sum() / len(years)
    return {"mean": float(means.mean()), "part_2021_23": float(part)}


def _references(vintage):
    """Use fixed calendar months throughout the 2022 bridge (REGISTRATION.md, Scores)."""
    from uprating_model import cell_scores

    data = inputs.arm_data(2022, vintage)
    indices = inference.ORIGINS - data["start"] - 1
    fixed = np.vstack((data["z"], data["z_o"]))[indices]
    return cell_scores.reference_means(forecasts.obr_matrix(), data["s"][indices],
                                      fixed[:, 0], fixed[:, 1])


def _published():
    """Read the chronological reproduction rows (REGISTRATION.md, A1 and A1′)."""
    path = env.triple_lock_src().parent / "data/b1/backtest.json"
    return json.loads(path.read_text(encoding="utf-8"))["hold_outs"]["chronological"]["rows"]


def _arm_summary(rows, mask, y, references, suspended):
    """Use identical scored cells in all five RMSE rows (REGISTRATION.md, Scores)."""
    from uprating_model import cell_scores

    mean = _values(rows, "mean", 2)
    keep = mask & np.isfinite(mean[:, 0])
    valid = keep[:, None] & np.isfinite(mean)
    target = np.where(valid, y, np.nan)
    rmse = {}
    for test, subset in SUBSETS.items():
        rmse[test] = {name: cell_scores.rmse(np.where(valid, point, np.nan), target, keep & subset)
                      for name, point in {"arm": mean, **references}.items()}
    coverage = _values(rows, "inside_80", 2)
    crps = _values(rows, "crps", 2)
    concentration = _values(rows, "concentration")[keep]
    summaries = {}
    for test in ("test_a", "test_b"):
        origins = np.unique(CELLS[SUBSETS[test], 0])
        selected = [rows[o]["rule"] for o in origins if o in rows]
        summaries[test] = cell_scores.rule_summary(selected, suspended, len(origins))
    by_origin = {str(o): {"cells": {}, "path": row["path"], "rule": row["rule"]}
                 for o, row in rows.items()}
    for o, h in CELLS[keep]:
        by_origin[str(o)]["cells"][str(h)] = rows[o]["cells"][str(h)]
    return {
        "means": {field: _target_mean(_values(rows, field), mask) for field in METRICS},
        "crps": {v: _average(crps[keep, k]) for k, v in enumerate(VARIABLES)},
        "coverage_80": {v: {str(h): _average(coverage[keep & (CELLS[:, 1] == h), k])
                            for h in range(1, 5)} for k, v in enumerate(VARIABLES)},
        "concentration": ({"minimum": float(concentration.min()),
                           "median": float(np.median(concentration))} if len(concentration) else
                          {"minimum": None, "median": None, "reason": "no scored cells"}),
        "rmse": rmse, "rule_summary": summaries,
        "origins": by_origin,
        "scored": CELLS[keep].tolist(),
    }


def _scores(cells, schedule, masks):
    """Summarise arms separately by seed set and treatment (REGISTRATION.md, Scores)."""
    result = {
        "fixed_month_late": ["January 2020 CPI", "January 2021 CPI", "October–December 2020 KAC3"],
        "signal_notes": SIGNAL_NOTES,
        "signal_paths": "S2–S4 use whole paths for path and rule scores, retaining base draws "
                        "at uncovered positions.",
        "unavailable": "A null coverage rate or mean indicates no eligible observations.",
    }
    references = {v: _references(v) for v in inputs.VINTAGES}
    targets = {(v, t): combos.y_matrix(v, t) for v in inputs.VINTAGES for t in TREATMENTS}
    for cfg, arms in schedule.items():
        vintage = "latest" if cfg in ("k0-s14", "a1") else "as_published"
        for t in TREATMENTS:
            table = result.setdefault(cfg, {}).setdefault(t, {})
            for arm in sorted(arms):
                mask = _registered(masks, cfg, arm)
                table[arm] = _arm_summary(cells[cfg, t, arm], mask, targets[vintage, t],
                                          references[vintage], t == "suspended")
    result["a1_reproduction"] = {
        "published": _published(), "vintage": "latest",
        "reproduced": {t: [row["rule"] for _, row in sorted(cells["a1", t, "A1"].items())]
                       for t in TREATMENTS},
    }
    return result


def _beta(arms, schedule):
    """Use marginal SDs and the accepted truncated draws' moments (REGISTRATION.md, Outputs)."""
    result = {}
    for name, row in arms.rows.items():
        forward = name.startswith("forward/") and "mapping" in row
        if not forward and (not name.startswith("combos/") or row["cfg"] not in schedule):
            continue
        sd = row.get("beta_sd")
        if sd is None:
            sd = np.linalg.norm(np.asarray(row["beta_chol"]), axis=-1).tolist()
        table = result.setdefault(row["cfg"], {}).setdefault(row["treatment"], {})
        table.setdefault(row["arm"], {})[str(row["origin"])] = {
            "base": row.get("base", row["arm"]), "base_cfg": row["base_cfg"],
            "source": row.get("source", "OBR"), "variant": row.get("variant"),
            "kind": row.get("kind", "draw"), "mapping": row.get("mapping"),
            **{v: {"mean": row["beta_mean"][k], "sd": sd[k]} for k, v in enumerate(VARIABLES)}}
    return result


def _encompassing(arms, fits):
    """Use every retained forward draw and original histories (REGISTRATION.md, Encompassing)."""
    from uprating_model import contrasts

    result = {}
    for fit in fits:
        if fit.cfg != "fwd":
            continue
        base = fit.arm
        name = fit_arms._name("fits", fit, 2026)
        if not arms.rows[name]["passed"]:
            result[base] = {t: {"reason": "forward fit failed the convergence gate"}
                            for t in TREATMENTS}
            continue
        history = next(f for f in fits if f.cfg == "k0" and f.arm == base)
        mu, var_mu = fit_arms._history(arms, history)
        retained = diagnostics.retained(arms.array(name, "draws"), base)[0]
        if len(retained) != arms.rows[name]["retained"]:
            raise ValueError(f"retained count mismatch in {name}")
        p = params.unpack(base, retained)
        data = configs.data(fit, 2026)
        result[base] = {}
        for t in TREATMENTS:
            y = combos.y_matrix(history.vintage, t)
            systems = combos.system(base, p, data, inference.TEST_B, mu, var_mu,
                                    y, forecasts.obr_matrix())
            estimate = contrasts.encompassing(systems)
            if t == "measured":
                mean = np.array([estimate[v]["by_horizon"]["mean"] for v in VARIABLES])
                sd = np.array([estimate[v]["by_horizon"]["sd"] for v in VARIABLES])
                for mapping in fit_arms.MAPPINGS:
                    source = f"forward/{base}-{mapping}"
                    stored = arms.rows[source]
                    if not np.allclose(mean, stored["beta_mean"], rtol=0, atol=1e-10):
                        raise ValueError(f"encompassing beta_mean mismatch in {source}")
                    expected_sd = np.linalg.norm(stored["beta_chol"], axis=-1)
                    if not np.allclose(sd, expected_sd, rtol=0, atol=1e-10):
                        raise ValueError(f"encompassing beta_sd mismatch in {source}")
            result[base][t] = estimate
    return result


def _source(cfg, arm, x, mask):
    """Report both sides on the paired sample (REGISTRATION.md, Paired differences and inference)."""
    return dict(arm=arm, cfg=cfg, seed_set=cfg.split("-")[0], draws=_count(cfg),
                **_target_mean(x, mask))


def _kappas(kappas, cfg, treatment, name, metric):
    """Use separate critical values only where calibrated (REGISTRATION.md, Calibration rule)."""
    if ("-s" not in cfg and treatment == "measured" and name == PRIMARY and metric == "energy"):
        return kappas
    return dict.fromkeys(SUBSETS, kappas["test_b"])


def _beside(cfg, treatment, name, metric):
    """Point to shared descriptive results (REGISTRATION.md, Beside every verdict)."""
    annual = name == "A2-A0"
    base, arm = ("A0", "A2") if annual else ("A0M", "A2M")
    seed = cfg.split("-")[0]
    first = "k0d" if seed in fit_arms.ORIGINAL else "k0"
    return {
        "posterior_mean": [seed, treatment, f"{arm}_betamean-{base}", metric],
        "truncated": [first + "-s12", treatment, f"{arm}-{base}", metric],
        "encompassing": ["encompassing", base, treatment],
    }


def _comparison(cfg, changed, t, name, definition, cells, masks, kappas):
    """Fall back only for unscheduled arms, never for failed fits (REGISTRATION.md, Sensitivities)."""
    from uprating_model import contrasts

    arm, comparator, kind = definition
    fallback = "k0d" if cfg == "k0d-s12" else "k0"
    a = cfg if arm in changed else fallback
    b = cfg if comparator in changed else fallback
    mask = _registered(masks, cfg, name)
    sensitivity = "-s" in cfg or kind == "beside" or name == EX_2021
    label = {
        "primary": "primary" if t == "measured" else "sensitivity",
        "secondary": "secondary, unadjusted, one of six contrasts under two treatments",
        "signal": "Holm-adjusted signal" if t == "measured" else "descriptive signal",
        "beside": "sensitivity",
    }[kind]
    if cfg not in ("k0", "k0d"):
        label = "seed set for the Monte Carlo check"
    if sensitivity:
        label = "sensitivity"
    log_label = {
        "primary": "primary contrast, secondary score",
        "Holm-adjusted signal": "signal, secondary score, unadjusted",
    }.get(label, label + ", secondary score")
    result = {}
    for metric in METRICS:
        left = _values(cells[a, t, arm], metric)
        right = _values(cells[b, t, comparator], metric)
        delta = left - right
        paired = mask & np.isfinite(delta)
        row = contrasts.contrast(delta, mask, _kappas(kappas, cfg, t, name, metric))
        row.update(label=label if metric == "energy" else log_label,
                   score_role="primary" if metric == "energy" else "secondary",
                   verdict_bearing=False, sentence=None,
                   arm=_source(a, arm, left, paired),
                   comparator=_source(b, comparator, right, paired),
                   registered=CELLS[mask].tolist(),
                   drop_reason="fit failed the convergence gate" if (mask & ~paired).any() else None,
                   beside=_beside(cfg, t, name, metric))
        if name in SIGNAL_NOTES:
            row["qualification"] = SIGNAL_NOTES[name]
        result[metric] = row
    return result


def _family(table, names):
    """Keep unavailable signals in the measured energy family (REGISTRATION.md, Multiplicity)."""
    from uprating_model import contrasts

    rows = {s: table[s]["energy"] for s in names}
    adjusted = contrasts.signal_family({s: row if row["cells"] else None
                                        for s, row in rows.items()})
    for s, row in rows.items():
        row["holm"] = adjusted[s]


def _comparisons(cells, schedule, masks, kappas):
    """Build the exact contrast set for each refit (REGISTRATION.md, Wording, fixed in advance)."""
    from uprating_model import contrasts

    results = {}
    signals = [name for name, (_, _, kind) in contrasts.CONTRASTS.items() if kind == "signal"]
    for cfg, changed in schedule.items():
        if cfg == "a1":
            continue
        sensitivity = "-s" in cfg
        results[cfg] = {}
        for t in TREATMENTS:
            table = results[cfg][t] = {}
            definitions = dict(contrasts.CONTRASTS)
            if t == "suspended" and not sensitivity:
                definitions[EX_2021] = definitions[PRIMARY]
            for name, definition in definitions.items():
                arm, comparator, kind = definition
                if sensitivity and (kind == "beside" or changed.isdisjoint((arm, comparator))):
                    continue
                table[name] = _comparison(cfg, changed, t, name, definition, cells, masks, kappas)
            if t == "measured" and not sensitivity:
                _family(table, signals)
    return results


def _check(results, sets, t, name, metric, kappas):
    """Compare like cells across sets, keeping their own verdicts (REGISTRATION.md, Monte Carlo check)."""
    from uprating_model import contrasts

    rows = [results[cfg][t][name][metric] for cfg in sets]
    deltas = np.full((len(sets), len(CELLS)), np.nan)
    indices = {tuple(cell): i for i, cell in enumerate(CELLS)}
    for delta, row in zip(deltas, rows):
        for o, h, _, value in row["cells"]:
            delta[indices[o, h]] = value
    common = np.isfinite(deltas).all(axis=0)
    stats = []
    for cfg, row, delta in zip(sets, rows, deltas):
        if not np.array_equal(common, np.isfinite(delta)):
            row = contrasts.contrast(delta, common, _kappas(kappas, cfg, t, name, metric))
        stats.append(row["subsets"]["test_b"])
    values = [s["statistic"] for s in stats]
    reason = next((s["reason"] for s in stats if s["reason"]), None)
    if reason:
        check = dict(sd=None, limit=None, exceeded=None, reason=reason)
    else:
        check = contrasts.monte_carlo_check(values, stats[0]["se"])
    # The check covers the primary energy contrast and unadjusted log scores.
    return dict(**check, cells=CELLS[common].tolist(), statistics=values, sets=list(sets),
                outcomes=[row["subsets"]["test_b"]["outcome"] for row in rows])


def _monte_carlo(results, kappas, doubled):
    """Double once and select each reported statistic independently (Monte Carlo check)."""
    checks = {}
    for t in TREATMENTS:
        checks[t] = {}
        for name in results["k0"][t]:
            entry = checks[t][name] = {}
            for metric in METRICS:
                if metric == "energy" and (t != "measured" or name != PRIMARY):
                    continue
                item = entry[metric] = {}
                item["original"] = _check(results, fit_arms.SETS, t, name, metric, kappas)
                if doubled:
                    item["doubled"] = _check(results, tuple(fit_arms.ORIGINAL), t, name, metric,
                                             kappas)
                tripped = item["original"]["exceeded"]
                if tripped and not doubled:
                    item.update(reported=None, reason="awaiting doubled draws")
                    continue
                chosen = "k0d" if tripped else "k0"
                row = results[chosen][t][name][metric]
                item.update(reported="doubled" if tripped else "original", cfg=chosen,
                            draws=_count(chosen), cells=[cell[:2] for cell in row["cells"]],
                            statistic=row["subsets"]["test_b"]["statistic"],
                            result=[chosen, t, name, metric])
    return checks


def _verdicts(results):
    """Let one row carry each verdict, from the draws its own check selects (Wording, fixed in advance)."""
    from uprating_model import contrasts

    for name, (_, _, kind) in contrasts.CONTRASTS.items():
        for t in TREATMENTS:
            if kind == "beside" or (kind != "secondary" and t == "suspended"):
                continue
            # Only the primary's energy statistic has a check. It has no row until any doubled draws exist.
            item = results["monte_carlo"][t][name].get("energy", {"cfg": "k0"})
            if item.get("cfg") is None:
                continue
            row = results[item["cfg"]][t][name]["energy"]
            row["verdict_bearing"] = True
            if row["subsets"]["test_b"]["outcome"] is not None:
                row["sentence"] = contrasts.sentence(name, row, t, family=row.get("holm"))


def _contrasts(arms, fits, cells, schedule, masks, kappas, doubled):
    """Collect the registered paired results and their shared checks (REGISTRATION.md, Outputs)."""
    results = _comparisons(cells, schedule, masks, kappas)
    results["monte_carlo"] = _monte_carlo(results, kappas, doubled)
    _verdicts(results)
    results["encompassing"] = _encompassing(arms, fits)
    results["sensitivities"] = {
        "15": "suspended treatment, including the primary without target 2021",
        "16": "Only the 2020 and 2021 base fits change readings. Differences at the other "
              "eleven origins reflect Monte Carlo variation. Combinations also use earlier forecasts.",
        "17": configs.NOT_TESTED["17"],
        "18": "The 2010 and 2011 origins retain the registered wedge.",
        "21": "bootstrap/2", "22": "bootstrap/4",
        "25": "forward.json by_target_year", "26": "power.json iid",
    }
    return results


def _forward(arms, results):
    """Label every path distribution with the paired evidence (Forward distributions)."""
    from uprating_model import cell_scores

    result = {
        "mapping": "Weights learned at spring origins apply at an autumn origin. "
                   "The 2027 weight is an extrapolation.",
        "primary_horizons": [1, 1, 2, 3], "by_target_year_horizons": [1, 2, 3, 4],
    }
    for base, combined, label in (("A0M", "A2M", "primary"), ("A0", "A2", "secondary")):
        contrast = f"{combined}-{base}"
        for suffix in ("", "-primary", "-by_target_year", "-s14"):
            latest = suffix == "-s14"
            cfg = "k0-s14" if latest else "k0"
            if base == "A0M" and not latest:
                check = results["monte_carlo"]["measured"][PRIMARY]["energy"]
                cfg = check.get("cfg")
            stat = (results[cfg]["measured"][contrast]["energy"]["subsets"]["test_b"]
                    if cfg else {"outcome": None, "reason": "awaiting doubled draws"})
            verdict = None if latest else stat["outcome"]
            supported = dict(zip(inference.VERDICTS, (combined, base, "inconclusive"))).get(verdict)
            key = base + suffix
            name = "forward/" + key
            if name not in arms.rows:
                result[key] = {"reason": "forward fit failed the convergence gate"}
                continue
            pairs = arms.array(name, "pairs")
            years = list(range(2027, 2039 if suffix in ("", "-s14") else 2031))
            result[key] = {
                "summary": cell_scores.forward_summary(pairs, years), "years": years,
                "label": "sensitivity" if latest or suffix == "-by_target_year" else label,
                "pair": label, "contrast": contrast, "verdict_cfg": cfg,
                "draws_cfg": "k0-s14" if latest else "fwd", "verdict": verdict,
                "outcome": stat["outcome"], "verdict_bearing": suffix in ("", "-primary"),
                "reason": "latest-vintage sensitivity" if latest else stat["reason"],
                "supported": supported, "pairs_sha256": arms.rows[name]["pairs_sha256"],
            }
            del pairs
    return result


def _provenance(arms, current, fits, power):
    """Record file, release and selection metadata without observations (REGISTRATION.md, Outputs)."""
    readings, releases, cached = {}, {}, {}
    for fit in fits:
        if fit.arm != "A0M":
            continue
        for o in fit.origins:
            key = (fit.vintage, fit.start, fit.forward, fit.s if fit.s in (16, 24) else None, o)
            if key not in cached:
                data = configs.data(fit, o)
                sources = data["sources"]
                for field in ("latest_release_dates", "stand_in_release_dates"):
                    if field in sources:
                        releases[field] = sources[field]
                for observation in sources["observations"]:
                    series = observation["series"]
                    period = f"{observation['year']}-{observation.get('month', '')}"
                    releases.setdefault(fit.vintage, {}).setdefault(series, {})[period] = {
                        k: observation[k] for k in ("release_date", "source", "status")
                        if k in observation}
                first = sources.get("earnings_first_release_years", []) if fit.s != 24 else []
                cached[key] = {
                    "history": int(np.isfinite(data["z"][:, 1]).sum()),
                    "at_origin": int(not fit.forward and np.isfinite(data["z_o"][1])),
                    "first_releases": len(first), "first_release_years": first,
                    "months": data.get("z_months"), "vintage": fit.vintage,
                    "information_date": sources.get("information_date"),
                    "information_source": sources.get("information_source"),
                }
            readings[fit_arms._name("fits", fit, o)] = cached[key]
    fetch = ROOT / "data/provenance/fetch.jsonl"
    with fetch.open(encoding="utf-8") as stream:
        signal_files = [{k: row.get(k) for k in ("id", "component", "url", "fetched_at", "sha256")}
                        for row in map(json.loads, stream)
                        if row["component"] in ("hmt", "boe-s3", "boe-s4", "boe-s5")]
    dates = "dates/efo_publication_dates.csv"
    imported = arms.rows["fits/fwd/A0M/2026"]
    return {
        "arms": arms.provenance, "score": current, "scoring_changes": arms.changes,
        "power": power, "imported_forward": {"run": imported["original_run"],
                                             "provenance": imported["original_provenance"]},
        "manifest_sha256": arms.digest,
        "input_sha256": {name: row["input_sha256"] for name, row in arms.rows.items()
                         if "input_sha256" in row},
        "information_dates": _csv("dates/information_dates.csv"),
        "publication_dates": _csv(dates) if (ROOT / "data" / dates).exists() else [],
        "selections": _csv("dates/selections.csv"), "editions": _csv("dates/editions.csv"),
        "curve_dates": {r["origin"]: r["curve_date"] for r in _csv("dates/s3_coverage.csv")},
        "release_dates": releases, "earnings_readings": readings,
        "vintage_choice": (ROOT / "data/dates/vintage_choice.md").read_text(encoding="utf-8"),
        "missing_releases": _csv("dates/missing_releases.csv"),
        "signal_family": (ROOT / "data/SIGNAL_FAMILY.md").read_text(encoding="utf-8"),
        "signal_notes": SIGNAL_NOTES, "signal_files": signal_files,
        "not_tested": arms.summary["not_tested"], "failed_fits": arms.summary["failed_fits"],
    }


def _check_inputs(out, current, arms, calibration):
    """Block reuse of records if the scoring inputs cannot be verified (Outputs)."""
    reason = "scoring inputs changed"
    try:
        if (runs.identity(fit_arms._provenance()) != runs.identity(current)
                or records.sha256(_inside(arms.root, MANIFEST)) != arms.digest
                or records.sha256(calibration) != out.identity["calibration"]):
            raise ValueError(reason)
    except Exception:
        records.write(_inside(out.root, REJECTED), {**out.header, "reason": reason})
        raise


def _run(args):
    """Complete every start check before requesting any scoring outturn (REGISTRATION.md, Outputs)."""
    started = time.monotonic()
    current = fit_arms._provenance()
    arms = _Arms(args.arms.resolve(), current)
    fits, shifts, stages = fit_arms._plan("all")
    if args.doubled:
        more, extra, added = fit_arms._plan("all", True)
        fits.extend(more)
        shifts.extend(extra)
        stages.extend(added)
    if not set(stages) <= set(arms.summary["stages"]):
        raise ValueError("incomplete stages in arms.json")
    jobs = list(_jobs(arms, fits, shifts))
    calibration, kappas, power = _calibration(args.calibration)
    out = _Output(args.out.resolve(), arms, current, calibration, jobs, args.doubled)
    if not out.complete:
        _dispatch(out, current, args.workers)
        _check_inputs(out, current, arms, args.calibration)
        schedule = defaultdict(set)
        for item in (*fits, *shifts):
            if not isinstance(item, configs.Fit) or not item.forward:
                schedule[item.cfg].add(item.arm)
        masks = _masks()
        out.summary("scores.json", _scores, out.cells, schedule, masks)
        out.summary("beta.json", _beta, arms, schedule)
        results = out.summary("contrasts.json", _contrasts, arms, fits, out.cells, schedule,
                              masks, kappas, args.doubled)
        out.summary("forward.json", _forward, arms, results)
        out.summary("provenance.json", _provenance, arms, current, fits, power)
        _check_inputs(out, current, arms, args.calibration)
        out.finish()
    print(f"jobs={len(out.pending)} records={len(out.paths)} seconds={time.monotonic() - started:.3f}")
    return 0


def _calls(error):
    """List the calls behind a failure, in a worker too (REGISTRATION.md, On failure)."""
    remote = re.findall(r'File "([^"]+)", line (\d+), in (\S+)', str(error.__cause__ or ""))
    return ([(Path(file), int(line), name) for file, line, name in remote]
            or [(Path(f.filename), f.lineno, f.name) for f in traceback.extract_tb(error.__traceback__)])


def _report(error):
    """Name the failure and its place, with no observation or result (REGISTRATION.md, Outputs)."""
    calls = _calls(error)
    file, line, _ = calls[-1]
    # These files' own messages name fields and paths. Any other message could hold a value.
    own = (type(error) is ValueError and file.name in ("score.py", "fit_arms.py", "records.py", "runs.py")
           and linecache.getline(str(file), line).strip().startswith("raise ValueError("))
    place = " > ".join(f"{file.name}:{line} {name}" for file, line, name in calls[-4:])
    return f"{type(error).__name__}{f': {error}' if own else ''} ({place})"


def main(argv=None):
    """Run with bounded parallelism and value-free diagnostics (REGISTRATION.md, Outputs)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--doubled", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 4:
        parser.error("invalid --workers")
    try:
        return _run(args)
    except (KeyError, TypeError, OSError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        raise ValueError(_report(error)) from None


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        raise SystemExit("scoring failed, " + _report(error)) from None
