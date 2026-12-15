#!/usr/bin/env python3
"""Fit arms and seal forecast draws without scoring (REGISTRATION.md, Outputs).

Repeat the command with the same --out to resume. The core stage includes both
forward mappings. Sensitivities reuse the two k0 base histories, building any
missing prerequisites. After a Monte Carlo check, --doubled uses the original
fits in --out. Narrow it with repeated --cfg k0 ... and --arm A0M ... options.
"""

import os

if __name__ in ("__main__", "__mp_main__"):
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import argparse
import hashlib
import io
import json
import multiprocessing
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np

from uprating_model import arms, configs, diagnostics, env, generator, params, records, runs, seeds
from uprating_model.inference import CELLS

if __package__:
    from . import fit_forward
else:
    import fit_forward

ROOT = Path(__file__).resolve().parents[1]
MAX_WORKERS = 4
N_DRAWS = 2500
SETS = tuple(f"k{k}" for k in range(5))
ORIGINAL = {cfg + "d": cfg for cfg in SETS}
BASES = ("A0", "A0M")
MAPPINGS = ("primary", "by_target_year")
FORWARD_SHA256 = "e654b7d4be69b2f52f5a50390a750153e0ededb9427c527bc52322bd5870d2fe"


def _provenance():
    """Bind the runtime and inputs to the run (REGISTRATION.md, Software and seeds)."""
    provenance = fit_forward._provenance()
    dirty = subprocess.check_output(
        ["git", "--no-optional-locks", "status", "--porcelain"], cwd=ROOT, text=True)
    if dirty.strip() or provenance["code"]["uncommitted_changes"]:
        raise ValueError("the working tree must be clean")
    import triple_lock

    provenance["triple_lock"]["file"] = str(Path(triple_lock.__file__).resolve(strict=True))
    build = np.show_config(mode="dicts")["Build Dependencies"]
    provenance["software"].update({name: build[name] for name in ("blas", "lapack")})
    provenance["inputs"].update(
        forward_sha256=FORWARD_SHA256,
        signal_family_sha256=records.sha256(ROOT / "data" / "signal_family.csv"),
    )
    return provenance


def _forward_fit(directory):
    """Verify the existing A0M pool (REGISTRATION.md, Forward distributions)."""
    path = directory / "forward-A0M.npy"
    row = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if row.get("passed") is not True or row.get("usable") is not True:
        raise ValueError("A0M forward fit failed the gate")
    if row.get("seed") != seeds.arm_fit(2026, "A0M", 0):
        raise ValueError("wrong A0M forward seed")
    raw = path.read_bytes()
    if row.get("draws_sha256") != FORWARD_SHA256 or hashlib.sha256(raw).hexdigest() != FORWARD_SHA256:
        raise ValueError("wrong A0M forward SHA-256")
    return np.load(io.BytesIO(raw), allow_pickle=False)


def _array_files(name):
    """Map each checkpoint to its fixed siblings (REGISTRATION.md, Outputs)."""
    if name.startswith("paths/"):
        return {"pairs": name + ".pairs.npy", "means": name + ".means.npy"}
    return {"draws" if name.startswith("fits/") else "pairs": name + ".npy"}


class _Store:
    """Parent-owned, verified records for one identity (REGISTRATION.md, On failure)."""

    def __init__(self, out, provenance):
        self.out = out.resolve()
        self.provenance = provenance
        # Check even dangling links before claim opens its lock and reads the marker.
        for name in (runs.LOCK, runs.MARKER):
            self.path(name)
        self.run = runs.claim(self.out, "arms", provenance, ROOT)
        (self.out / runs.MARKER).chmod(0o644)
        self.rows = {}
        self.summary = {}
        for path in self.out.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"symlink or path outside --out: {path}")
            if path.suffix != ".json" or path == self.out / runs.MARKER:
                continue
            row = records.load(path)
            if row.get("run") != self.run or runs.identity(row.get("provenance")) != runs.identity(
                    self.provenance):
                raise ValueError(f"wrong run or provenance in {path}")
            if path == self.out / "arms.json":
                self.summary = row
                continue
            name = path.relative_to(self.out).with_suffix("").as_posix()
            for field, filename in _array_files(name).items():
                array = self.path(filename)
                if not array.is_file() or records.sha256(array) != row.get(field + "_sha256"):
                    raise ValueError(f"array checksum mismatch in {array}")
            self.rows[name] = row
        for filename, checksum in self.summary.get("records", {}).items():
            if self.rows.get(filename.removesuffix(".json"), {}).get("sha256") != checksum:
                raise ValueError(f"missing or changed record {filename}")

    def path(self, filename):
        """Confine all checkpoint reads and writes (REGISTRATION.md, Outputs)."""
        path = self.out / filename
        if not path.resolve().is_relative_to(self.out) or path.is_symlink():
            raise ValueError(f"{path} resolves outside --out")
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
        hashes = {field + "_sha256": records.write_array(self.path(files[field]), value)
                  for field, value in arrays.items()}
        self.rows[name] = records.write(self.path(name + ".json"), {
            **row, **hashes, "run": self.run, "provenance": self.provenance})

    def array(self, name, field):
        """Read a verified array without unpickling (REGISTRATION.md, Outputs)."""
        return np.load(self.path(_array_files(name)[field]), allow_pickle=False)

    def finish(self, stages):
        """Index all sealed stages and hash the published files (REGISTRATION.md, Outputs)."""
        stages = sorted(set(self.summary.get("stages", ())) | set(stages))
        failed = [name for name, row in sorted(self.rows.items())
                  if name.startswith("fits/") and not row["passed"]]
        counts = Counter(name.split("/")[0] for name in self.rows)
        index = {name + ".json": row["sha256"] for name, row in self.rows.items()}
        if self.summary.get("records") != index or self.summary.get("stages") != stages:
            records.write(self.path("arms.json"), {
                "run": self.run, "provenance": self.provenance, "stages": stages,
                "complete": {"core", "sensitivities"}.issubset(stages),
                "counts": dict(counts), "failed_fits": failed, "records": index})
        manifest = self.path("manifest.sha256")
        files = sorted(path.relative_to(self.out).as_posix() for path in self.out.rglob("*")
                       if path.is_file() and path not in (manifest, self.out / runs.LOCK))
        text = "".join(f"{records.sha256(self.path(name))}  ./{name}\n" for name in files)
        if not manifest.exists() or manifest.read_text(encoding="utf-8") != text:
            records.write_text(manifest, text)
        print(f"{len(index)} records, {len(failed)} failed fits, manifest {records.sha256(manifest)}")


def _plan(args):
    """Select stages including reused histories (REGISTRATION.md, Sensitivities)."""
    fits = configs.fits()
    shifts = configs.combinations()
    if args.doubled:
        selected = {(fit.cfg, fit.arm) for fit in fits if fit.cfg in (args.cfg or SETS)
                    and (not args.arm or fit.arm in args.arm)}
        fits = [replace(fit, cfg=fit.cfg + "d") for fit in fits if (fit.cfg, fit.arm) in selected]
        shifts = [replace(job, cfg=job.cfg + "d", base_cfg=job.base_cfg + "d")
                  for job in shifts if (job.cfg, job.base) in selected]
        stages = [f"{cfg}d/{arm}" for cfg, arm in selected]
    else:
        stages = ["core", "sensitivities"] if args.stage == "all" else [args.stage]

        def include(cfg):
            return ("sensitivities" if "-s" in cfg else "core") in stages

        shifts = [job for job in shifts if include(job.cfg)]
        required = {(job.base_cfg, job.base) for job in shifts}
        fits = [fit for fit in fits if include(fit.cfg) or (fit.cfg, fit.arm) in required]
    return fits, shifts, stages


def _name(phase, fit, origin):
    """Use the registered arm label even for B1 (REGISTRATION.md, Outputs)."""
    return f"{phase}/{fit.cfg}/{fit.arm}/{origin}"


def _fit_jobs(store, fits):
    """Skip sealed fits and double the actual initial run length (REGISTRATION.md, Fitting)."""
    for fit in fits:
        for origin in fit.origins:
            name = _name("fits", fit, origin)
            key = dict(cfg=fit.cfg, arm=fit.arm, origin=origin, seed=fit.seed(origin))
            if store.get(name, **key):
                continue
            kept = arms.KEPT
            if fit.cfg in ORIGINAL:
                original = replace(fit, cfg=ORIGINAL[fit.cfg])
                row = store.get(_name("fits", original, origin), **dict(key, cfg=original.cfg))
                if row is None:
                    raise ValueError(f"missing original fit for {name}")
                kept = 2 * (row["kept"] if row["passed"] else arms.KEPT)
            yield name, key, fit, kept


def _fits(store, fits, workers):
    """Bound outstanding chain arrays and write in the parent (REGISTRATION.md, Fitting)."""
    provenance = store.provenance
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=env.check_worker,
        initargs=(str(ROOT), provenance["code"]["digest"], provenance["inputs"]["digest"]),
    ) as executor:
        pending = {}

        def collect():
            # Refill one slot at a time so a longer rerun cannot stall the other workers.
            future = next(iter(as_completed(pending)))
            name, key, fit = pending.pop(future)
            result = future.result()
            if result["seed"] != key["seed"]:
                raise ValueError(f"wrong fit seed for {name}")
            store.save(name, {**key, **fit_forward._record(result), "model": fit.model,
                              "parameters": params.names(fit.model, nu_fixed=fit.nu_fixed)},
                       draws=result["draws"])

        for name, key, fit, kept in _fit_jobs(store, fits):
            data = configs.data(fit, key["origin"])
            future = executor.submit(arms.fit, fit.model, data, key["seed"], adapt=arms.ADAPT,
                                     kept=kept, thin=arms.THIN, priors=fit.priors,
                                     nu_fixed=fit.nu_fixed)
            pending[future] = name, key, fit
            if len(pending) == 2 * workers:
                collect()
        while pending:
            collect()


def _picked(store, fit, origin, n):
    """Apply the radius discard before evenly spaced selection (REGISTRATION.md, Forecast draws)."""
    draws = store.array(_name("fits", fit, origin), "draws")
    retained = diagnostics.retained(draws, fit.model)[0]
    rows = retained[diagnostics.pick(len(retained), n)]
    return params.unpack(fit.model, rows, nu_fixed=fit.nu_fixed), len(retained)


def _paths(store, fit, n, forecasts):
    """Share the same origin and seed-set streams across arms (REGISTRATION.md, Forecast draws)."""
    for origin in fit.origins:
        if not store.rows[_name("fits", fit, origin)]["passed"]:
            continue
        name = _name("paths", fit, origin)
        key = dict(cfg=fit.cfg, arm=fit.arm, origin=origin, seed=seeds.forecast_paths(origin, fit.k),
                   pick=n)
        if store.get(name, **key):
            continue
        p, count = _picked(store, fit, origin, n)
        u, z, _, _ = generator.crn(origin, fit.k, n_draws=n)
        f = forecasts.obr_matrix()[CELLS[:, 0] == origin] if fit.model == "B1" else None
        pairs, means = generator.paths(fit.model, p, configs.data(fit, origin), u, z, f)
        store.save(name, {**key, "R": count, "pick_rule": "floor(i*R/pick)"},
                   pairs=pairs, means=means)


def _history(store, fit):
    """Form the plug-in means on passed cells only (REGISTRATION.md, A2, A2M)."""
    mu = np.full((len(CELLS), 2), np.nan)
    var_mu = np.full_like(mu, np.nan)
    for origin in fit.origins:
        if store.rows[_name("fits", fit, origin)]["passed"]:
            name = _name("paths", fit, origin)
            here = CELLS[:, 0] == origin
            mu[here] = store.array(name, "pairs").mean(axis=(0, 1))
            var_mu[here] = store.array(name, "means").var(axis=0)
    return mu, var_mu


def _beta_record(mean, chol):
    """Keep only the weight distribution (REGISTRATION.md, A2, A2M and the weight on the OBR)."""
    return {"beta_mean": mean.tolist(), "beta_chol": chol.tolist()}


def _combinations(store, fits, shifts, n, combos, forecasts):
    """Learn in calendar order, with a separate likelihood per signal (REGISTRATION.md, A2, A2M)."""
    groups = defaultdict(list)
    for job in shifts:
        groups[job.base_cfg, job.base].append(job)
    outturns = cache(combos.y_matrix)

    @cache
    def matrix(source, variant):
        if source == "OBR":
            return forecasts.obr_matrix()
        return forecasts.signal_matrix(source, variant=variant)

    for fit in fits:
        jobs = groups[fit.cfg, fit.arm]
        if not jobs:
            continue
        history = None
        for origin in fit.origins:
            if not store.rows[_name("fits", fit, origin)]["passed"]:
                continue
            seed = seeds.forecast_paths(origin, fit.k)
            pending = []
            for job in jobs:
                name = f"combos/{job.cfg}/{job.treatment}/{job.arm}/{origin}"
                key = dict(cfg=job.cfg, arm=job.arm, treatment=job.treatment, origin=origin,
                           seed=seed, base=job.base, base_cfg=job.base_cfg, kind=job.kind)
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
            data = configs.data(fit, origin)
            pairs = store.array(_name("paths", fit, origin), "pairs")
            z_beta = generator.crn(origin, fit.k, n_draws=n)[2]
            learned = {}
            for name, key, job in pending:
                f = matrix(job.source, job.variant)
                option = (job.treatment, job.source, job.variant, job.b_mu, job.independent)
                if option not in learned:
                    y = outturns(fit.vintage, job.treatment)
                    learned[option] = combos.learn(
                        fit.arm, p, data, earlier, mu, var_mu, y, f,
                        b_mu=job.b_mu, independent=job.independent)
                mean, chol, used = learned[option]
                rng = None
                if job.kind == "truncated":
                    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(5)[4])
                f_o = np.where(np.isnan(f[here]), mu[here], f[here])
                combined = combos.shift(pairs, mu[here], f_o, mean, chol, z_beta,
                                        kind=job.kind, rng=rng)
                # The record describes the weights actually applied to both mirrors.
                if job.kind in ("one", "mean"):
                    chol = np.zeros_like(chol)
                if job.kind == "one":
                    mean, used = np.ones_like(mean), [[], []]
                cells = json.loads(json.dumps(used, default=lambda x: x.tolist()))
                store.save(name, {**key, "R": count, "pick": n, "used": cells,
                                  **_beta_record(mean, chol)}, pairs=combined)


def _forward(store, fits, external, combos, forecasts):
    """Use all retained draws and share normals across mappings (REGISTRATION.md, Forward distributions)."""
    for base in BASES:
        if base == "A0":
            fit = store.rows["fits/fwd/A0/2026"]
            if not fit["passed"]:
                continue
            digest = fit["draws_sha256"]
        else:
            digest = FORWARD_SHA256
        name = f"forward/{base}"
        key = dict(cfg="fwd", arm=base, origin=2026, seed=seeds.forecast_paths(2026, 0),
                   fit_seed=seeds.arm_fit(2026, base, 0), fit_sha256=digest)
        # Commit the base last. A completed base never needs regeneration for Z_beta.
        mappings = {}
        for mapping in MAPPINGS:
            label = f"{name}-{mapping}"
            meta = dict(key, mapping=mapping, treatment="measured")
            if not store.get(label, **meta):
                mappings[label] = meta
        if store.get(name, **key):
            if mappings:
                raise ValueError(f"missing forward mapping for {base}")
            continue
        draws = external if base == "A0M" else store.array("fits/fwd/A0/2026", "draws")
        rows = diagnostics.retained(draws, base)[0]
        if not len(rows):
            raise ValueError(f"no stable forward draws for {base}")
        p_all = params.unpack(base, rows)
        data = configs.data(configs.Fit("fwd", base, base, origins=(2026,)), 2026)
        pairs, z_beta = generator.forward(base, p_all, data, 0, return_z_beta=True)
        retained = {"R": len(rows), "pick_rule": "all"}
        if mappings:
            history = next(fit for fit in fits if fit.cfg == "k0" and fit.arm == base)
            mu, var_mu = _history(store, history)
            y = combos.y_matrix(history.vintage, "measured").copy()
            y[~np.isfinite(mu)] = np.nan
            f = forecasts.obr_matrix()
            f_forward = forecasts.obr_forward()
            for label, meta in mappings.items():
                combined, mean, chol = combos.forward(
                    base, p_all, data, pairs, z_beta, mu, var_mu, y, f, f_forward, meta["mapping"])
                store.save(label, {**meta, **retained, **_beta_record(mean, chol)}, pairs=combined)
                del combined
        store.save(name, {**key, **retained}, pairs=pairs)
        del pairs, z_beta


def main(argv=None):
    """Verify identity before any work, and publish only completed phases (REGISTRATION.md, Outputs)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--stage", choices=("core", "sensitivities", "all"), default="all")
    parser.add_argument("--a0m-forward", type=Path)
    parser.add_argument("--doubled", action="store_true")
    parser.add_argument("--cfg", action="append", choices=SETS)
    parser.add_argument("--arm", action="append", choices=(*BASES, "A1prime", "S5"))
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if (args.cfg or args.arm) and not args.doubled:
        parser.error("--cfg and --arm select fits for --doubled")
    if args.doubled and args.stage == "sensitivities":
        parser.error("--doubled applies to k0 through k4")
    fits, shifts, stages = _plan(args)
    if "core" in stages and args.a0m_forward is None:
        parser.error("--a0m-forward is required for the core stage")
    from uprating_model import combos, forecasts

    provenance = _provenance()
    external = _forward_fit(args.a0m_forward) if "core" in stages else None
    seeds.assert_unique(seeds.all_registered())
    store = _Store(args.out, provenance)
    n = N_DRAWS * (2 if args.doubled else 1)
    _fits(store, fits, min(args.workers, MAX_WORKERS))
    for fit in fits:
        if fit.cfg != "fwd":
            _paths(store, fit, n, forecasts)
    _combinations(store, fits, shifts, n, combos, forecasts)
    if external is not None:
        _forward(store, fits, external, combos, forecasts)
    store.finish(stages)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
