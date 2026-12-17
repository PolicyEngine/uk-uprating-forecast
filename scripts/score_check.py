"""Recompute registered scores from sealed draws and compare privately (REGISTRATION.md, Outputs).

The arithmetic is score_reference's and this file's own, written without seeing
scripts/score.py. docs/score_choices.md lists what changed after the two first ran
together on invented data: lookups, and which fields are compared, but no formula.
"""

import argparse
from collections import Counter
import csv
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback
import warnings

import numpy as np

import triple_lock
import uprating_model
from uprating_model import configs, forecasts, inputs, params, records, score_reference as ref
from uprating_model.diagnostics import pick, retained


ROOT = Path(__file__).resolve().parents[1]
N_DRAWS = 2500
TREATMENTS = ("measured", "suspended")
SUBSETS = ("test_b", "test_a", "test_b_ex_2021_23")
SIGNALS = ("S1", "S2", "S3", "S4", "S5")
EX_2021 = "A2M-A0M_ex_2021"
CONTRASTS = {
    "A2M-A0M": ("A2M", "A0M"),
    EX_2021: ("A2M", "A0M"),
    "A2-A0": ("A2", "A0"),
    "A1prime-A0M": ("A1prime", "A0M"),
    "A1prime-A0": ("A1prime", "A0"),
    "A2M_beta1-A0M": ("A2M_beta1", "A0M"),
    "A2_beta1-A0": ("A2_beta1", "A0"),
    "A1prime-A2M_beta1": ("A1prime", "A2M_beta1"),
    "S1": ("A0M", "A0"),
    **{s: (s, "A0M") for s in SIGNALS[1:]},
    "A2M_betamean-A0M": ("A2M_betamean", "A0M"),
    "A2_betamean-A0": ("A2_betamean", "A0"),
}
SCORING_FILES = {
    "scripts/score.py", "scripts/score_check.py", "src/uprating_model/score_reference.py",
    "src/uprating_model/cell_scores.py", "src/uprating_model/contrasts.py",
}


def _require(condition):
    """Refuse an incomplete or incompatible record (REGISTRATION.md, On failure)."""
    if not condition:
        raise ValueError("inconsistent scoring inputs")


def _check_packages():
    """Verify the loaded code before reading targets (REGISTRATION.md, Software and seeds)."""
    triple = Path(os.environ["UPRATING_TRIPLE_LOCK_SRC"]).resolve(strict=True)
    _require(Path(uprating_model.__file__).resolve().parent == ROOT / "src/uprating_model")
    _require(Path(triple_lock.__file__).resolve().is_relative_to(triple))


def _git(root, *args):
    """Read the committed identity without updating the index (REGISTRATION.md, Outputs)."""
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(root), *args],
        text=True, stderr=subprocess.DEVNULL,
    )


def _committed(name):
    """Read the committed hash table (REGISTRATION.md, Forecast draws)."""
    return _git(ROOT, "show", "HEAD:data/" + name)


def _calibration(path):
    """Take only the registered primary calibration (REGISTRATION.md, Paired differences)."""
    digest = records.sha256(path)
    rows = _committed("POWER_HASHES.md").splitlines()
    _require(any("`calibration.json`" in row and digest in row for row in rows))
    data = json.loads(path.read_bytes())
    if "sha256" in data:
        data = records.load(path)
    _require(data["iid"] is False)
    kappas = {}
    for name in SUBSETS:
        value = float(data["calibration"][name]["kappa"])
        _require(np.isfinite(value) and value > 0)
        kappas[name] = value
    return digest, kappas


def _source_files():
    """Recheck the source inventory (REGISTRATION.md, On failure)."""
    return {path.relative_to(ROOT).as_posix(): records.sha256(path)
            for folder in ("src", "scripts") for path in (ROOT / folder).rglob("*.py")}


def _input_identity():
    """Hash inputs and check the pinned checkout (REGISTRATION.md, Software and seeds)."""
    triple = Path(os.environ["UPRATING_TRIPLE_LOCK_SRC"]).resolve(strict=True).parent
    head = _git(triple, "rev-parse", "HEAD").strip()
    _require(head == "87bb3894d647b592a494ad8fc3a0e46e122e0a9d")
    digest = hashlib.sha256()
    for path in sorted(p for folder in ("data/compiled", "data/dates")
                       for p in (ROOT / folder).rglob("*") if p.is_file()):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return {
        "digest": digest.hexdigest(),
        "signal_family_sha256": records.sha256(ROOT / "data/signal_family.csv"),
        "obr_forecast_errors_sha256": records.sha256(triple / "data/obr_forecast_errors.csv"),
        "obr_central_forecast_sha256": records.sha256(triple / "data/obr_central_forecast.csv"),
    }, head


def _manifest_files(root, raw):
    """Verify every listed file under its publication root (REGISTRATION.md, Outputs)."""
    files = {}
    for line in raw.decode().splitlines():
        digest, raw_name = line.split("  ", 1)
        name = raw_name.removeprefix("./")
        path = root / name
        _require(name not in files and not Path(name).is_absolute())
        _require(path.resolve().is_relative_to(root) and records.sha256(path) == digest)
        files[name] = digest
    return files


class StoredRun:
    """Verify the complete arm run before any score (REGISTRATION.md, Forecast draws)."""

    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        manifest = (self.root / "manifest.sha256").read_bytes()
        self.manifest = hashlib.sha256(manifest).hexdigest()
        _require(self.manifest in _committed("DRAW_HASHES.md"))
        self.files = _manifest_files(self.root, manifest)
        _require("arms.json" in self.files and "RUN.json" in self.files)
        self.summary = records.load(self.root / "arms.json")
        marker = json.loads((self.root / "RUN.json").read_bytes())
        _require(self.summary["complete"] is True and marker["runner"] == "arms")
        _require(marker["run"] == self.summary["run"])
        provenance = self.summary["provenance"]
        identity, head = _input_identity()
        _require(all(provenance["inputs"][k] == v for k, v in identity.items()))
        _require(head == provenance.get("triple_lock", {}).get("head"))
        _require(marker["identity"]["inputs"] == provenance["inputs"])
        _require(marker["identity"]["code"] == provenance["code"]["digest"])
        old, current = self.summary["code_files"], _source_files()
        changed = {name for name in old.keys() | current.keys() if old.get(name) != current.get(name)}
        _require(changed <= SCORING_FILES)
        self.identity = {
            "run": marker["run"], "code": marker["identity"]["code"],
            "inputs": identity["digest"],
            "scoring": records.digest({k: v for k, v in current.items() if k in SCORING_FILES}),
        }
        self.fits = list(configs.fits())
        self.combos = list(configs.combinations())
        if any(name.startswith("fits/k0d/") for name in self.files):
            self.fits.extend(replace(f, cfg=f.cfg + "d") for f in configs.fits()
                             if f.cfg == f"k{f.k}")
            for c in configs.combinations():
                if c.base_cfg in {f"k{k}" for k in range(5)} and c.cfg in (c.base_cfg, "k0-s12"):
                    base = c.base_cfg + "d"
                    cfg = base if c.cfg == c.base_cfg else "k0d-s12"
                    self.combos.append(replace(c, base_cfg=base, cfg=cfg))
        self.fits.append(configs.Fit("fwd", "A0M", "A0M", origins=(2026,)))
        self.passed = set()
        self._inventory()

    def record(self, key):
        """Require a listed seal from this run (REGISTRATION.md, Outputs)."""
        name = key + ".json"
        _require(name in self.files)
        row = records.load(self.root / name)
        _require(row["sha256"] == self.summary["records"][name])
        _require(row["run"] == self.summary["run"])
        return row

    def array(self, key):
        """Read only manifested arrays (REGISTRATION.md, Forecast draws)."""
        name = key + ".npy"
        _require(name in self.files)
        return np.load(self.root / name, allow_pickle=False)

    def _inventory(self):
        """Check every scheduled fit, path and combination (REGISTRATION.md, Fitting)."""
        def check(key, *suffixes):
            row = self.record(key)
            for suffix in suffixes:
                field = suffix.lstrip(".") or "pairs"
                _require(self.files[key + suffix + ".npy"] == row[field + "_sha256"])
            return row

        for f in self.fits:
            for o in f.origins:
                name = f"{f.cfg}/{f.arm}/{o}"
                if f.cfg == f"k{f.k}d" and not self.record(f"fits/k{f.k}/{f.arm}/{o}")["passed"]:
                    # A base fit that missed the gate twice has no doubled fit.
                    _require(f"fits/{name}.json" not in self.files)
                    continue
                row = self.record("fits/" + name)
                _require((row["cfg"], row["arm"], row["origin"]) == (f.cfg, f.arm, o))
                _require((row["model"], row["vintage"], row["start"], row["nu_fixed"])
                         == (f.model, f.vintage, f.start, f.nu_fixed))
                _require(row["parameters"] == list(params.names(f.model, f.nu_fixed)))
                if row["passed"] is False:
                    continue
                _require(row["passed"] is True and row["retained"] > 0)
                _require(self.files["fits/" + name + ".npy"] == row["draws_sha256"])
                self.passed.add((f.cfg, f.arm, o))
                if f.forward:
                    suffix = "" if f.cfg == "fwd" else "-s14"
                    check("forward/" + f.arm + suffix, "")
                    if not suffix:
                        for mapping in ("primary", "by_target_year"):
                            check(f"forward/{f.arm}-{mapping}", "")
                    continue
                paths = check("paths/" + name, ".pairs", ".means")
                count = N_DRAWS * (2 if f.cfg.endswith("d") else 1)
                _require(paths["R"] == row["retained"] and paths["pick"] == count)
                uniforms = f"uniforms/k{f.k}{'d' if f.cfg.endswith('d') else ''}/{o}"
                _require(paths["uniforms"] == uniforms)
                _require(self.files[uniforms + ".npy"] == self.record(uniforms)["uniforms_sha256"])
        for c in self.combos:
            for cfg, arm, o in self.passed:
                if o == 2026 or (cfg, arm) != (c.base_cfg, c.base):
                    continue
                key = f"combos/{c.cfg}/{c.treatment}/{c.arm}/{o}"
                row = check(key, "")
                for field in ("cfg", "arm", "base", "base_cfg", "treatment", "kind", "source", "variant"):
                    _require(row[field] == getattr(c, field))
                if c.kind == "truncated":
                    _require(key + ".beta.npy" in self.files)

    def parameters(self, cfg, arm, origin):
        """Pool chains before subsampling (REGISTRATION.md, Forecast draws)."""
        name = f"{cfg}/{arm}/{origin}"
        row = self.record("fits/" + name)
        draws = retained(self.array("fits/" + name), names=row["parameters"])[0]
        _require(len(draws) == row["retained"])
        if cfg != "fwd":
            draws = draws[pick(len(draws), self.record("paths/" + name)["pick"])]
        return params.unpack(row["model"], draws, nu_fixed=row["nu_fixed"])


def _targets(o, vintage):
    """Arrange outturns in horizon order (REGISTRATION.md, Data)."""
    y = inputs.scoring_outturns(o, vintage)
    return np.array([y[str(o + h)] for h in range(1, 5)])


def _cell_scores(pairs, moments, y, o, treatment):
    """Project suspended 2021 cells to CPI for both scores (REGISTRATION.md, Scores)."""
    means, cov = moments
    rows = {}
    for j in range(4):
        cpi = treatment == "suspended" and o + j + 1 == 2021
        d = 1 if cpi else 2
        rows[str(j + 1)] = {
            "energy": ref.energy(pairs[:, :, j, :d].swapaxes(0, 1), y[j, :d]),
            "log": ref.log_score(means[:, :, j], cov[:, :, j], y[j], cpi),
        }
    return rows


def _shift(row, mu, obr, origin_index):
    """Integrate the recorded Gaussian weight uncertainty (REGISTRATION.md, Scores)."""
    f = obr
    if row["source"] != "OBR":
        signal = forecasts.signal_matrix(row["source"], variant=row["variant"])[origin_index]
        f = np.where(np.isnan(signal), mu, signal)
    mean = np.asarray(row["beta_mean"])
    L = np.asarray(row["beta_chol"])
    if row["kind"] in ("one", "mean"):
        L = np.zeros_like(L)
        if row["kind"] == "one":
            mean = np.ones_like(mean)
    else:
        _require(row["kind"] == "draw")
    return f, mu, mean, L @ L.transpose(0, 2, 1)


def _scores(run, cfg, obr):
    """Rebuild log mixtures from sealed chains and uniforms (REGISTRATION.md, Forecast draws)."""
    scores = {}
    for fit in run.fits:
        if fit.cfg != cfg:
            continue
        for o in fit.origins:
            if (cfg, fit.arm, o) not in run.passed:
                continue
            name = f"paths/{cfg}/{fit.arm}/{o}"
            row = run.record(name)
            U = run.array(row["uniforms"])
            _require(U.shape == (row["pick"], 200, 5))
            p = run.parameters(cfg, fit.arm, o)
            reading = (None, None, None)
            index = slice(4 * (o - 2010), 4 * (o - 2010) + 4)
            centre = obr[index] if fit.model == "B1" else None
            if fit.model != "B1":
                data = inputs.arm_data(o, fit.vintage, start=fit.start, with_survey=fit.model == "S5")
                reading = data["s"][-1], data["z_o"], data.get("zS_o")
            w = ref.w_paths(fit.model, p, *reading, U)
            _require(records.array_sha256([w]) == row["w_sha256"])
            pairs = run.array(name + ".pairs")
            y = _targets(o, fit.vintage)
            moments = ref.mixture(fit.model, p, *reading, w, f=centre)
            for treatment in TREATMENTS:
                scores[f"{cfg}/{treatment}/{fit.arm}/{o}"] = _cell_scores(pairs, moments, y, o, treatment)
            del moments
            mu = pairs.mean(axis=(0, 1))
            for c in run.combos:
                if (c.cfg, c.base_cfg, c.base) != (cfg, cfg, fit.arm):
                    continue
                key = f"{cfg}/{c.treatment}/{c.arm}/{o}"
                combo = run.record("combos/" + key)
                shift = _shift(combo, mu, obr[index], index)
                moments = ref.mixture(fit.model, p, *reading, w, shift=shift)
                combined = run.array("combos/" + key)
                scores[key] = _cell_scores(combined, moments, y, o, c.treatment)
                del moments
    return scores


def _encompassing(run, base, obr):
    """Build both regressions on original forecasts (REGISTRATION.md, A2 and A2M)."""
    if ("fwd", base, 2026) not in run.passed:
        return {t: {"reason": "forward fit failed the convergence gate"} for t in TREATMENTS}
    cells, means, variances, y, f = [], [], [], [], []
    for o in inputs.ORIGINS:
        if ("k0", base, o) not in run.passed:
            continue
        key = f"paths/k0/{base}/{o}"
        cells.extend((o, h) for h in range(1, 5))
        means.extend(run.array(key + ".pairs").mean(axis=(0, 1)))
        variances.extend(run.array(key + ".means").var(axis=0))
        y.extend(_targets(o, "as_published"))
        f.extend(obr[4 * (o - 2010):4 * (o - 2010) + 4])
    p = run.parameters("fwd", base, 2026)
    years = np.arange(2010, 2027)
    q = None
    if base == "A0M":
        data = inputs.arm_data(2026, "as_published", forward=True)
        q = np.column_stack([
            ref.reading_q(p, data["s"][j], data["z"][j]) for j in years - data["start"] - 1
        ])
    C = ref.covariance(base, p, years, q, cells, np.reshape(variances, (-1, 2)))
    r = np.reshape(y, (-1, 2)) - np.reshape(means, (-1, 2))
    delta = np.reshape(f, (-1, 2)) - np.reshape(means, (-1, 2))
    origin, h = np.reshape(cells, (-1, 2)).T
    result = {}
    for treatment in TREATMENTS:
        result[treatment] = {}
        for k, variable in enumerate(("cpi", "earnings")):
            keep = np.ones(len(h), dtype=bool)
            if treatment == "suspended" and k == 1:
                keep = origin + h != 2021
            posterior = ref.encompassing(r[keep, k], delta[keep, k], h[keep], C[k][np.ix_(keep, keep)])
            result[treatment][variable] = posterior
    return result


def _holds(subsets):
    """Compare defined outcomes with test B (REGISTRATION.md, Paired differences)."""
    b = subsets["test_b"]["outcome"]
    return {key: None if b is None or row["outcome"] is None else b == row["outcome"]
            for key, row in subsets.items() if key in SUBSETS[1:]}


def _contrast(scores, cfg, treatment, name, score, mask, kappas):
    """Intersect actual cells and recompute each omission (REGISTRATION.md, Paired differences)."""
    arm, comparator = CONTRASTS[name]
    rows = []
    for o in inputs.ORIGINS:
        left = scores.get(f"{cfg}/{treatment}/{arm}/{o}", {})
        right = scores.get(f"{cfg}/{treatment}/{comparator}/{o}", {})
        for h in range(1, 5):
            if mask is not None and (o, h) not in mask:
                continue
            if str(h) in left and str(h) in right:
                delta = left[str(h)][score] - right[str(h)][score]
                rows.append([o, h, o + h, delta])
    primary = name == "A2M-A0M"
    separate = primary and score == "energy" and treatment == "measured"

    def summary(selected, subset="test_b"):
        kappa = kappas[subset if separate else "test_b"]
        return ref.statistic([r[3] for r in selected], [r[:2] for r in selected], kappa)

    subsets = {
        "test_b": summary(rows),
        "test_a": summary([r for r in rows if r[0] >= 2016], "test_a"),
        "test_b_ex_2021_23": summary([r for r in rows if not 2021 <= r[2] <= 2023],
                                     "test_b_ex_2021_23"),
    }
    result = {"cells": rows, "years": subsets["test_b"]["years"], "subsets": subsets,
              "holds": _holds(subsets)}
    for label, j in (("leave_one_origin_out", 0), ("leave_one_target_year_out", 2)):
        result[label] = {
            str(year): summary([r for r in rows if r[j] != year])
            for year in sorted({r[j] for r in rows})
        }
    for group in ("subsets", "leave_one_origin_out", "leave_one_target_year_out"):
        for row in result[group].values():
            del row["years"]
            del row["reason"]
            if row["outcome"] is None:
                # The registration leaves these two open where there is no interval.
                del row["critical"]
                del row["nominal_level"]
    return result


def _family(measured):
    """Keep all five signals even after a gate failure (REGISTRATION.md, Multiplicity)."""
    results = {s: {} for s in SIGNALS}
    for group in ("subsets", "leave_one_origin_out", "leave_one_target_year_out"):
        signals = [measured[s]["energy"] for s in SIGNALS]
        for s in SIGNALS:
            results[s][group] = {}
        for key in sorted(set().union(*(signal[group] for signal in signals))):
            # Omitting a year outside a signal's window leaves its full test unchanged.
            rows = [signal[group].get(key, signal["subsets"]["test_b"]) for signal in signals]
            sides = [[1.0 if row[p] is None else row[p] for row in rows]
                     for p in ("p_improves", "p_worse")]
            for s, row, adjusted in zip(SIGNALS, rows, ref.holm(*sides, 0.05)):
                if row["outcome"] is None:
                    adjusted["outcome"] = None
                results[s][group][key] = adjusted
    for signal in results.values():
        signal["holds"] = _holds(signal["subsets"])
    return results


def _signal_masks():
    """Count a covered horizon even with just one variable (REGISTRATION.md, Signals)."""
    masks = {s: set() for s in SIGNALS}
    with (ROOT / "data/signal_family.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            masks[row["signal"]].add((int(row["origin"]), int(row["h"])))
    return masks


def _exports(cells, masks, arms=()):
    """Project internal scores onto the registered publication (REGISTRATION.md, Signals).

    Every scored arm is listed, with no origins if no fit passed, and an origin keeps its
    whole-path statistics even where a signal covers none of its horizons.
    """
    exported = {t: {arm: {"origins": {}} for arm in arms} for t in TREATMENTS}
    for key, horizons in cells.items():
        _, treatment, arm, origin = key.split("/")
        if arm in ("S2", "S3", "S4"):
            horizons = {h: row for h, row in horizons.items() if (int(origin), int(h)) in masks[arm]}
        origins = exported[treatment].setdefault(arm, {"origins": {}})["origins"]
        origins[origin] = {"cells": horizons}
    return exported


def _arms(run, cfg):
    """Name every arm scored in a set, whether or not any of its fits passed (Scores)."""
    return ({f.arm for f in run.fits if f.cfg == cfg}
            | {c.arm for c in run.combos if c.cfg == cfg and c.base_cfg == cfg})


def recompute(run, cfg, kappas, masks=None):
    """Independently assemble the comparison quantities (REGISTRATION.md, Scores)."""
    _require(any(f.cfg == cfg for f in run.fits))
    if masks is None:
        masks = _signal_masks()
    masks[EX_2021] = {(o, h) for o in inputs.ORIGINS for h in range(1, 5) if o + h != 2021}
    obr = forecasts.obr_matrix()
    scores = _scores(run, cfg, obr)
    results = {}
    for treatment in TREATMENTS:
        results[treatment] = {
            name: {score: _contrast(scores, cfg, treatment, name, score, masks.get(name), kappas)
                   for score in ("energy", "log")}
            for name in CONTRASTS if name != EX_2021 or treatment == "suspended"
        }
    for signal, adjusted in _family(results["measured"]).items():
        results["measured"][signal]["energy"]["holm"] = adjusted
    encompassing = {base: _encompassing(run, base, obr) for base in ("A0", "A0M")}
    return scores, {cfg: results, "encompassing": encompassing}


MISSING = object()


class Comparisons:
    """Keep the values in a private record and print only counts (REGISTRATION.md, Outputs)."""

    def __init__(self):
        self.rows = []
        self.counts = Counter()
        self.largest = 0.0

    def compare(self, name, reference, reported, *, tolerance=1e-9, exact=False):
        """Check table membership exactly and allow descriptive fields inside rows."""
        if isinstance(reference, dict):
            if exact:
                if isinstance(reported, dict):
                    for key in sorted(reported.keys() - reference.keys()):
                        self.compare(f"{name}/{key}", MISSING, True)
                elif not reference:
                    self.compare(name, True, MISSING)
            for key, expected in reference.items():
                found = reported.get(key, MISSING) if isinstance(reported, dict) else MISSING
                table = key in ("origins", "cells", "subsets", "leave_one_origin_out",
                                "leave_one_target_year_out")
                self.compare(f"{name}/{key}", expected, found, tolerance=tolerance, exact=table)
            return
        if isinstance(reference, list):
            found = reported if isinstance(reported, list) else []
            for j in range(max(len(reference), len(found))):
                self.compare(f"{name}/{j}", reference[j] if j < len(reference) else MISSING,
                             found[j] if j < len(found) else MISSING, tolerance=tolerance)
            return
        difference = None
        if MISSING in (reference, reported):
            passed = False
        elif type(reference) in (int, float) and type(reported) in (int, float):
            difference = reported - reference
            scale = abs(reference)
            passed = abs(difference) <= max(1e-12, tolerance * scale)
            self.largest = max(self.largest, abs(difference) / max(scale, 1e-12))
        else:
            passed = type(reference) is type(reported) and reference == reported
        field = name.rsplit("/", 1)[-1]
        if name.startswith(("cells/", "scores/")) and field in ("energy", "log"):
            kind = field
        elif "/encompassing/" in name or name.startswith("forward/"):
            kind = "encompassing"
        elif "/holm/" in name:
            kind = "holm"
        else:
            kind = "contrast"
        self.counts[kind] += 1
        self.rows.append({"name": name, "reference": None if reference is MISSING else reference,
                          "reported": None if reported is MISSING else reported,
                          "difference": difference, "pass": passed})

    def report(self, path, identity, manifest):
        """Seal every comparison, including misses (REGISTRATION.md, Outputs)."""
        disagreements = sum(not row["pass"] for row in self.rows)
        records.write(path, {"identity": identity, "manifest": manifest, "comparisons": self.rows,
                             "counts": self.counts, "disagreements": disagreements,
                             "largest_relative_difference": self.largest})
        _print_counts(self.counts, disagreements, self.largest)
        return int(disagreements > 0)


def _print_counts(counts, disagreements, largest):
    """Disclose no individual values (REGISTRATION.md, Outputs)."""
    print(*(f"{k}={counts[k]}" for k in ("energy", "log", "contrast", "holm", "encompassing")),
          f"disagreements={disagreements}", f"largest_relative_difference={largest:.6g}")


def _reported(root, files, name):
    """Check the seal on the very bytes named in the manifest (REGISTRATION.md, Outputs)."""
    _require(name in files)
    path = root / name
    raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == files[name])
    return records.verified(raw, path)


def _check(args):
    """Run from a verified identity, refusing to mix runs (REGISTRATION.md, On failure)."""
    _check_packages()
    cfg = "k0d" if args.doubled else "k0"
    calibration, kappas = _calibration(args.calibration)
    run = StoredRun(args.arms)
    root = args.scores.resolve(strict=True)
    manifest = (root / "manifest.sha256").read_bytes()
    files = _manifest_files(root, manifest)
    _require("RUN.json" in files)
    summary = _reported(root, files, "scores.json")
    statistics = _reported(root, files, "contrasts.json")
    _require(summary["run"] == statistics["run"] and summary["identity"] == statistics["identity"])
    if args.doubled:
        _require(summary["doubled"] is True and statistics["doubled"] is True)
    identity = dict(run.identity, calibration=calibration, cfg=cfg,
                    scores_manifest=hashlib.sha256(manifest).hexdigest())
    output = args.out / (cfg + ".json")
    if output.exists():
        _require(records.load(output)["identity"] == identity)
    masks = _signal_masks()
    cells, contrasts = recompute(run, cfg, kappas, masks)
    comparisons = Comparisons()
    for key, expected in cells.items():
        reported = _reported(root, files, f"cells/{key}.json")
        _require(reported["run"] == summary["run"] and reported["identity"] == summary["identity"])
        comparisons.compare("cells/" + key, expected, reported.get("cells"), exact=True)
    for path in (args.scores / "cells" / cfg).glob("*/*/*.json"):
        key = path.relative_to(args.scores / "cells").with_suffix("").as_posix()
        if key not in cells:
            comparisons.compare("cells/" + key + "/unexpected", MISSING, True)
    for treatment, arms in _exports(cells, masks, _arms(run, cfg)).items():
        comparisons.compare(f"scores/{cfg}/{treatment}", arms,
                            summary[cfg].get(treatment), exact=True)
        comparisons.compare(f"contrasts/{cfg}/{treatment}", contrasts[cfg][treatment],
                            statistics[cfg].get(treatment), exact=True)
    comparisons.compare("contrasts/encompassing", contrasts["encompassing"],
                        statistics.get("encompassing"))
    for base, results in contrasts["encompassing"].items():
        if ("fwd", base, 2026) not in run.passed:
            continue
        saved = run.record(f"forward/{base}-primary")
        for k, variable in enumerate(("cpi", "earnings")):
            factor = np.asarray(saved["beta_chol"][k])
            posterior = {"mean": saved["beta_mean"][k], "sd": np.linalg.norm(factor, axis=1).tolist()}
            comparisons.compare(f"forward/{base}/{variable}", results["measured"][variable]["by_horizon"],
                                posterior, tolerance=1e-10)
    return comparisons.report(output, identity, run.manifest)


def main(argv=None):
    """Run the independent comparison, keeping all values off the console."""
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("arms", "calibration", "scores", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--doubled", action="store_true")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if any(out.is_relative_to(p) or p.is_relative_to(out)
           for p in (args.arms.resolve(), args.scores.resolve())):
        # A record inside the draws or the scores would stop their programs on resume.
        _print_counts(Counter(), 1, 0.0)
        return 1
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            return _check(args)
    except Exception as error:
        cfg = "k0d" if args.doubled else "k0"
        frames = [{"file": Path(frame.f_code.co_filename).name, "line": line}
                  for frame, line in traceback.walk_tb(error.__traceback__)]
        try:
            records.write(args.out / f"{cfg}.error.json",
                          {"type": type(error).__name__, "frames": frames})
        except OSError:
            # Even when the output directory is unwritable, disclose only counts.
            pass
        _print_counts(Counter(), 1, 0.0)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
