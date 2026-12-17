"""Exercise the scoring runner on invented histories only (REGISTRATION.md, Outputs)."""

import copy
import multiprocessing
import re
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import uprating_model
from scripts import fit_arms, score
from tests.model import synthetic_run
from uprating_model import (
    arms, beta, combos, configs, diagnostics, env, forecasts, generator, inference, inputs, params,
    records, runs,
)
from uprating_model.inference import CELLS

KAPPAS = {"test_b": 1.1, "test_a": 1.2, "test_b_ex_2021_23": 1.3}
PRIMARY = "A2M-A0M"
TREATMENTS = ("measured", "suspended")
SIGNALS = {"S1", "S2", "S3", "S4", "S5"}
ORIGINS = (2012, 2017, 2022)


class _Cells:
    """Check units and argument layout, returning cheap markers (REGISTRATION.md, Scores)."""

    def __init__(self, capture=False):
        self.calls = [] if capture else None
        self.forward = []

    def _observe(self, name, *args):
        if self.calls is not None:
            self.calls.append((name, args))

    def seen(self, name):
        return [args for method, args in self.calls if method == name]

    def suspend(self, pairs, origin):
        result = pairs.copy()
        if origin < 2021 <= origin + 4:
            result[:, :, 2020 - origin, 1] = result[:, :, 2020 - origin, 0]
        return result

    def energy(self, X, y):
        assert X.shape == (2, X.shape[1], len(y)) and len(y) in (1, 2)
        self._observe("energy", X.copy(), y.copy())
        return float(X.mean())

    def log_score(self, means, cov, y, cpi_only=False):
        assert means.shape == (len(means), 200, 2) and cov.shape == (*means.shape, 2)
        assert y.shape == (2,) and np.isfinite(means).all() and np.isfinite(cov).all()
        if self.calls is not None:
            self._observe("log", means.copy(), cov.copy(), y.copy(), cpi_only)
        return float(means.mean()), float(len(means))

    def crps(self, x, y):
        assert x.ndim == 1 and np.ndim(y) == 0
        self._observe("crps", x, y)
        return 0.5

    def interval_80(self, x, y):
        assert x.ndim == 1 and np.ndim(y) == 0
        self._observe("interval", x, y)
        return True

    def path_scores(self, pairs, y, origin):
        assert pairs.shape[1:] == (2, 4, 2) and y.shape == (4, 2)
        self._observe("path", pairs, y, origin)
        return dict.fromkeys(("energy", "vs_serial", "vs_cross", "vs_crosslag"), 0.5)

    def rule_statistics(self, pairs, y, origin, suspended):
        assert pairs.shape[1:] == (2, 4, 2) and y.shape == (4, 2)
        self._observe("rule", pairs, y, origin, suspended)
        return {"origin_year": origin, "target_years": list(range(origin + 1, origin + 5))}

    def rule_summary(self, rows, suspended, expected):
        assert all(row["origin_year"] in ORIGINS for row in rows)
        return {"count": len(rows)}

    def reference_means(self, obr, last, january_cpi, autumn_pay):
        assert obr.shape == (52, 2) and last.shape == (13, 2)
        assert np.shape(january_cpi) == np.shape(autumn_pay) == (13,)
        return {name: obr.copy() for name in (
            "obr", "statutory_walk", "fixed_month_walk", "fixed_centre")}

    def rmse(self, mean, y, keep):
        assert mean.shape == y.shape == (52, 2) and keep.shape == (52,) and keep.dtype == bool
        return {key: dict.fromkeys(("pooled", "1", "2", "3", "4"), 1.0)
                for key in ("cpi", "earnings")}

    def forward_summary(self, pairs, years):
        assert pairs.shape[1:] == (2, 20, len(years), 2)
        assert list(years) == list(range(2027, 2027 + len(years)))
        self.forward.append(records.array_sha256([pairs]))
        return {"years": list(years)}


class _Contrasts:
    """Expose the runner's selections (REGISTRATION.md, Paired differences and inference)."""

    CONTRASTS = {
        PRIMARY: ("A2M", "A0M", "primary"),
        "A2-A0": ("A2", "A0", "secondary"),
        "A1prime-A0M": ("A1prime", "A0M", "secondary"),
        "A1prime-A0": ("A1prime", "A0", "secondary"),
        "A2M_beta1-A0M": ("A2M_beta1", "A0M", "secondary"),
        "A2_beta1-A0": ("A2_beta1", "A0", "secondary"),
        "A1prime-A2M_beta1": ("A1prime", "A2M_beta1", "secondary"),
        "S1": ("A0M", "A0", "signal"),
        **{s: (s, "A0M", "signal") for s in SIGNALS - {"S1"}},
        "A2M_betamean-A0M": ("A2M_betamean", "A0M", "beside"),
        "A2_betamean-A0": ("A2_betamean", "A0", "beside"),
    }

    def __init__(self):
        self.checks = []
        self.discrepancy = 0.0
        self.sd_discrepancy = 0.0

    def contrast(self, delta, registered, kappas):
        assert delta.shape == registered.shape == (52,) and registered.dtype == bool
        assert kappas.keys() == KAPPAS.keys()
        chosen = registered & np.isfinite(delta)
        cells = [[int(o), int(h), int(o + h), float(d)]
                 for (o, h), d in zip(CELLS[chosen], delta[chosen])]
        dropped = CELLS[registered & ~chosen].tolist()
        stat = float(delta[chosen].mean()) if chosen.any() else None
        subsets = {key: dict(n=3, m=1, statistic=stat, se=0.2, kappa=value, critical=2.0,
                             nominal_level=0.05, low=-0.1, high=0.1, p_improves=0.5,
                             p_worse=0.5, p_two_sided=1.0, outcome=inference.VERDICTS[-1],
                             reason=None if cells else "empty")
                   for key, value in kappas.items()}
        return dict(subsets=subsets, holds={}, leave_one_target_year_out={},
                    leave_one_origin_out={}, ranges={}, origin_weights={}, weight_2010_2013=0,
                    part_2021_23=0, bootstrap={str(b): {} for b in (2, 3, 4)},
                    cells=cells, years=[], dropped=dropped)

    def signal_family(self, results):
        assert results.keys() == SIGNALS
        subsets = {key: dict(raw_improves=0.5, raw_worse=0.5, adjusted_improves=1.0,
                             adjusted_worse=1.0, outcome=inference.VERDICTS[-1])
                   for key in KAPPAS}
        return {s: dict(subsets=subsets, holds={}, leave_one_target_year_out={},
                        leave_one_origin_out={}) for s in SIGNALS}

    def monte_carlo_check(self, statistics, se):
        assert len(statistics) == 5 and se == 0.2
        self.checks.append(list(statistics))
        trip = len(self.checks) == 1
        return dict(sd=0.1 if trip else 0.0, limit=0.02, exceeded=trip, reason=None)

    def encompassing(self, systems):
        assert len(systems) == 2
        result = {}
        for variable, (r, delta, h, C, rows) in zip(("cpi", "earnings"), systems):
            assert C.shape == (len(rows), len(rows))
            mean, _, factor = beta.posterior(r, delta, h, C)
            sd = np.linalg.norm(factor, axis=-1) + self.sd_discrepancy
            result[variable] = {"by_horizon": {"mean": (mean + self.discrepancy).tolist(),
                                                "sd": sd.tolist()},
                                "pooled": {"mean": 0.5}, "rows": rows}
        return result

    def sentence(self, name, result, treatment, family=None):
        assert name in self.CONTRASTS and treatment in TREATMENTS and "subsets" in result
        assert (family is not None) == (name in SIGNALS)
        return f"{name}, {treatment}"


def _executor(**kwargs):
    """Keep the patched loaders in process and verify the production pool contract."""
    assert kwargs["mp_context"].get_start_method() == "spawn"
    assert kwargs["initializer"] is env.check_worker
    assert kwargs["max_workers"] == 1
    return ThreadPoolExecutor(1)


def _table(name, digest, iid):
    return f"| `{name}` | synthetic | `{digest}` |\n| `iid/{name}` | iid | `{iid}` |\n"


def _invented_chains(model, data, seed, *, kept, priors, nu_fixed, **unused):
    """The runner needs stored draws and a scripted gate, not a fitted posterior."""
    assert seed[0] == 95
    draws = params.prior_draw(model, np.random.default_rng(seed), 4 * kept,
                              priors=priors, nu_fixed=nu_fixed)
    return dict(draws=draws.reshape(4, kept, -1), seed=seed, kept=kept, diagnostics={}, rerun=False,
                passed=seed != [95, 2012, 0, 0, 0])


def _accepted(mean, chol, z, seed):
    """Invent distinct in-range weights, leaving the path transformation to the arm runner."""
    assert seed[0] == 96
    weights = np.clip(mean + np.einsum("kij,dkj->dki", chol, z), 0, 1)
    return weights, {"method": ["invented"] * 2}


def _small_schedule(job, refits, shifts):
    """Keep one shared origin, the gate failure and cases that distinguish the dispatches."""
    fits = []
    for fit in (*job.fits, *refits):
        if fit.forward:
            fits.append(fit)
            continue
        if fit.s is not None and fit.arm != "A0M" and (fit.s, fit.arm) != (14, "A0"):
            continue
        origins = (2017,)
        if fit.arm == "A0":
            origins = (2012, 2017)
        elif (fit.cfg, fit.arm) == ("k0", "A0M"):
            origins = (2017, 2022)
        elif fit.s is not None and fit.s != 1:
            origins = (2022,)
        fits.append(replace(fit, origins=origins))
    job.fits = tuple(fits)
    job.shifts = tuple(c for c in (*job.shifts, *shifts)
                       if c.cfg in fit_arms.SETS or c.cfg in ("k0-s19", "k0-s20")
                       or (c.cfg == "k0-s12" and c.arm in ("A2", "A2M"))
                       or (c.cfg == "k0-s14" and c.arm == "A2")
                       or (c.cfg in ("k0-s01", "k0-s04", "k0-s14", "k0-s23") and c.arm == "A2M"))


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """Use all five invented seed sets and a refit that leaves A1′ unchanged."""
    root = tmp_path_factory.mktemp("invented")
    with pytest.MonkeyPatch.context() as patch:
        try:
            extra = [replace(f, origins=ORIGINS) for f in configs.fits() if f.s == 1]
            extra_shifts = [c for c in configs.combinations() if c.cfg == "k0-s01"]
            job = synthetic_run.install(patch, root, origins=ORIGINS, sets=5, draws=4, kept=4)
            patch.setattr(arms, "fit", _invented_chains)
            patch.setattr(combos, "truncated", _accepted)
            patch.setattr(records.os, "fsync", lambda fd: None)
            _small_schedule(job, extra, extra_shifts)
            # The fixture never edits the checkout. Capture the file inventory only once.
            files = fit_arms._code_files()
            patch.setattr(fit_arms, "_code_files", files.copy)
            patch.setattr(configs, "fits", lambda: job.fits)
            patch.setattr(configs, "combinations", lambda: job.shifts)
            job.provenance.update(platform="then", triple_lock={"head": "synthetic"}, software={})
            job.provenance["code"]["commit"] = "then"
            job.run()
            job.calibration = root / "calibration.json"
            job.iid = root / "iid" / "calibration.json"
            for path in (job.calibration, job.iid):
                records.write(path, dict(iid=path == job.iid, calibration={
                    key: {"kappa": value} for key, value in KAPPAS.items()}))
            job.tables = {"POWER_HASHES.md": _table(
                "calibration.json", records.sha256(job.calibration), records.sha256(job.iid))}
            patch.setattr(score, "_table", job.tables.__getitem__)
            patch.setattr(score, "_published", lambda: [{"origin_year": 2017}])
            patch.setattr(score, "ProcessPoolExecutor", _executor)
            patch.setattr(uprating_model, "cell_scores", _Cells(), raising=False)
            patch.setattr(uprating_model, "contrasts", _Contrasts(), raising=False)
            yield job
        finally:
            shutil.rmtree(root)


def _register(job):
    job.tables["DRAW_HASHES.md"] = _table(
        "manifest.sha256", records.sha256(job.out / "manifest.sha256"), "0" * 64)


def _run(job, out, *extra, calibration=None):
    return score.main(["--arms", str(job.out), "--calibration", str(calibration or job.calibration),
                       "--out", str(out), "--workers", "1", *extra])


@pytest.fixture
def score_dir(tmp_path):
    """Discard all synthetic outputs at teardown (REGISTRATION.md, Outputs)."""
    root = tmp_path / "scores"
    root.mkdir()
    try:
        yield root
    finally:
        shutil.rmtree(root)


@pytest.fixture
def output(score_dir):
    """Open a score directory with an empty schedule (REGISTRATION.md, Outputs)."""
    current = {"inputs": {"digest": "invented"}, "code": {"digest": "test"}}
    arms = SimpleNamespace(root=score_dir.parent / "arms", run="synthetic", provenance=current)
    return score_dir, lambda: score._Output(score_dir, arms, current, "calibration", [], False)


@pytest.mark.parametrize("claimed", [False, True])
def test_refuse_unrelated_temporary(output, claimed):
    """An unrelated file survives both a first start and a resume (Outputs)."""
    root, start = output
    if claimed:
        start()
    notes = root / "notes.tmp"
    notes.write_bytes(b"keep")
    if not claimed:
        (root / f"{records.TEMP_PREFIX}interrupted.tmp").touch()
    before = set(root.iterdir())
    with pytest.raises(ValueError):
        start()
    assert notes.read_bytes() == b"keep"
    assert set(root.iterdir()) == before


def test_finder_file_does_not_stop_a_resume(output):
    """A score folder opened in Finder still resumes (Outputs)."""
    root, start = output
    start()
    (root / score.FINDER).write_bytes(b"view settings")
    start()
    assert (root / score.FINDER).exists()


def test_resume_removes_reserved_temporaries(output):
    """Only interrupted record and marker writes are disposable (Outputs)."""
    root, start = output
    start()
    partial = root / f"{records.TEMP_PREFIX}interrupted.tmp"
    marker = root / "RUN.json.interrupted.tmp"
    partial.touch()
    marker.touch()
    start()
    assert not partial.exists() and not marker.exists()


@pytest.mark.parametrize("fault", [
    "unregistered", "changed file", "incomplete", "missing record", "unlisted array",
    "changed source", "extra source", "missing source", "code digest", "digest",
    "signal_family_sha256", "obr_forecast_errors_sha256", "obr_central_forecast_sha256",
    "triple_lock", "iid", "iid named primary", "wrong hash", "other run",
])
def test_start_refused_before_outturns(stored, monkeypatch, tmp_path, fault):
    """For inventory failures, re-register even the damaged index (REGISTRATION.md, Outputs)."""
    out = tmp_path / "output"
    root = stored.out
    calibration = stored.calibration
    calls = []
    monkeypatch.setattr(inputs, "scoring_outturns", lambda *args: calls.append(args))
    current = copy.deepcopy(stored.provenance)
    monkeypatch.setattr(fit_arms, "_provenance", lambda: current)
    files = fit_arms._code_files()
    monkeypatch.setattr(fit_arms, "_code_files", lambda: files)
    manifest = root / "manifest.sha256"
    index = root / "arms.json"
    array = root / "paths/k0/A0M/2017.pairs.npy"
    originals = {path: path.read_bytes() for path in (manifest, index, array)}
    try:
        # Keep one history and the imported forward fit. Each refusal still traverses
        # the actual manifest, seals, array checksums and schedule.
        fit = next(f for f in stored.fits if (f.cfg, f.arm) == ("k0", "A0M"))
        monkeypatch.setattr(configs, "fits", lambda: (replace(fit, origins=(2017,)),))
        monkeypatch.setattr(configs, "combinations", lambda: ())
        row = records.load(index)
        hashes = score._manifest(originals[manifest])
        keep = ("fits/k0/A0M/2017.", "paths/k0/A0M/2017.", "uniforms/k0/2017.",
                "fits/fwd/A0M/", "forward/A0M.", "forward/A0M-primary.",
                "forward/A0M-by_target_year.", "RUN.json", "arms.json")
        hashes = {path: digest for path, digest in hashes.items() if path.startswith(keep)}
        row["records"] = {path: seal for path, seal in row["records"].items() if path in hashes}
        row["failed_fits"] = []
        row["counts"] = {"fits": 2, "paths": 1, "uniforms": 1, "forward": 3}
        if fault == "changed file":
            array.write_bytes(originals[array] + b"corrupt")
        elif fault == "incomplete":
            row["complete"] = False
        elif fault == "missing record":
            name = "paths/k0/A0M/2017.json"
            del row["records"][name], hashes[name]
        elif fault == "unlisted array":
            del hashes[array.relative_to(root).as_posix()]
        elif fault == "changed source":
            files["scripts/fit_arms.py"] = "0" * 64
        elif fault == "extra source":
            files["scripts/extra.py"] = "0" * 64
        elif fault == "missing source":
            del files["scripts/fit_arms.py"]
        elif fault == "code digest":
            current["code"]["digest"] = "different"
        elif fault in current["inputs"]:
            current["inputs"][fault] = "different"
        elif fault == "triple_lock":
            current["triple_lock"]["head"] = "different"
        elif fault.startswith("iid"):
            calibration = stored.iid
            if fault == "iid named primary":
                monkeypatch.setitem(stored.tables, "POWER_HASHES.md",
                                    _table("calibration.json", records.sha256(calibration), ""))
        elif fault == "wrong hash":
            calibration = tmp_path / "calibration.json"
            calibration.write_bytes(stored.calibration.read_bytes() + b"\n")
        elif fault == "other run":
            runs.claim(out, "score", {"inputs": {"digest": "other"}}, fit_arms.ROOT)
        records.write(index, row)
        hashes["arms.json"] = records.sha256(index)
        manifest.write_text("".join(f"{digest}  ./{name}\n" for name, digest in hashes.items()))
        _register(stored)
        if fault == "unregistered":
            stored.tables["DRAW_HASHES.md"] = ""
        with pytest.raises(ValueError):
            _run(stored, out, calibration=calibration)
        assert not calls
    finally:
        for path, raw in originals.items():
            if raw != path.read_bytes():
                path.write_bytes(raw)
        if out.exists():
            shutil.rmtree(out)


@pytest.mark.parametrize("during_summaries", [False, True])
def test_rejected_scores_cannot_resume(stored, score_dir, monkeypatch, during_summaries):
    """Restoring the original inputs cannot rehabilitate rejected scores (Outputs)."""
    _register(stored)
    changed = copy.deepcopy(stored.provenance)
    changed["inputs"]["digest"] = "changed outturns"
    checks = iter([stored.provenance] * (2 if during_summaries else 1) + [changed])
    monkeypatch.setattr(fit_arms, "_provenance", lambda: next(checks, stored.provenance))
    with pytest.raises(ValueError, match="scoring inputs changed"):
        _run(stored, score_dir)
    row = records.load(score_dir / "cells/k0/measured/A0M/2017.json")
    with pytest.raises(ValueError, match="fresh --out"):
        _run(stored, score_dir)
    assert not (score_dir / score.MANIFEST).exists()
    assert all((score_dir / name).exists() == during_summaries for name in score.OUTPUTS)
    assert records.load(score_dir / "REJECTED.json") == records.seal({
        "run": row["run"], "identity": row["identity"], "reason": "scoring inputs changed"})


def _job(stored, cfg, arm, origin, *pending):
    """Read one job without retaining the rest of the inventory."""
    fits, shifts = fit_arms._plan("all", cfg.endswith("d"))[:2]
    fit = next(f for f in fits if f.cfg == cfg and f.arm == arm and not f.forward)
    names = [f"fits/{cfg}/{arm}/{origin}", f"paths/{cfg}/{arm}/{origin}",
             fit_arms._uniforms(fit, origin)]
    keys = [(cfg, t, arm) for t in TREATMENTS]
    for c in shifts:
        if (c.base_cfg, c.base) == (cfg, arm):
            names.append(f"combos/{c.cfg}/{c.treatment}/{c.arm}/{origin}")
            keys.append((c.cfg, c.treatment, c.arm))
    rows = {name: records.load(stored.out / (name + ".json")) for name in names}
    return score._Job(stored.out, fit, origin, rows, tuple(pending or keys))


def test_suspended_cell(stored, monkeypatch):
    """Only CPI scores separately in 2021 (REGISTRATION.md, Scores)."""
    cells = _Cells(capture=True)
    monkeypatch.setattr(uprating_model, "cell_scores", cells)
    key = ("k0", "suspended", "A0M")
    row = score._worker(_job(stored, "k0", "A0M", 2017, key))[key]
    pairs = np.load(stored.out / "paths/k0/A0M/2017.pairs.npy")
    pairs[:, :, -1, 1] = pairs[:, :, -1, 0]
    y = np.array(list(synthetic_run.outturns(2017, "as_published").values()))
    y[-1, 1] = y[-1, 0]
    for method in ("rule", "path"):
        (actual, targets, origin, *rest), = cells.seen(method)
        np.testing.assert_array_equal(actual, pairs)
        np.testing.assert_array_equal(targets, y)
        assert origin == 2017 and rest == ([True] if method == "rule" else [])
    assert [cpi_only for *_, cpi_only in cells.seen("log")] == [False, False, False, True]
    for h, (x, target) in enumerate(cells.seen("energy")):
        columns = 1 if h == 3 else 2
        np.testing.assert_array_equal(x, pairs[:, :, h, :columns].swapaxes(0, 1))
        np.testing.assert_array_equal(target, y[h, :columns])
    assert len(cells.seen("crps")) == len(cells.seen("interval")) == 7
    for field in ("crps", "mean", "inside_80"):
        assert row["cells"]["4"][field][1] is None
        assert row["cells"]["3"][field][1] is not None


@pytest.mark.parametrize("cfg,arm,treatment", [
    ("k0", "A2M", "measured"), ("k0", "A2M", "suspended"),
    ("k0", "A2M_beta1", "measured"), ("k0", "A2M_betamean", "measured"),
    ("k0-s12", "A2M", "suspended"), ("k0-s19", "S3", "measured"),
    ("k0-s04", "A2M", "measured"), ("k0-s14", "A2M", "suspended"),
    ("k0-s23", "A2M", "measured"),
])
def test_mixture_dispatch(stored, monkeypatch, cfg, arm, treatment):
    """Calculate expected Gaussian shifts directly from the named treatment and source."""
    cells = _Cells(capture=True)
    monkeypatch.setattr(uprating_model, "cell_scores", cells)
    key = (cfg, treatment, arm)
    path = stored.out / f"combos/{cfg}/{treatment}/{arm}/2022"
    combo = records.load(path.with_suffix(".json"))
    source = combo["base_cfg"]
    job = _job(stored, source, "A0M", 2022, key)
    row = score._worker(job)[key]
    before = np.load(stored.out / f"paths/{source}/A0M/2022.pairs.npy")
    mu = before.mean(axis=(0, 1))
    f = (forecasts.obr_matrix() if arm == "A2M" or arm.startswith("A2M_")
         else forecasts.signal_matrix(arm, variant=combo["variant"]))[-4:]
    delta = np.where(np.isfinite(f), f - mu, 0.0)
    draws = np.load(stored.out / f"fits/{source}/A0M/2022.npy")
    retained = diagnostics.retained(draws, "A0M")[0]
    p = params.unpack("A0M", retained[diagnostics.pick(len(retained), stored.draws)],
                      nu_fixed=30 if cfg == "k0-s23" else None)
    data = configs.data(job.fit, 2022)
    u = np.load(stored.out / "uniforms/k0/2022.npy")
    w = generator.forecast_weights("A0M", p, data, u)
    means, cov = generator.gaussian_components("A0M", p, data, w)
    if combo["kind"] == "truncated":
        weight = np.load(path.with_suffix(".beta.npy"))
        means = means + weight.transpose(0, 2, 1)[:, None] * delta
    else:
        means = means + np.asarray(combo["beta_mean"]).T * delta
        extra = (np.asarray(combo["beta_chol"]) ** 2).sum(axis=-1).T * delta**2
        cov[..., 0, 0] += extra[:, 0]
        cov[..., 1, 1] += extra[:, 1]
    y = list(synthetic_run.outturns(2022, "latest" if cfg == "k0-s14" else "as_published").values())
    assert len(cells.seen("log")) == 4
    for h, (m, v, target, cpi_only) in enumerate(cells.seen("log")):
        np.testing.assert_allclose(m, means[:, :, h])
        np.testing.assert_allclose(v, cov[:, :, h])
        np.testing.assert_array_equal(target, y[h])
        assert not cpi_only
    assert row["arrays"][f"fits/{source}/A0M/2022.npy"] == records.sha256(
        stored.out / f"fits/{source}/A0M/2022.npy")
    assert records.sha256(path.with_suffix(".npy")) in row["arrays"].values()


def test_replay_once_and_check_hash(stored, monkeypatch):
    """One parameter pick and scale replay serve both treatments and every shift."""
    job = _job(stored, "k0", "A0M", 2017)
    pick, weights = diagnostics.pick, generator.forecast_weights
    picks, uniforms = [], []

    def select(R, n):
        picks.append(n)
        return pick(R, n)

    def replay(arm, p, data, u):
        uniforms.append(u)
        return weights(arm, p, data, u)

    monkeypatch.setattr(diagnostics, "pick", select)
    monkeypatch.setattr(generator, "forecast_weights", replay)
    assert score._worker(job).keys() == set(job.pending)
    assert picks == [stored.draws] and len(uniforms) == 1
    np.testing.assert_array_equal(uniforms[0], np.load(stored.out / "uniforms/k0/2017.npy"))
    job.rows["paths/k0/A0M/2017"]["w_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="w_sha256"):
        score._worker(job)


def test_one_reading_uses_both_functions(stored, monkeypatch):
    """Check the CPI-only dispatch without needing the sensitivity's module."""
    key = ("k0", "measured", "A0M")
    job = _job(stored, "k0", "A0M", 2017, key)
    calls = []
    data = configs.data(job.fit, 2017)

    def weights(arm, p, readings, u):
        assert np.isnan(readings["z_o"][1])
        calls.append("weights")
        return generator.forecast_weights(arm, p, data, u)

    def components(arm, p, readings, w, f=None, **kwargs):
        assert np.isnan(readings["z_o"][1])
        calls.append("components")
        return generator.gaussian_components(arm, p, data, w, f, **kwargs)

    route = SimpleNamespace(forecast_weights=weights, gaussian_components=components)
    monkeypatch.setattr(uprating_model, "one_reading", route, raising=False)
    score._worker(replace(job, fit=replace(job.fit, s=24)))
    assert calls == ["weights", "components"]


@pytest.mark.parametrize("cfg,arm", [("a1", "A1"), ("k0", "A1prime")])
def test_b1_centre(stored, monkeypatch, cfg, arm):
    cells = _Cells(capture=True)
    monkeypatch.setattr(uprating_model, "cell_scores", cells)
    job = _job(stored, cfg, arm, 2017, (cfg, "measured", arm))
    score._worker(job)
    y = list(synthetic_run.outturns(2017, job.fit.vintage).values())
    centre = forecasts.obr_matrix()[CELLS[:, 0] == 2017]
    for h, (means, _, target, _) in enumerate(cells.seen("log")):
        assert (means == centre[h]).all()
        np.testing.assert_array_equal(target, y[h])


def test_encompassing_tolerance(stored, monkeypatch):
    """Check the measured posterior against both forward mappings."""
    _register(stored)
    source = score._Arms(stored.out, stored.provenance)
    fits = fit_arms._plan("all")[0]
    monkeypatch.setattr(uprating_model.contrasts, "discrepancy", 0.9e-10)
    score._encompassing(source, fits)
    monkeypatch.setattr(uprating_model.contrasts, "discrepancy", 1.1e-10)
    with pytest.raises(ValueError, match="beta_mean"):
        score._encompassing(source, fits)
    monkeypatch.setattr(uprating_model.contrasts, "discrepancy", 0.0)
    monkeypatch.setattr(uprating_model.contrasts, "sd_discrepancy", 1.1e-10)
    with pytest.raises(ValueError, match="beta_sd"):
        score._encompassing(source, fits)


def test_reference_rows_use_each_origins_readings(stored, monkeypatch):
    """The last statutory year and the fixed months belong to the origin scored."""
    seen = []
    monkeypatch.setattr(uprating_model.cell_scores, "reference_means", lambda *args: seen.append(args))
    for vintage in inputs.VINTAGES:
        score._references(vintage)
        obr, last, january, autumn = seen.pop()
        np.testing.assert_array_equal(obr, forecasts.obr_matrix())
        data = inputs.arm_data(2022, vintage)
        for i, origin in enumerate(inference.ORIGINS):
            np.testing.assert_array_equal(last[i], data["s"][data["years"] == origin - 1][0])
            reading = data["z_o"] if origin == 2022 else data["z"][origin - data["start"] - 1]
            assert (january[i], autumn[i]) == tuple(reading)


def test_arm_summary_by_hand(monkeypatch):
    """Check masks, horizons and weights on scores known by construction."""
    cells = _Cells()
    seen = {}
    monkeypatch.setattr(uprating_model, "cell_scores", cells, raising=False)
    monkeypatch.setattr(cells, "rmse", lambda mean, y, keep: seen.setdefault(len(seen), (mean, y, keep)))
    monkeypatch.setattr(cells, "rule_summary", lambda rows, suspended, expected: (len(rows), expected))
    origins = [int(o) for o in inference.ORIGINS if o != 2012]
    rows = {o: {"rule": {}, "path": {}, "cells": {str(h): {
        "energy": o + 10 * h, "log": h, "concentration": o, "crps": [h, 2 * h],
        "mean": [o, None if o + h == 2021 else h],
        "inside_80": [h < 3, None if o + h == 2021 else h == 4]} for h in range(1, 5)}} for o in origins}
    y = np.arange(104.0).reshape(52, 2)
    mask = CELLS[:, 1] < 4
    result = score._arm_summary(rows, mask, y, {"obr": y + 1}, True)
    keep = mask & (CELLS[:, 0] != 2012)
    years = {t: [10 * h + o for o, h in CELLS[keep] if o + h == t] for t in set(CELLS[keep].sum(axis=1))}
    means = {t: np.mean(values) for t, values in years.items()}
    assert result["means"]["energy"]["mean"] == pytest.approx(np.mean(list(means.values())))
    assert result["means"]["energy"]["part_2021_23"] == pytest.approx(
        sum(means[t] for t in (2021, 2022, 2023)) / len(means))
    assert result["crps"] == {"cpi": 2.0, "earnings": 4.0}
    assert result["coverage_80"] == {"cpi": {"1": 1.0, "2": 1.0, "3": 0.0, "4": None},
                                     "earnings": {"1": 0.0, "2": 0.0, "3": 0.0, "4": None}}
    assert result["concentration"] == {"minimum": 2010.0, "median": 2016.5}
    assert result["rule_summary"] == {"test_a": (7, 7), "test_b": (12, 13)}
    assert result["scored"] == CELLS[keep].tolist()
    subsets = list(inference.SUBSETS.values())
    for i, (mean, target, used) in seen.items():
        np.testing.assert_array_equal(used, keep & subsets[i // 2])
        valid = np.column_stack((keep, keep & (CELLS.sum(axis=1) != 2021)))
        np.testing.assert_array_equal(np.isfinite(mean), valid)
        np.testing.assert_array_equal(target, np.where(valid, y, np.nan))
    assert len(seen) == 6


def test_scores_use_each_configurations_vintage_and_cells(stored, monkeypatch):
    """Only s = 14 and A1 score on the latest vintage, and a signal keeps its own cells."""
    seen = []
    monkeypatch.setattr(score, "_arm_summary", lambda *args: seen.append(args) or {})
    monkeypatch.setattr(score, "_references", lambda vintage: vintage)
    masks = score._masks()
    cells = defaultdict(dict)
    schedule = {"k0": {"A0M", "S3"}, "k0-s19": {"S3"}, "k0-s14": {"A0"}, "a1": {"A1"}}
    score._scores(cells, schedule, masks)
    expected = [[("as_published", None), ("as_published", "S3")], [("as_published", "k0-s19")],
                [("latest", None)], [("latest", None)]]
    order = [(*row, t) for rows in expected for t in TREATMENTS for row in rows]
    assert len(seen) == len(order) == 10
    for (_, mask, y, references, suspended), (vintage, family, treatment) in zip(seen, order):
        assert references == vintage and suspended == (treatment == "suspended")
        np.testing.assert_array_equal(mask, masks[family] if family else np.ones(52, bool))
        np.testing.assert_array_equal(y, combos.y_matrix(vintage, treatment))
    assert not np.array_equal(combos.y_matrix("latest", "measured"),
                              combos.y_matrix("as_published", "measured"))


def test_signal_cells_in_scores(stored):
    """Keep CPI-only cells and whole paths, dropping uncovered horizons (Multiplicity)."""
    origins = (2012, 2017)
    cell = dict(energy=1, log=2, concentration=3, crps=[1, 2], inside_80=[True, True], mean=[2, 4])
    rows = {o: {"cells": dict.fromkeys("1234", cell), "path": {"energy": 1},
                "rule": {"origin_year": o, "target_years": list(range(o + 1, o + 5))}}
            for o in origins}
    arms = {"A0M", "S2", "S4"}
    cells = defaultdict(dict, {("k0", t, arm): rows for t in TREATMENTS for arm in arms})
    table = score._scores(cells, {"k0": arms}, score._masks())["k0"]["measured"]
    s4 = table["S4"]["origins"]
    assert {(o, h) for o, row in s4.items() for h in row["cells"]} == {
        (str(o), h) for o in origins for h in ("1", "2")}
    for o in origins:
        assert s4[str(o)]["path"] == rows[o]["path"]
        assert s4[str(o)]["rule"] == rows[o]["rule"]
        assert set(table["A0M"]["origins"][str(o)]["cells"]) == set("1234")
    first = (CELLS == (2012, 1)).all(axis=1)
    assert np.isfinite(forecasts.signal_matrix("S2")[first]).tolist() == [[True, False]]
    assert table["S2"]["origins"]["2012"]["cells"]["1"] == cell


def test_check_uses_the_base_sets_error(monkeypatch):
    """The limit comes from set k0, or k0d after doubling (Monte Carlo check)."""
    limits = []
    fake = SimpleNamespace(monte_carlo_check=lambda values, se: limits.append((values, se)) or {})
    monkeypatch.setattr(uprating_model, "contrasts", fake, raising=False)
    results = {f"k{k}{d}": {"measured": {PRIMARY: {"log": {
        "cells": [[2017, 1, 2018, 0.5]],
        "subsets": {"test_b": dict(statistic=k, se=10 * k + len(d), reason=None, outcome=None)}}}}}
        for k in range(5) for d in ("", "d")}
    for sets in (fit_arms.SETS, tuple(fit_arms.ORIGINAL)):
        score._check(results, sets, "measured", PRIMARY, "log", KAPPAS)
    assert limits == [([0, 1, 2, 3, 4], 0), ([0, 1, 2, 3, 4], 1)]


def test_family_keeps_a_signal_with_no_cells(monkeypatch):
    """A signal that lost every cell stays in the family of five (Multiplicity)."""
    seen = []
    fake = SimpleNamespace(signal_family=lambda rows: seen.append(rows) or dict.fromkeys(rows, "x"))
    monkeypatch.setattr(uprating_model, "contrasts", fake, raising=False)
    table = {s: {m: {"cells": [] if s == "S4" else [m]} for m in ("energy", "log")} for s in SIGNALS}
    score._family(table, sorted(SIGNALS))
    assert seen == [{s: None if s == "S4" else {"cells": ["energy"], "holm": "x"} for s in SIGNALS}]
    assert all("holm" not in rows["log"] for rows in table.values())


def test_log_signal_outcomes_are_unadjusted(monkeypatch):
    """The log check reports each seed set's raw outcome (Monte Carlo check)."""
    monkeypatch.setattr(uprating_model, "contrasts", _Contrasts(), raising=False)
    results = {}
    for cfg in fit_arms.SETS:
        table = {s: {m: {"cells": [[2017, 1, 2018, 1.0]], "subsets": {"test_b": dict(
            statistic=1.0, se=0.2, reason=None, outcome=inference.VERDICTS[1])}}
            for m in score.METRICS} for s in SIGNALS}
        score._family(table, SIGNALS)
        results[cfg] = {"measured": table}
    check = score._check(results, fit_arms.SETS, "measured", "S2", "log", KAPPAS)
    assert check["outcomes"] == [inference.VERDICTS[1]] * len(fit_arms.SETS)


def test_arm_with_no_fit_is_dropped(monkeypatch):
    """An arm that failed at every origin leaves no cells. The base set never stands in (Fitting)."""
    monkeypatch.setattr(uprating_model, "contrasts", _Contrasts(), raising=False)
    rows = {int(o): {"cells": {str(h): {"energy": 1.0, "log": 1.0} for h in range(1, 5)}}
            for o in inference.ORIGINS}
    cells = defaultdict(dict, {(cfg, "measured", arm): rows for cfg, arm in (
        ("k0", "A2M"), ("k0", "A0M"), ("k1", "A0M"))})
    result = score._comparison("k1", {"A2M", "A0M"}, "measured", PRIMARY,
                               _Contrasts.CONTRASTS[PRIMARY], cells, score._masks(), KAPPAS)
    for row in result.values():
        assert row["cells"] == [] and row["dropped"] == CELLS.tolist()
        assert row["arm"]["mean"] is None and row["drop_reason"]


@pytest.mark.parametrize("cfg", [None, "k0", "k0d"])
def test_forward_labels(monkeypatch, cfg):
    """Each pair carries its own contrast's verdict, from the draws that verdict uses."""
    monkeypatch.setattr(uprating_model, "cell_scores", _Cells(), raising=False)
    outcomes = {("k0", "A2M"): 2, ("k0d", "A2M"): 0, ("k0", "A2"): 1, ("k0d", "A2"): 0}
    results = {c: {"measured": {f"{arm}-{arm.replace('2', '0')}": {"energy": {"subsets": {"test_b": {
        "outcome": inference.VERDICTS[outcomes.get((c, arm), 0)], "reason": None}}}}
        for arm in ("A2M", "A2")}} for c in ("k0", "k0d", "k0-s14")}
    results["monte_carlo"] = {"measured": {PRIMARY: {"energy": {"cfg": cfg} if cfg else {}}}}
    years = {"": 12, "-s14": 12, "-primary": 4, "-by_target_year": 4}
    rows = {f"forward/{base}{suffix}": {"pairs_sha256": suffix} for base in ("A0", "A0M") for suffix in years}
    del rows["forward/A0-s14"]
    arms = SimpleNamespace(rows=rows, array=lambda name, field: np.zeros((
        1, 2, 20, years[name.removeprefix("forward/A0M").removeprefix("forward/A0")], 2)))
    result = score._forward(arms, results)
    expected = {None: (None, None), "k0": (2, "inconclusive"), "k0d": (0, "A2M")}[cfg]
    for suffix in years:
        row = result["A0M" + suffix]
        assert "cfg" not in row
        if suffix == "-s14":
            assert row["verdict_cfg"] == row["draws_cfg"] == "k0-s14"
            assert row["verdict"] is row["supported"] is None
            continue
        assert (row["verdict_cfg"], row["draws_cfg"]) == (cfg, "fwd")
        assert row["supported"] == expected[1] and row["pair"] == "primary"
        assert row["verdict"] == (None if cfg is None else inference.VERDICTS[expected[0]])
        assert row["verdict_bearing"] == (suffix != "-by_target_year")
        annual = result["A0" + suffix]
        assert (annual["verdict_cfg"], annual["draws_cfg"]) == ("k0", "fwd")
        assert (annual["supported"], annual["pair"]) == ("A0", "secondary")
    assert result["A0-s14"] == {"reason": "forward fit failed the convergence gate"}


def test_failures_name_a_place_but_no_value(capsys):
    """Only this step's own messages are quoted, in the parent or a worker (Outputs)."""
    def report(call, *args):
        with pytest.raises(Exception) as failure:
            call(*args)
        return score._report(failure.value)

    assert re.fullmatch(r"ValueError: invalid manifest.sha256 \(.*score.py:\d+ _manifest\)",
                        report(score._manifest, b"nonsense\n"))
    cells = {2010: {"cells": {str(h): {"energy": "3.25 points"} for h in range(1, 5)}}}
    text = report(score._values, cells, "energy")
    assert "3.25" not in text and text.endswith("_values)")
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        text = report(pool.submit(float, "3.25 points").result)
    assert "3.25" not in text and text.startswith("ValueError (") and "process.py" in text


def _check_contrasts(job, results):
    """Check the comparison inventory, calibration widths and failed cells from each side."""
    definitions = _Contrasts.CONTRASTS
    masks = score._masks()
    verdicts = 0
    labels = {"primary": ("primary", "sensitivity"),
              "secondary": ("secondary, unadjusted, one of six contrasts under two treatments",) * 2,
              "signal": ("Holm-adjusted signal", "descriptive signal"),
              "beside": ("sensitivity",) * 2}
    fits, shifts = fit_arms._plan("all", True)[:2]
    changes = {}
    for item in (*job.fits, *job.shifts, *fits, *shifts):
        if item.cfg != "a1" and not getattr(item, "forward", False):
            changes.setdefault(item.cfg, set()).add(item.arm)
    assert "a1" not in results
    for cfg, arms in changes.items():
        sensitivity = "-s" in cfg
        for treatment in TREATMENTS:
            expected = dict(definitions)
            if sensitivity:
                expected = {name: (a, b, kind) for name, (a, b, kind) in definitions.items()
                            if kind != "beside" and (a in arms or b in arms)}
            elif treatment == "suspended":
                expected[PRIMARY + "_ex_2021"] = definitions[PRIMARY]
            table = results[cfg][treatment]
            assert table.keys() == expected.keys()
            for name, (a, b, kind) in expected.items():
                assert table[name].keys() == {"energy", "log"}
                fallback = "k0d" if cfg == "k0d-s12" else "k0"
                for metric, row in table[name].items():
                    special = not sensitivity and (treatment, name, metric) == (
                        "measured", PRIMARY, "energy")
                    assert {k: v["kappa"] for k, v in row["subsets"].items()} == (
                        KAPPAS if special else dict.fromkeys(KAPPAS, KAPPAS["test_b"]))
                    assert ("holm" in row) == (
                        metric == "energy" and kind == "signal" and treatment == "measured"
                        and not sensitivity)
                    label = labels[kind][TREATMENTS.index(treatment)]
                    if sensitivity or name not in definitions:
                        label = "sensitivity"
                    elif cfg not in ("k0", "k0d") and kind != "beside":
                        label = "seed set for the Monte Carlo check"
                    assert row["score_role"] == ("primary" if metric == "energy" else "secondary")
                    if metric == "log":
                        label = {"primary": "primary contrast, secondary score",
                                 "Holm-adjusted signal": "signal, secondary score, unadjusted"}.get(
                                     label, label + ", secondary score")
                    assert row["label"] == label
                    mask = np.ones(52, bool)
                    if name not in definitions:
                        mask = CELLS.sum(axis=1) != 2021
                    elif kind == "signal":
                        mask = masks[cfg if cfg in ("k0-s19", "k0-s20") else name]
                    assert row["registered"] == CELLS[mask].tolist()
                    for at, *rest in row["beside"].values():
                        assert results[at][rest[0]][rest[1]]
                    doubled = cfg.split("-")[0].endswith("d")
                    assert row["beside"]["truncated"][0] == ("k0d-s12" if doubled else "k0-s12")
                    # The fake check trips on the primary alone, so only its verdict moves to k0d.
                    verdict = (metric == "energy" and cfg == ("k0d" if name == PRIMARY else "k0")
                               and (kind == "secondary"
                                    or kind in ("primary", "signal") and treatment == "measured"
                                    and name in definitions))
                    verdicts += verdict
                    assert row["verdict_bearing"] == verdict
                    assert row["sentence"] == (f"{name}, {treatment}" if verdict else None)
                    for field, arm in (("arm", a), ("comparator", b)):
                        side = row[field]
                        source = cfg if arm in arms else fallback
                        assert (side["arm"], side["cfg"]) == (arm, source)
                        if source in ("k0", "k0d") and arm in (
                                "A0", "A2", "A2_beta1", "A2_betamean"):
                            assert {tuple(c) for c in row["dropped"]} >= {
                                (2012, h) for h in range(1, 5)}
                            assert not any(c[0] == 2012 for c in row["cells"])
    assert verdicts == 1 + 2 * 6 + 5
    for cfg, count in (("k0-s19", 33), ("k0-s20", 23)):
        assert len(results[cfg]["measured"]["S3"]["log"]["registered"]) == count


def _check_monte_carlo(results, draws):
    """Use the intersection only for Monte Carlo, and double just the first statistic."""
    checks = results["monte_carlo"]
    for t, table in checks.items():
        assert table.keys() == results["k0"][t].keys()
        for name, entry in table.items():
            special = t == "measured" and name == PRIMARY
            assert set(entry) == ({"energy", "log"} if special else {"log"})
            for metric, item in entry.items():
                tripped = special and metric == "energy"
                assert item["reported"] == ("doubled" if tripped else "original")
                assert item["draws"] == draws * (2 if tripped else 1)
                for run in ("original", "doubled"):
                    check = item[run]
                    assert len(check["sets"]) == len(check["statistics"]) == 5
                    assert check["exceeded"] == (run == "original" and tripped)
    check = checks["measured"]["A2-A0"]["log"]["original"]
    assert check["cells"] == [[2017, h] for h in range(1, 5)]
    for cfg, value in zip(check["sets"], check["statistics"]):
        own = results[cfg]["measured"]["A2-A0"]["log"]["cells"]
        assert len(own) == (4 if cfg == "k0" else 8)
        assert value == pytest.approx(np.mean([d for o, _, _, d in own if o != 2012]))


def _completed(job, out, capsys, *extra):
    """Accept only counts and elapsed time, including on resume."""
    capsys.readouterr()
    uprating_model.contrasts.checks.clear()
    assert _run(job, out, *extra) == 0
    assert re.fullmatch(r"jobs=\d+ records=\d+ seconds=\d+\.\d{3}\n", capsys.readouterr().out)
    manifest = (out / "manifest.sha256").read_bytes()
    for name, digest in score._manifest(manifest).items():
        assert records.sha256(out / name) == digest
    return manifest


def _check_resume(job, out, capsys, patch, current):
    """Resume a partial job and a partial publication under the same run id."""
    # Reuse the immutable draw inventory across simulated kills. Reopen every
    # score file on each attempt. The doubled run verifies its own new inventory.
    inventory = score._Arms(job.out, current)

    def verified(root, provenance):
        assert root == job.out.resolve() and provenance == current
        return inventory

    patch.setattr(score, "_Arms", verified)
    expected = _completed(job, out, capsys)
    paths = sorted((out / "cells").rglob("*.json"))
    (out / "manifest.sha256").unlink()
    for path in (paths[0], paths[len(paths) // 2], paths[-1]):
        path.unlink()
    for name in score.OUTPUTS:
        (out / name).unlink()
    write = records.write
    for stop in (paths[0], out / "contrasts.json"):
        def interrupted(path, row):
            result = write(path, row)
            if path == stop:
                raise KeyboardInterrupt
            return result

        with pytest.MonkeyPatch.context() as patch, pytest.raises(KeyboardInterrupt):
            patch.setattr(records, "write", interrupted)
            uprating_model.contrasts.checks.clear()
            _run(job, out)
    assert _completed(job, out, capsys) == expected
    other = out.parent / "calibration.json"
    records.write(other, dict(records.load(job.calibration), calibration={
        key: {"kappa": 2 * value} for key, value in KAPPAS.items()}))
    with pytest.MonkeyPatch.context() as patch, pytest.raises(ValueError):
        patch.setitem(job.tables, "POWER_HASHES.md", _table("calibration.json", records.sha256(other), ""))
        _run(job, out, calibration=other)
    path = paths[0]
    original = path.read_bytes()
    row = records.load(path)
    row["cells"]["1"]["energy"] += 1
    records.write(path, row)
    with pytest.raises(ValueError):
        _run(job, out)
    path.write_bytes(original)


def test_full_run_and_extension(stored, tmp_path, capsys):
    """Read a complete base run, resume and extend it (REGISTRATION.md, Monte Carlo check)."""
    out = tmp_path / "scores"
    current = copy.deepcopy(stored.provenance)
    current["code"].update(commit="now", digest="f" * 64)
    current["platform"] = "now"
    files = fit_arms._code_files()
    old = files["scripts/score.py"]
    files["scripts/score.py"] = "0" * 64
    try:
        for doubled in (False, True):
            if doubled:
                stored.run("--doubled")
            _register(stored)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(fit_arms, "_code_files", lambda: files)
                patch.setattr(fit_arms, "_provenance", lambda: current)
                if doubled:
                    _completed(stored, out, capsys, "--doubled")
                else:
                    _check_resume(stored, out, capsys, patch, current)
                    interim = records.load(out / "contrasts.json")
                    assert interim["monte_carlo"]["measured"][PRIMARY]["energy"]["reported"] is None
                    rows = [(name, row["energy"]) for t in TREATMENTS
                            for name, row in interim["k0"][t].items()]
                    assert sum(row["verdict_bearing"] for _, row in rows) == 2 * 6 + 5
                    assert not any(row["sentence"] for name, row in rows if name == PRIMARY)
        for name in score.OUTPUTS:
            assert records.load(out / name)["doubled"]
        changes = records.load(out / "provenance.json")["scoring_changes"]
        assert changes == {"scripts/score.py": {"arms": old, "score": "0" * 64}}
        scores = records.load(out / "scores.json")
        assert scores["a1_reproduction"]["published"] == [{"origin_year": 2017}]
        for treatment in TREATMENTS:
            summary = scores["k0"][treatment]["A0M"]
            assert summary["rule_summary"] == {"test_a": {"count": 2}, "test_b": {"count": 2}}
            assert summary["rmse"].keys() == KAPPAS.keys()
            assert set(summary["rmse"]["test_b"]) == {
                "arm", "obr", "statutory_walk", "fixed_month_walk", "fixed_centre"}
            assert summary["concentration"]["minimum"] == stored.draws
            assert summary["coverage_80"]["cpi"]["1"] == 1.0
            for arm in ("A0", "A2", "A2_beta1", "A2_betamean"):
                assert not (out / f"cells/k0/{treatment}/{arm}/2012.json").exists()
            doubled = records.load(out / f"cells/k0d-s12/{treatment}/A2M/2017.json")
            assert doubled["cells"]["1"]["concentration"] == 2 * stored.draws
            assert "uniforms/k0d/2017.npy" in doubled["arrays"]
            combo = records.load(stored.out / f"combos/k0d-s12/{treatment}/A2M/2017.json")
            weights = records.load(out / "beta.json")["k0d-s12"][treatment]["A2M"]["2017"]
            assert weights["cpi"]["sd"] == combo["beta_sd"][0]
            assert doubled["arrays"][f"combos/k0d-s12/{treatment}/A2M/2017.beta.npy"] == combo["beta_sha256"]
            combo = records.load(stored.out / f"combos/k0/{treatment}/A2M/2022.json")
            weights = records.load(out / "beta.json")["k0"][treatment]["A2M"]["2022"]
            for k, variable in enumerate(("cpi", "earnings")):
                factor = np.array(combo["beta_chol"][k])
                np.testing.assert_allclose(weights[variable]["sd"], np.sqrt(np.diag(factor @ factor.T)))
        for arm in ("A0", "A0M"):
            latest = np.load(stored.out / f"forward/{arm}-s14.npy")
            assert records.array_sha256([latest]) in uprating_model.cell_scores.forward
        results = records.load(out / "contrasts.json")
        _check_contrasts(stored, results)
        _check_monte_carlo(results, stored.draws)
    finally:
        if out.exists():
            shutil.rmtree(out)


def measure():
    """Time one synthetic worker with representative pair and density workloads."""
    import resource
    import sys
    import tempfile
    import time
    from contextlib import redirect_stdout
    from io import StringIO
    from pathlib import Path

    from scipy.spatial.distance import cdist
    from scipy.special import logsumexp

    class Workload(_Cells):
        def energy(self, X, y):
            x = X.reshape(-1, len(y))
            # Visit each non-mirror distance once in bounded blocks.
            total = 0.0
            for i in range(0, len(x), 256):
                block = x[i:i + 256]
                total += cdist(block, x[i + len(block):]).sum()
                total += np.triu(cdist(block, block), 1).sum()
            total -= np.linalg.norm(X[0] - X[1], axis=1).sum()
            return float(np.linalg.norm(x - y, axis=1).mean() - total / (len(x) * (len(x) - 2)))

        def log_score(self, means, cov, y, cpi_only=False):
            a, b, c = cov[..., 0, 0], cov[..., 0, 1], cov[..., 1, 1]
            x, z = (means - y).transpose(2, 0, 1)
            determinant = a * c - b**2
            q = (c * x**2 + a * z**2 - 2 * b * x * z) / determinant
            logs = -0.5 * (q + np.log(determinant)) - np.log(2 * np.pi)
            masses = logsumexp(logs, axis=1)
            total = logsumexp(masses)
            return float(np.log(logs.size) - total), float(1 / np.exp(2 * (masses - total)).sum())

    with tempfile.TemporaryDirectory(dir=".") as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        job = synthetic_run.install(patch, root, origins=(2022,), sets=1, draws=2500)
        fits = tuple(f for f in job.fits if (f.cfg, f.arm) == ("k0", "A0M"))
        shifts = tuple(c for c in job.shifts if (c.cfg, c.base) == ("k0", "A0M"))
        patch.setattr(configs, "fits", lambda: fits)
        patch.setattr(configs, "combinations", lambda: shifts)
        patch.setattr(uprating_model, "cell_scores", Workload(), raising=False)
        with redirect_stdout(StringIO()):
            job.run()
        task = _job(job, "k0", "A0M", 2022)
        assert len(task.pending) == 14
        started = time.perf_counter()
        result = score._worker(task)
        elapsed = time.perf_counter() - started
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        dest = root / "sample.json"
        identity = dict(arms_run="b" * 32, arms_code="0" * 64, inputs="1" * 64,
                        calibration="2" * 64, scoring_code="3" * 64)
        records.write(dest, dict(result["k0", "measured", "A0M"], run="a" * 32, identity=identity))
        return elapsed, peak * (1 if sys.platform == "darwin" else 1024), dest.stat().st_size
