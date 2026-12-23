"""Synthetic B1 sampler checks (REGISTRATION.md, Checks before any fit)."""

from concurrent.futures import Future
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import norm

from uprating_model import diagnostics, params, sampler, validation as v

MU = np.array([0.4, 0.1, 0.1, 0.4, 0.4, 0.4, 0.3, 0., 0., 0., 2.8, 2., 4.])
NAMES = tuple("nu_m2" if k == "log_nu_m2" else k for k in params.names("B1"))
PINNED = {"head": "synthetic", "module": "src/triple_lock/__init__.py"}


def _gaussian(theta):
    return -0.5 * np.square((theta - MU) / 0.25).sum(axis=1)


def _b1(draws):
    theta = draws.copy()
    theta[..., 10] = np.exp(theta[..., 10])
    return theta


def _derived(theta):
    """Fourteen synthetic summaries, including both nonlinear quantities."""
    columns = dict(zip(NAMES, theta.T, strict=True))
    columns["nu"] = 2 + columns.pop("nu_m2")
    columns["spectral_radius"] = diagnostics.spectral_radius(theta[:, :4].reshape(-1, 2, 2))
    return columns


def _row(record, name, stat):
    return next(c for c in record["comparisons"] if (c["quantity"], c["statistic"]) == (name, stat))


@pytest.mark.parametrize("sigma,bound", [(5., 0.5), (1., 0.2)])
def test_inclusive_bound_and_ess_veto(sigma, bound):
    def compare(x, short=False):
        return v.comparison("m_e", "p50", x, 0., sigma, 0.10, 0.03, 0.04, short)

    row = compare(-bound)
    assert row["delta"] == -bound and row["bound"] == bound and row["passed"]
    assert not compare(np.nextafter(bound, np.inf))["passed"]
    assert not compare(0., short=True)["passed"]
    assert not v._short({"ess_bulk": 10_000, "ess_tail": 10_000})
    for key in ("ess_bulk", "ess_tail"):
        for low in (9999.99, math.nan):
            assert v._short({"ess_bulk": 10_000, "ess_tail": 10_000, key: low})


def test_single_extension_matches_uninterrupted_gaussian(tmp_path, monkeypatch):
    assert (v.ADAPT, v.KEPT, v.THIN, v.EXTENDED_KEPT) == (20_000, 500_000, 100, 2_000_000)
    for key, n in dict(ADAPT=500, KEPT=500, THIN=5, EXTENDED_KEPT=2000).items():
        monkeypatch.setattr(v, key, n)
    seed = [20261201, 9, 1, 0, 0]
    start, *streams = sampler.fit_streams(seed)
    full = sampler.run(_gaussian, params.prior_draw("B1", start, 4), streams,
                       adapt=500, kept=2000, thin=5)
    extensions = []
    extend = sampler.extend

    def observe(result, extra_kept):
        if result.kept:  # run itself uses extend for the initial block.
            extensions.append((result.kept, extra_kept))
        return extend(result, extra_kept)

    monkeypatch.setattr(sampler, "extend", observe)
    path = tmp_path / "tiny.npy"
    reference = _b1(np.random.default_rng(901).normal(MU, 0.25, (4, 1000, 13)))
    record = v.fit(1, 0, 0, path, logpost=_gaussian, reference=reference)
    assert extensions == [(500, 1500)]
    assert record["extended"] and record["kept"] == 2000 and record["seed"] == seed
    assert record["accept"] == full.accept.tolist()
    np.testing.assert_array_equal(np.load(path), full.draws)
    assert record["draws_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert record["diagnostics"] == diagnostics.diagnostics(_b1(full.draws), NAMES)
    assert not record["passed"] and len(record["comparisons"]) == 39
    assert all(c["ess_short"] and not c["passed"] for c in record["comparisons"])
    json.dumps(record, allow_nan=False)


def _fixed_chains(monkeypatch, draws):
    """Supply known chains to isolate diagnostics, discard and comparison."""
    result = SimpleNamespace(draws=draws, kept=draws.shape[1], thin=1, accept=np.full(4, 0.25))
    monkeypatch.setattr(sampler, "run", lambda *args, **kwargs: result)
    monkeypatch.setattr(v, "MIN_ESS", 1)


def test_discard_for_quantiles_and_sd_but_not_mcse(tmp_path, monkeypatch):
    rng = np.random.default_rng(732)
    draws, ref = rng.normal(MU, 0.25, (2, 4, 2500, 13))
    for array, shift in ((draws, 3.), (ref, -3.)):
        array[..., :4] = 0.0
        array[..., 0] = rng.uniform(0.1, 0.6, (4, 2500))
        array[:, ::5, 0] += 1.0
        array[:, 0, 0] = 0.98
        array[:, ::5, 10] += shift
        array[..., 1:4] = rng.normal(0., 0.01, (4, 2500, 3))
        array[:, 0, 1:4] = 0.0
    _fixed_chains(monkeypatch, draws)
    new, ref = _b1(draws), _b1(ref)
    record = v.fit(1, 0, 0, tmp_path / "chains.npy", logpost=_gaussian, reference=ref)
    assert not record["extended"]
    assert (record["draws_retained"], record["draws_discarded"]) == (8000, 2000)
    stable = np.arange(2500) % 5 != 0
    new_diag = diagnostics.diagnostics(new, NAMES)["nu_m2"]
    ref_diag = diagnostics.diagnostics(ref, NAMES)["nu_m2"]
    assert record["diagnostics"]["nu_m2"] == new_diag
    for stat, p in (("p5", 0.05), ("p50", 0.5), ("p95", 0.95)):
        c = _row(record, "nu_m2", stat)
        key = "ess_bulk" if p == 0.5 else "ess_tail"
        assert c["numpy"] == np.quantile(new[:, stable, 10], p)
        assert c["target"] == np.quantile(ref[:, stable, 10], p)
        assert c["sigma"] == pytest.approx(ref[:, stable, 10].std(ddof=1))
        assert c["numpy"] == pytest.approx(np.exp(MU[10] + 0.25 * norm.ppf(p)), rel=0.03)
        assert c["mcse_new"] == diagnostics.quantile_mcse(new[..., 10], p, ess=new_diag[key])
        assert c["mcse_ref"] == diagnostics.quantile_mcse(ref[..., 10], p, ess=ref_diag[key])
        assert c["tolerance"] == (0.10 if p == 0.5 else 0.20)


@pytest.mark.parametrize("final_tail", [9999., 10_000.])
def test_refit_checks_tail_ess_for_derived_medians(triple_lock, tmp_path, monkeypatch, final_tail):
    """Use the pinned transformations on synthetic chains, with one short tail."""
    from triple_lock import b1_bayes as B

    draws = np.random.default_rng(84).normal(MU, 0.25, (4, 500, 13))
    stable, _ = diagnostics.retained(_b1(draws), "B1")
    medians = {name: s["p50"] for name, s in B.posterior_summary(stable).items()}
    reference = {"posterior_median": medians, "worst": {"ess_bulk": 400}}
    result = SimpleNamespace(draws=draws[:, :125], kept=125, thin=1, accept=np.full(4, 0.25))
    lengths = []

    def extend(fit, extra):
        assert fit is result and extra == 375
        fit.kept += extra
        fit.draws = draws

    def diagnose(values, names):
        lengths.append(values.shape[1])
        rho = np.tanh(result.draws[..., 6] + result.draws[..., 7])
        np.testing.assert_array_equal(values[..., names.index("rho_O")], rho)
        stats = {k: dict(rhat=1., ess_bulk=12_000., ess_tail=10_000.) for k in names}
        stats["rho_O"]["ess_tail"] = 9999. if len(lengths) == 1 else final_tail
        return stats

    monkeypatch.setattr(v, "EXTENDED_KEPT", 500)
    monkeypatch.setattr(sampler, "run", lambda *args, **kwargs: result)
    monkeypatch.setattr(sampler, "extend", extend)
    monkeypatch.setattr(diagnostics, "diagnostics", diagnose)
    record = v.fit(3, 2014, 1, tmp_path / "refit.npy", logpost=_gaussian,
                   reference=reference, derived=B.derived)
    assert lengths == [125, 500] and record["initial_ess_short"] == ["rho_O"]
    assert record["passed"] == (final_tail >= 10_000)
    for c in record["comparisons"]:
        assert c["statistic"] == "p50" and c["delta"] == 0
        assert c["ess_short"] == (c["quantity"] == "rho_O" and final_tail < 10_000)
        assert c["passed"] != c["ess_short"]


def _fake_targets(directory, draws):
    """Construct the three reference formats entirely from synthetic draws."""
    theta = _b1(draws)
    path = directory / "posterior.npy"
    np.save(path, np.tile(theta, (1, 10, 1)))
    manifest = {"parameters": NAMES, "posterior_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (directory / "fit.json").write_text(json.dumps(manifest))
    stable, _ = diagnostics.retained(theta, "B1")
    posterior = {
        k: dict(p5=np.quantile(x, 0.05), p50=np.median(x), p95=np.quantile(x, 0.95), sd=2.)
        for k, x in _derived(stable).items()
    }
    s12 = {"posterior": posterior, "worst": {"ess_bulk": 400, "ess_tail": 100}}
    (directory / "sensitivity.json").write_text(json.dumps({"runs": {"S12": s12}}))
    fits, rows = {}, []
    for i, year in enumerate(range(2010, 2023)):
        label = f"spring-{12 - i}"
        fits[label] = {"posterior_median": {k: v["p50"] for k, v in posterior.items()},
                       "worst": {"ess_bulk": 900 + i}}
        rows.append({"origin_year": year, "origin": label})
    record = {"hold_outs": {"chronological": {"fits": fits, "rows": rows[::-1] + rows}}}
    (directory / "backtest.json").write_text(json.dumps(record))


@pytest.fixture
def runner(tmp_path, monkeypatch):
    """Exercise the CLI serially with synthetic targets and no external imports."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import validate_sampler as script

    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        assert os.environ[key] == "1"
    draws = np.random.default_rng(76).normal(MU, 0.25, (4, 250, 13))
    _fixed_chains(monkeypatch, draws)
    _fake_targets(tmp_path, draws)
    pools, jobs = [], []

    def fit(check, origin, attempt, path):
        jobs.append((check, origin, attempt))
        reference = v._reference(tmp_path, check, origin)
        return v.fit(check, origin, attempt, path, logpost=_gaussian, reference=reference,
                     derived=None if check == 1 else _derived)

    def submit(function, *args):
        future = Future()
        future.set_result(function(*args))
        return future

    def executor(max_workers, initializer, initargs):
        assert initializer is script.env.check_worker
        initializer(*initargs)
        pools.append(max_workers)
        return nullcontext(SimpleNamespace(submit=submit))

    monkeypatch.setattr(v, "fit_registered", fit)
    monkeypatch.setattr(script, "ProcessPoolExecutor", executor)
    monkeypatch.setattr(script, "OUT", tmp_path / "validation.json")
    monkeypatch.setattr(script.env, "check_triple_lock", lambda: dict(PINNED, file=str(tmp_path)))
    return script, tmp_path / "fits", draws, pools, jobs


def test_runner_counts_derived_scales_worker_cap_and_resume(runner, capsys):
    script, out, draws, pools, jobs = runner
    args = ["--out", str(out), "--workers", "19"]
    assert script.main(args) == 0
    assert pools == [4] and len(jobs) == 15
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 16 and lines[-1] == f"wrote {script.OUT}"
    first = script.OUT.read_bytes()
    assert str(out.parent).encode() not in first
    summary = json.loads(first)
    assert summary["provenance"]["triple_lock"] == {"head": "synthetic", "module": PINNED["module"]}
    assert summary["complete"] and summary["passed"] and summary["n_comparisons"] == 263
    assert [c["n_comparisons"] for c in summary["checks"].values()] == [39, 42, 182]
    assert sum(len(r["comparisons"]) for r in summary["fits"]) == 263
    _, s12, *refits = summary["fits"]
    theta = _b1(draws)
    nu = 2 + theta[..., 10]
    x, _ = diagnostics.retained(theta, "B1")
    stable = 2 + x[:, 10]
    diag = diagnostics.diagnostics(nu[..., None], ["nu"])["nu"]
    assert s12["diagnostics"]["nu"] == diag
    for stat, p in (("p5", 0.05), ("p50", 0.5), ("p95", 0.95)):
        c = _row(s12, "nu", stat)
        assert c["sigma"] == 2. and c["numpy"] == np.quantile(stable, p)
        assert c["mcse_ref"] == (1.253 * 2 / 20 if p == 0.5 else 2.113 * 2 / 10)
        ess = diag["ess_bulk" if p == 0.5 else "ess_tail"]
        assert c["mcse_new"] == diagnostics.quantile_mcse(nu, p, ess=ess)
    for i, fit in enumerate(refits):
        assert fit["seed"] == [20261201, 9, 3, 2010 + i, 0]
        c = _row(fit, "nu", "p50")
        assert c["tolerance"] == 0.15 and c["sigma"] == stable.std(ddof=1)
        assert c["mcse_ref"] == 1.253 * c["sigma"] / math.sqrt(900 + i)

    assert script.main(args) == 0
    assert pools == [4] and len(jobs) == 15 and script.OUT.read_bytes() == first
    # Same commit and tree status, different code, inputs or pinned module: nothing is reused.
    changes = [("code_digest", lambda root: "0" * 64), ("inputs_digest", lambda root: "0" * 64),
               ("check_triple_lock", lambda: dict(PINNED, module="elsewhere/triple_lock/__init__.py"))]
    for name, value in changes:
        with pytest.MonkeyPatch.context() as m:
            m.setattr(script.env, name, value)
            with pytest.raises(ValueError, match="provenance changed"):
                script.main(args)
    assert pools == [4] and len(jobs) == 15
    # Checkpoints never go where the record's digests or tree status look.
    with pytest.raises(ValueError, match="outside data/"):
        script.main(["--out", str(script.ROOT / "data" / "fits")])
    assert not (script.ROOT / "data" / "fits").exists()
    # Losing the completion marker leaves exactly one job to repeat.
    (out / "3-2016-a0.json").unlink()
    assert script.main(args) == 0
    assert pools == [4, 1] and len(jobs) == 16 and jobs[-1] == (3, 2016, 0)
    assert script.OUT.read_bytes() == first
    # A commit that changes no fitting code or input resumes without refitting.
    provenance = script._provenance
    with pytest.MonkeyPatch.context() as m:
        m.setattr(script, "_provenance",
                  lambda: {**provenance(), "code": {**provenance()["code"], "commit": "f" * 40}})
        assert script.main(args) == 0
    assert len(jobs) == 16
    assert json.loads(script.OUT.read_text())["provenance"]["code"]["commit"] == "f" * 40
    first = script.OUT.read_bytes()
    # A subset in another directory reports locally and leaves the record alone.
    other = out.parent / "other"
    assert script.main(["--out", str(other), "--checks", "1"]) == 0
    assert script.OUT.read_bytes() == first
    assert not json.loads((other / "summary.json").read_text())["complete"]
    assert json.loads((other / "summary.json").read_text())["checks"]["3"]["attempts"] == []


def test_failed_check_rerun_preserves_both_attempts(runner, monkeypatch):
    script, out, _, pools, jobs = runner
    args = ["--out", str(out), "--checks", "3", "--workers", "2"]
    rerun = args + ["--attempt", "1"]
    with pytest.raises(SystemExit):
        script.main(rerun)
    monkeypatch.setattr(v, "MIN_ESS", 10_000)
    monkeypatch.setattr(sampler, "extend", lambda result, extra: result)
    assert script.main(args) == 1
    monkeypatch.setattr(v, "MIN_ESS", 1)
    assert script.main(rerun) == 0
    # One check alone is not the registered record.
    assert not script.OUT.exists()
    summary = json.loads((out / "summary.json").read_text())
    assert not summary["complete"] and not summary["passed"]
    assert summary["checks"]["3"]["passed"] and pools == [2, 2]
    attempts = summary["checks"]["3"]["attempts"]
    assert [(a["attempt"], a["complete"], a["passed"]) for a in attempts] == [(0, True, False), (1, True, True)]
    assert len(summary["fits"]) == len(jobs) == 26
    for fit in summary["fits"]:
        assert fit["passed"] == bool(fit["attempt"])
        assert fit["seed"][-1] == fit["attempt"]
    (out / "3-2016-a0.json").unlink()
    with pytest.raises(ValueError, match="attempt 0"):
        script.main(rerun)


def test_record_keeps_every_attempt(runner, monkeypatch):
    """The record reports both runs (REGISTRATION.md, On failure)."""
    script, out, _, _, jobs = runner
    args = ["--out", str(out), "--workers", "2"]
    monkeypatch.setattr(v, "MIN_ESS", 10_000)
    monkeypatch.setattr(sampler, "extend", lambda result, extra: result)
    assert script.main(args) == 1
    first = script.OUT.read_bytes()
    report = json.loads(first)
    assert report["complete"] and not report["checks"]["3"]["passed"]
    monkeypatch.setattr(v, "MIN_ESS", 1)
    fit = v.fit_registered

    def interrupted(check, origin, attempt, path):
        if len(jobs) == 16:
            raise KeyboardInterrupt
        return fit(check, origin, attempt, path)

    monkeypatch.setattr(v, "fit_registered", interrupted)
    with pytest.raises(KeyboardInterrupt):
        script.main([*args, "--checks", "3", "--attempt", "1"])
    # A default run after an interrupted retry reports it locally, not as the record.
    script.main(args)
    assert script.OUT.read_bytes() == first
    local = json.loads((out / "summary.json").read_text())
    assert [(a["attempt"], a["complete"]) for a in local["checks"]["3"]["attempts"]] == [(0, True), (1, False)]
    monkeypatch.setattr(v, "fit_registered", fit)
    assert script.main([*args, "--checks", "3", "--attempt", "1"]) == 0
    both = script.OUT.read_bytes()
    assert [a["attempt"] for a in json.loads(both)["checks"]["3"]["attempts"]] == [0, 1]
    # A fresh directory with the same code cannot replace that record with attempt 0 alone.
    monkeypatch.setattr(v, "MIN_ESS", 10_000)
    again = ["--out", str(out.parent / "again"), "--workers", "2"]
    with pytest.raises(ValueError, match="another checkpoint directory"):
        script.main(again)
    assert script.OUT.read_bytes() == both
    # Nor can that directory's own retry of another check, with as many attempts in all.
    with pytest.raises(ValueError, match="another checkpoint directory"):
        script.main([*again, "--checks", "1", "--attempt", "1"])
    assert script.OUT.read_bytes() == both
