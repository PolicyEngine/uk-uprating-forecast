"""Synthetic, unregistered runner checks (REGISTRATION.md, Forecast draws and Outputs)."""

import ast
import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import uprating_model
from scripts import fit_arms as runner
from tests.model import synthetic_run
from uprating_model import (
    arms, combos, configs, diagnostics, env, generator, inputs, params, records, runs, sbc, seeds,
)
from uprating_model.inference import CELLS

_fit = arms.fit
_check_worker = env.check_worker
_crn = generator.crn
_CODES = {"A0": 0, "A0M": 1, "A1": 2, "A1prime": 3, "S5": 4}


def _worker(root, code, data):
    """Keep the worker code check and substitute only the input digest (REGISTRATION.md, Outputs)."""
    with patch.object(env, "inputs_digest", return_value="synthetic"):
        _check_worker(root, code, data)


def _short_fit(model, data, seed, **kwargs):
    """Use real short chains with controlled gate decisions (REGISTRATION.md, Fitting)."""
    assert seed[0] == 95 and data["synthetic"]
    assert kwargs["adapt"] == 10 and kwargs["thin"] == 1
    rerun = model == "A0" and seed[1] == 2010 and kwargs["kept"] == 8
    passed = seed[1] != 2011
    with patch.object(diagnostics, "convergence_gate", side_effect=[passed and not rerun, passed]):
        return _fit(model, data, seed, **kwargs)


def _fixture_fit(model, data, seed, **kwargs):
    """Keep scheduling tests cheap while exercising the real rerun loop (Fitting)."""
    def run(logpost, starts, chains, *, adapt, kept, thin):
        draws = np.repeat(starts[:, None], kept // thin, axis=1)
        return SimpleNamespace(draws=draws, kept=kept, accept=np.full(4, .25))

    def diag(draws, names):
        return {name: dict(rhat=1., ess_bulk=2000, ess_tail=1500) for name in names}

    with patch.object(arms.sampler, "run", run), patch.object(diagnostics, "diagnostics", diag):
        return _short_fit(model, data, seed, **kwargs)


def _data(fit, origin):
    """Construct all histories without loaders (REGISTRATION.md, Models)."""
    rng = np.random.default_rng([94, origin])
    theta = params.prior_draw("A0M", rng, 1)[0]
    data = sbc.simulate("A0M", theta, origin + fit.forward, [2., 4.], rng)
    data.update(synthetic=True, origin=origin, sources={"input_sha256": {"fake.csv": "example"}})
    if fit.forward:
        data["z_o"] = None
    if fit.model == "S5":
        data.update(zS=rng.normal(size=len(data["z"])), zS_o=3.5)
    if fit.model == "B1":
        a = rng.normal(size=data["s"].shape)
        data.update(a=a[1:], a_lag=a[:-1], w_f=np.ones(len(a) - 1), w_o=np.ones(len(a) - 1),
                    s_lag=data["s"][:-1], s=data["s"][1:])
    return data


def _streams(origin, k):
    """Replace the generator's internal root as well (REGISTRATION.md, Software and seeds)."""
    root = seeds.forecast_paths(origin, k)
    assert root[0] == 96
    return tuple(np.random.default_rng(s) for s in np.random.SeedSequence(root).spawn(4))


def _interfaces(log):
    """Fake the forecast and combination interfaces (REGISTRATION.md, A2, A2M)."""
    obr = np.arange(104, dtype=np.float64).reshape(52, 2) / 10
    masks = synthetic_run._masks()

    def signal(name, variant=None):
        return np.where(masks[name, variant], obr, np.nan)

    def outturns(vintage, treatment):
        assert vintage == "as_published"
        return np.full((52, 2), 1. if treatment == "measured" else 2.)

    def learn(base, p, data, earlier, mu, var_mu, y, f, *, b_mu=0.5, independent=False):
        log.learn.append((base, data["origin"], earlier, mu, var_mu, p))
        used = [CELLS[earlier & np.isfinite(f[:, j])].tolist() for j in range(2)]
        return np.full((2, 4), b_mu), np.stack([np.eye(4)] * 2), used

    def truncated(mean, chol, z, seed):
        assert seed[0] == 96
        log.truncated.append(seed)
        return combos.truncated(mean, chol, z, seed)

    def shift(pairs, mu_o, f_o, mean, chol, Z_beta, *, kind="draw", weights=None):
        assert (weights is not None) == (kind == "truncated")
        log.shift.append((kind, Z_beta))
        return combos.shift(pairs, mu_o, f_o, mean, chol, Z_beta, kind=kind, weights=weights)

    def forward(base, p_all, data, pairs, Z_beta, mu, var_mu, y, f, f_forward, mapping):
        r = len(p_all["nu"])
        assert data["origin"] == 2026 and data["years"][-1] == 2026
        assert pairs.shape == (r, 2, 20, 12, 2) and Z_beta.shape == (r, 20, 2, 4)
        assert mu.shape == var_mu.shape == y.shape == f.shape == (52, 2)
        assert f_forward.shape == (4, 2)
        if base == "A0":
            assert np.isnan(y[CELLS[:, 0] == 2011]).all()
        log.forward[base, mapping] = Z_beta
        return pairs[:, :, :, :4].copy(), np.ones((2, 4)), np.zeros((2, 4, 4))

    return (SimpleNamespace(y_matrix=outturns, learn=learn, shift=shift, forward=forward,
                            truncated=truncated),
            SimpleNamespace(obr_matrix=lambda: obr, signal_matrix=signal,
                            obr_forward=lambda: np.ones((4, 2))))


@pytest.fixture
def job(tmp_path, monkeypatch):
    """Create a small complete schedule on independent roots (REGISTRATION.md, Software and seeds)."""
    fits = (
        configs.Fit("k0", "A0", "A0", (2010, 2011, 2013)),
        configs.Fit("k0", "A0M", "A0M", (2010,)),
        configs.Fit("k0", "A1prime", "B1", (2010,)),
        configs.Fit("k0", "S5", "S5", (2010,)),
        configs.Fit("k1", "A0M", "A0M", (2010,), k=1),
        configs.Fit("k0-s23", "A0", "A0", (2010,), s=23, nu_fixed=30),
        configs.Fit("fwd", "A0", "A0", (2026,)),
    )
    shifts = (
        configs.Combo("k0", "A0", "measured", "A2"),
        configs.Combo("k0", "A0M", "suspended", "A2M"),
        configs.Combo("k0", "A0M", "suspended", "A2M_beta1", kind="one"),
        configs.Combo("k0", "A0M", "suspended", "A2M_betamean", kind="mean"),
        configs.Combo("k1", "A0M", "measured", "A2M", base_cfg="k1"),
        configs.Combo("k0-s12", "A0", "measured", "A2", kind="truncated"),
        configs.Combo("k0-s18", "A0M", "measured", "S3", source="S3", variant="wedge_2011"),
        configs.Combo("k0-s23", "A0", "measured", "A2", base_cfg="k0-s23"),
    )
    monkeypatch.setattr(configs, "fits", lambda: fits)
    monkeypatch.setattr(configs, "combinations", lambda: shifts)
    monkeypatch.setattr(configs, "data", _data)
    monkeypatch.setattr(seeds, "arm_fit", lambda o, arm, k=0, s=None: [95, o, _CODES[arm], k, s or 0])
    monkeypatch.setattr(seeds, "forecast_paths", lambda o, k=0: [96, o, k])
    monkeypatch.setattr(seeds, "all_registered", lambda: [[95, 0], [96, 0]])
    monkeypatch.setattr(generator, "_streams", _streams)
    monkeypatch.setattr(arms, "fit", _fixture_fit)
    monkeypatch.setattr(arms, "ADAPT", 10)
    monkeypatch.setattr(arms, "KEPT", 8)
    monkeypatch.setattr(arms, "THIN", 1)
    monkeypatch.setattr(runner, "N_DRAWS", 6)
    monkeypatch.setattr(env, "check_worker", _worker)
    provenance = {
        "code": {"digest": env.code_digest(runner.ROOT)},
        "inputs": {"digest": "synthetic", "signal_family_sha256": "family",
                   "signals": {f: "signal" for files in runner.SIGNAL_FILES.values() for f in files},
                   "obr_forecast_errors_sha256": "spring", "obr_central_forecast_sha256": "autumn"},
    }
    monkeypatch.setattr(runner, "_provenance", lambda: provenance)
    monkeypatch.setattr(runs, "uuid", SimpleNamespace(uuid4=lambda: SimpleNamespace(hex="same")))
    log = SimpleNamespace(learn=[], shift=[], forward={}, truncated=[], streams=[])
    combos, forecasts = _interfaces(log)
    monkeypatch.setattr(uprating_model, "combos", combos, raising=False)
    monkeypatch.setattr(uprating_model, "forecasts", forecasts, raising=False)

    def pool(max_workers, mp_context, initializer, initargs):
        assert max_workers == 2 and mp_context.get_start_method() == "spawn"
        assert initializer is env.check_worker
        return ThreadPoolExecutor(max_workers=1)

    def crn(origin, k, n_draws):
        u, z, beta, other = _crn(origin, k, n_draws)
        log.streams.append((origin, k, u, z, beta))
        return u, z, beta, other

    monkeypatch.setattr(runner, "ProcessPoolExecutor", pool)
    monkeypatch.setattr(generator, "crn", crn)
    directory, out = tmp_path / "external", tmp_path / "out"
    path = directory / "forward-A0M.npy"
    draws = params.prior_draw("A0M", np.random.default_rng(97), 8).reshape(4, 2, 17)
    draws[0, 0, :4] = [1., 0., 0., 1.]
    digest = records.write_array(path, draws)
    diag = {name: dict(rhat=1., ess_bulk=2000, ess_tail=1500) for name in params.names("A0M")}
    runs.write(path.with_suffix(".json"), dict(
        passed=True, usable=True, draws_sha256=digest, seed=seeds.arm_fit(2026, "A0M", 0),
        chains=4, kept=80, thin=40, retained=7, parameters=params.names("A0M"),
        diagnostics=diag, accept=[.25] * 4,
        provenance={"code": {"commit": "earlier"}}, run="original"))
    monkeypatch.setattr(runner, "FORWARD_SHA256", digest)
    monkeypatch.setattr(runner, "FORWARD_RECORD_SHA256", records.sha256(path.with_suffix(".json")))
    args = ["--workers", "2", "--a0m-forward", str(directory), "--out", str(out)]
    yield SimpleNamespace(out=out, external=path, args=args, log=log, provenance=provenance,
                          combos=combos, forecasts=forecasts)
    shutil.rmtree(tmp_path)


def _verify(out):
    """Check file bytes separately from the canonical seals (REGISTRATION.md, Outputs)."""
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*")
                   if p.is_file() and p.name not in (".lock", "manifest.sha256"))
    text = "".join(f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  ./{name}\n"
                   for name in files)
    assert (out / "manifest.sha256").read_text() == text
    summary = records.load(out / "arms.json")
    assert summary["records"] == {name: records.load(out / name)["sha256"] for name in files
                                  if name.endswith(".json") and name not in ("arms.json", "RUN.json")}
    return summary


def test_five_phases_spawn(job, monkeypatch):
    """Use two real spawn workers and exercise the full interface (REGISTRATION.md, Outputs)."""
    monkeypatch.setattr(runner, "ProcessPoolExecutor", ProcessPoolExecutor)
    monkeypatch.setattr(arms, "fit", _short_fit)
    assert runner.main(job.args) == 0
    out = job.out
    summary = _verify(out)
    assert summary["complete"] and summary["failed_fits"] == ["fits/k0/A0/2011"]
    assert summary["counts"] == {"fits": 10, "paths": 7, "combos": 10, "forward": 6, "uniforms": 4}
    assert summary["not_tested"] == configs.NOT_TESTED
    imported = records.load(out / "fits/fwd/A0M/2026.json")
    assert imported["original_provenance"] == {"code": {"commit": "earlier"}}
    assert imported["original_run"] == "original" and imported["run"] == "same"
    assert {key: imported[key] for key in ("cfg", "arm", "origin", "model", "vintage", "start",
                                           "priors", "nu_fixed")} == dict(
        cfg="fwd", arm="A0M", origin=2026, model="A0M", vintage="as_published", start=1993,
        priors=None, nu_fixed=None)
    assert imported["input_sha256"] == {"fake.csv": "example", "forward-A0M.npy": runner.FORWARD_SHA256}
    assert (out / "fits/fwd/A0M/2026.npy").read_bytes() == job.external.read_bytes()
    assert not (out / "paths/k0/A0/2011.json").exists()
    assert not (out / "combos/k0/measured/A2/2011.npy").exists()
    assert records.load(out / "fits/k0/A0/2011.json")["passed"] is False
    earlier, mu, var_mu, p = next(row[2:] for row in job.log.learn
                                if row[:2] == ("A0", 2013))
    np.testing.assert_array_equal(CELLS[earlier], [[2010, 1], [2010, 2]])
    record = records.load(out / "combos/k0/measured/A2/2013.json")
    assert record["used"] == [[[2010, 1], [2010, 2]]] * 2
    assert not {"r", "y", "C", "mu", "var_mu"}.intersection(record)
    here = CELLS[:, 0] == 2013
    pairs = np.load(out / "paths/k0/A0/2013.pairs.npy")
    means = np.load(out / "paths/k0/A0/2013.means.npy")
    assert pairs.shape == (6, 2, 4, 2) and means.shape == (6, 4, 2)
    np.testing.assert_array_equal(mu[here], pairs.mean(axis=(0, 1)))
    np.testing.assert_array_equal(var_mu[here], means.var(axis=0))
    rows = diagnostics.retained(np.load(out / "fits/k0/A0/2013.npy"), "A0")[0]
    assert record["R"] == len(rows)
    np.testing.assert_array_equal(p["Phi"], rows[diagnostics.pick(len(rows), 6), :4].reshape(-1, 2, 2))
    assert np.all(job.log.learn[-1][-1]["nu"] == 30)
    b1 = np.load(out / "paths/k0/A1prime/2010.means.npy")
    np.testing.assert_array_equal(b1, np.broadcast_to(job.forecasts.obr_matrix()[:4], b1.shape))
    common = [s[2:] for s in job.log.streams if s[:2] == (2010, 0)]
    assert len(common) == 4  # Once for paths, then once per base configuration with shifts.
    for streams in common:
        for actual, expected in zip(streams, _crn(2010, 0, 6)[:3], strict=True):
            np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(job.log.shift[0][1], common[0][2])
    np.testing.assert_array_equal(job.log.shift[-2][1], _crn(2010, 1, 6)[2])
    for arm, weight in (("A2M_beta1", 1.), ("A2M_betamean", 0.5)):
        row = records.load(out / f"combos/k0/suspended/{arm}/2010.json")
        np.testing.assert_array_equal(row["beta_mean"], np.full((2, 4), weight))
        np.testing.assert_array_equal(row["beta_chol"], np.zeros((2, 4, 4)))
    assert job.log.truncated == [[96, 2010, 0], [96, 2013, 0]]
    truncated = out / "combos/k0-s12/measured/A2/2010.json"
    record = records.load(truncated)
    assert (record["cfg"], record["base_cfg"]) == ("k0-s12", "k0")
    weights = np.load(truncated.with_suffix(".beta.npy"))
    assert record["beta_sha256"] == records.sha256(truncated.with_suffix(".beta.npy"))
    assert weights.shape == (6, 2, 4) and record["method"] == ["rejection"] * 2
    np.testing.assert_array_equal(record["beta_mean"], weights.mean(axis=0))
    np.testing.assert_array_equal(record["beta_sd"], weights.std(axis=0))
    assert all(x > 1e-4 for x in record["acceptance"])
    expected, _ = combos.truncated(np.array(record["proposal_mean"]), np.array(record["proposal_chol"]),
                                   common[0][2], [96, 2010, 0])
    np.testing.assert_array_equal(weights, expected)
    signal = np.load(out / "combos/k0-s18/measured/S3/2010.npy")
    np.testing.assert_array_equal(signal[..., 1], np.load(out / "paths/k0/A0M/2010.pairs.npy")[..., 1])
    for base in ("A0", "A0M"):
        record = records.load(out / f"forward/{base}.json")
        r = record["R"]
        assert np.load(out / f"forward/{base}.npy").shape == (r, 2, 20, 12, 2)
        for mapping in ("primary", "by_target_year"):
            assert np.load(out / f"forward/{base}-{mapping}.npy").shape == (r, 2, 20, 4, 2)
        assert job.log.forward[base, "primary"] is job.log.forward[base, "by_target_year"]
    assert r == 7


def test_resume_and_completion_order(job, monkeypatch):
    """A new completion order must reproduce every published byte (REGISTRATION.md, Outputs)."""
    other = job.out.with_name("other")
    runner.main(job.args)
    # The fixture pool has a single worker, so reversing submissions reverses completion.
    jobs = runner._fit_jobs
    monkeypatch.setattr(runner, "_fit_jobs", lambda *args: reversed(list(jobs(*args))))
    runner.main([*job.args[:-1], str(other)])
    manifest = (job.out / "manifest.sha256").read_bytes()
    assert manifest == (other / "manifest.sha256").read_bytes()

    def unexpected(*args, **kwargs):
        pytest.fail("recomputed a sealed result")

    for module, functions in ((runner, ("_fits", "_paths", "_combinations", "_forward", "_forward_fit")),
                              (runner._Store, ("array", "finish")),
                              (configs, ("data",)), (generator, ("crn", "paths", "forward")),
                              (job.combos, ("learn", "shift", "forward", "y_matrix")),
                              (records, ("write_array", "write_sealed", "write_text"))):
        for function in functions:
            monkeypatch.setattr(module, function, unexpected)
    checked = []
    sha256 = records.sha256

    def track(path):
        if path.suffix == ".npy":
            checked.append(path)
        return sha256(path)

    monkeypatch.setattr(records, "sha256", track)
    assert runner.main(["--out", str(job.out)]) == 0
    assert sorted(checked) == sorted(list(job.out.rglob("*.npy")) * 2)
    assert manifest == (job.out / "manifest.sha256").read_bytes()
    for name in ("fits/k0/A0/2011.npy", "paths/k0/A0/2010.pairs.npy", "paths/k0/A0/2010.means.npy",
                 "combos/k0/measured/A2/2010.npy", "forward/A0M.npy", "forward/A0-primary.npy",
                 "fits/fwd/A0M/2026.npy", "uniforms/k0/2010.npy",
                 "combos/k0-s12/measured/A2/2010.beta.npy", "paths/k0/A0/2010.json", "arms.json"):
        path = job.out / name
        before = path.read_bytes()
        if name.endswith(".json"):
            path.write_text(json.dumps({**json.loads(before), "run": "tampered"}))
        else:
            path.write_bytes(before + b"changed")
        with pytest.raises(ValueError, match="checksum"):
            runner.main(job.args)
        path.write_bytes(before)
    for key in ("code", "inputs"):
        with monkeypatch.context() as m:
            m.setitem(job.provenance[key], "digest", "changed")
            with pytest.raises(ValueError, match="provenance changed"):
                runner.main(job.args)


@pytest.mark.parametrize("first,second", [("core", "sensitivities"), ("sensitivities", "core")])
def test_stages_and_doubling(job, first, second):
    """Keep ordinary fits and paths intact during doubling (REGISTRATION.md, Monte Carlo check)."""
    runner.main([*job.args, "--stage", first])
    assert not _verify(job.out)["complete"]
    assert (job.out / "forward/A0.npy").exists() == (first == "core")
    assert (job.out / "combos/k0-s12/measured/A2/2010.json").exists() == (first == "sensitivities")
    runner.main([*job.args, "--stage", second])
    summary = _verify(job.out)
    assert summary["complete"]
    runner.main(["--out", str(job.out), "--workers", "2", "--doubled"])
    doubled = _verify(job.out)
    assert summary["records"].items() <= doubled["records"].items()
    for origin, expected in [(2010, 64), (2013, 16)]:
        fit = records.load(job.out / f"fits/k0d/A0/{origin}.json")
        assert fit["kept"] == expected and fit["seed"] == seeds.arm_fit(origin, "A0")
        path = job.out / f"paths/k0d/A0/{origin}.pairs.npy"
        assert np.load(path).shape == (12, 2, 4, 2)
        assert np.load(job.out / f"combos/k0d/measured/A2/{origin}.npy").shape == (12, 2, 4, 2)
    for arm in ("A0M", "S5", "A1prime"):
        assert (job.out / f"fits/k0d/{arm}/2010.json").exists()
    assert (job.out / "fits/k1d/A0M/2010.json").exists()
    assert not (job.out / "fits/k0-s23d").exists()
    row = records.load(job.out / "combos/k0d-s12/measured/A2/2013.json")
    assert (row["base_cfg"], row["pick"], row["kind"]) == ("k0d", 12, "truncated")
    # The doubled draws extend the base set's own redraw streams.
    assert job.log.truncated == [[96, 2010, 0], [96, 2013, 0]] * 2
    assert np.load(job.out / "combos/k0d-s12/measured/A2/2013.beta.npy").shape == (12, 2, 4)
    assert not (job.out / "fits/k0d/A0/2011.json").exists()
    assert not (job.out / "paths/k0d/A0/2011.json").exists()
    assert not (job.out / "combos/k0d/measured/A2/2011.npy").exists()
    earlier, mu, _, _ = next(row[2:] for row in reversed(job.log.learn) if row[:2] == ("A0", 2013))
    np.testing.assert_array_equal(CELLS[earlier], [[2010, 1], [2010, 2]])
    pairs = np.load(job.out / "paths/k0d/A0/2010.pairs.npy")
    np.testing.assert_array_equal(mu[:4], pairs.mean(axis=(0, 1)))
    np.testing.assert_array_equal(np.load(job.out / "uniforms/k0d/2010.npy")[:6],
                                  np.load(job.out / "uniforms/k0/2010.npy"))
    for o, k, u, z, beta in job.log.streams:
        if len(u) == 12:
            for array, prefix in zip((u, z, beta), _crn(o, k, 6)[:3], strict=True):
                np.testing.assert_array_equal(array[:6], prefix)


def test_resume_partial_forward(job, monkeypatch):
    """Keep the first mapping after an interruption (REGISTRATION.md, Forward distributions)."""
    write = records.write_sealed

    def interrupt(path, row):
        if path.name == "A0-by_target_year.json":
            raise InterruptedError
        return write(path, row)

    with monkeypatch.context() as m:
        m.setattr(records, "write_sealed", interrupt)
        with pytest.raises(InterruptedError):
            runner.main(job.args)
    assert (job.out / "forward/A0-primary.json").exists()
    job.log.forward.clear()
    runner.main(job.args)
    assert ("A0", "primary") not in job.log.forward
    assert _verify(job.out)["complete"]


def test_refuse_symlinked_checkpoints(job):
    """Check marker, lock and nested output paths before use (REGISTRATION.md, On failure)."""
    job.out.mkdir()
    for name in (".lock", "RUN.json"):
        path = job.out / name
        path.symlink_to(job.out / "missing")
        with pytest.raises(ValueError, match="outside"):
            runner.main(job.args)
        path.unlink()
    runs.claim(job.out, "arms", job.provenance, runner.ROOT)
    for name in ("fits", "paths/k0/A0/2010.means.npy", "manifest.sha256"):
        path = job.out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(job.out.parent / "missing")
        with pytest.raises(ValueError, match="outside"):
            runner.main(job.args)
        path.unlink()
    assert not (job.out.parent / "missing").exists()


def test_forward_record_bytes(job):
    """Even a whitespace change breaks the imported pin (REGISTRATION.md, Outputs)."""
    path = job.external.with_suffix(".json")
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="forward record SHA-256"):
        runner._forward_fit(path.parent)


def test_forward_arm_label_is_public(job, monkeypatch):
    """The runner's own arm key cannot name the importing host (REGISTRATION.md, Outputs)."""
    monkeypatch.setattr(runner.platform, "node", lambda: "arm")
    runner._forward_fit(job.external.parent)


@pytest.mark.parametrize("key,value", [("kept", 123), ("chains", 3)])
def test_forward_counts(job, monkeypatch, key, value):
    """Check stored chain lengths independently of the pin (REGISTRATION.md, Fitting)."""
    path = job.external.with_suffix(".json")
    runs.write(path, {**json.loads(path.read_bytes()), key: value})
    monkeypatch.setattr(runner, "FORWARD_RECORD_SHA256", records.sha256(path))
    with pytest.raises(ValueError, match="forward counts"):
        runner._forward_fit(path.parent)


def test_refuse_wrong_forward(job, monkeypatch):
    """The previous fit's record cannot substitute a new seed or digest (REGISTRATION.md, Outputs)."""
    path = job.external.with_suffix(".json")
    record = json.loads(path.read_text())
    for key, value in (("seed", [97]), ("draws_sha256", "changed"), ("passed", False),
                       ("usable", False), ("parameters", record["parameters"][::-1]),
                       ("retained", 8), ("accept", [0.9] * 4), ("accept", [.2]),
                       ("diagnostics", {"phi_cc": record["diagnostics"]["phi_cc"]}),
                       ("diagnostics", {**record["diagnostics"], "phi_cc": None}),
                       ("provenance", None)):
        runs.write(path, {**record, key: value})
        monkeypatch.setattr(runner, "FORWARD_RECORD_SHA256", records.sha256(path))
        with pytest.raises(ValueError, match="forward"):
            runner.main(job.args)
    runs.write(path, record)
    monkeypatch.setattr(runner, "FORWARD_RECORD_SHA256", records.sha256(path))
    job.external.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        runner.main(job.args)
    assert not job.out.exists()


def test_refuse_dirty_tree(monkeypatch):
    """Reject local changes before any model operation (REGISTRATION.md, On failure)."""
    monkeypatch.setattr(runner.fit_forward, "_provenance", lambda: {"code": {}})
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **kw: " M example.py")
    with pytest.raises(ValueError, match="clean"):
        runner._provenance()


def test_only_cells_and_no_scores():
    """No scoring imports or inference calls in the draw pipeline (REGISTRATION.md, Outputs)."""
    for module in (runner, arms, configs, records):
        tree = ast.parse(Path(module.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.ImportFrom, ast.Import)):
                source = getattr(node, "module", None) or ""
                assert "scores" not in source.split(".")
                if source.split(".")[-1] == "inference":
                    assert [a.name for a in node.names] == ["CELLS"]
                for alias in node.names:
                    assert not {"scores", "inference"}.intersection(alias.name.split("."))
            if isinstance(node, ast.Call):
                assert "inference" not in ast.unparse(node.func).split(".")


def test_weight_hashes(job):
    """Rebuild the weight hashes independently (REGISTRATION.md, Log-score w paths)."""
    runner.main(job.args)
    for fit in configs.fits():
        if fit.forward:
            continue
        for origin in fit.origins:
            path = job.out / f"paths/{fit.cfg}/{fit.arm}/{origin}.json"
            uniforms = np.load(job.out / f"uniforms/k{fit.k}/{origin}.npy")
            np.testing.assert_array_equal(uniforms, _crn(origin, fit.k, 6)[3])
            if not path.exists():
                continue
            record = records.load(path)
            draws = np.load(job.out / f"fits/{fit.cfg}/{fit.arm}/{origin}.npy")
            rows = diagnostics.retained(draws, fit.model)[0]
            p = params.unpack(fit.model, rows[diagnostics.pick(len(rows), 6)], nu_fixed=fit.nu_fixed)
            w = generator.forecast_weights(fit.model, p, _data(fit, origin), uniforms)
            assert record["w_sha256"] == hashlib.sha256(w.astype("<f8").tobytes()).hexdigest()
            assert record["input_sha256"]["fake.csv"] == "example"
            if fit.model == "B1":
                assert record["input_sha256"]["obr_forecast_errors.csv"] == "spring"
            assert not path.with_suffix(".w.npy").exists()


def test_doubled_requires_all_stages(job):
    """An absent or partially sealed base cannot double (REGISTRATION.md, Monte Carlo check)."""
    for stage in (None, "core"):
        if stage:
            runner.main([*job.args, "--stage", stage])
        with pytest.raises(ValueError, match="completed base"):
            runner.main([*job.args, "--doubled"])
        assert not (job.out / "fits/k0d").exists()


def test_complete_doubled_schedule():
    """Extend all five sets, with spring combinations only (Monte Carlo check)."""
    fits, jobs, stages = runner._plan("all", doubled=True)
    assert stages == ["doubled"]
    assert {(f.cfg, f.arm) for f in fits} == {
        (f"k{k}d", arm) for k in range(5) for arm in ("A0", "A0M", "S5", "A1prime")}
    assert all(not f.forward and f.s is None for f in fits)
    assert len({runner._uniforms(f, o) for f in fits for o in f.origins}) == 65
    # The truncated weights stand beside every verdict, so they follow the base set.
    truncated = [j for j in jobs if j.kind == "truncated"]
    assert len(jobs) == 100 and len(truncated) == 10
    assert all((j.cfg, j.base_cfg) == ("k0d-s12", "k0d") for j in truncated)
    assert all(j.cfg == j.base_cfg and j.cfg in runner.ORIGINAL for j in jobs if j not in truncated)
    assert len({runner._uniforms(f, o) for f in configs.fits() if not f.forward
                for o in f.origins}) == 65


def test_completion_requires_configuration_inventory(job):
    """Stage labels alone must never publish a complete run (Outputs)."""
    store = runner._Store(job.out, job.provenance)
    with pytest.raises(ValueError, match="incomplete run"):
        store.finish(["core", "sensitivities"], {})
    assert not (job.out / "arms.json").exists()


def test_doubled_inventory_includes_the_truncated_weights(job):
    """Every set is complete only with its truncated combination (Monte Carlo check)."""
    runner.main(job.args)
    runner.main([*job.args, "--doubled"])
    for cfg, plan in (("k0-s12", runner._plan("all")), ("k0d-s12", runner._plan("all", True))):
        store = runner._Store(job.out, job.provenance)
        runner._check_inventory(store, *plan[:2])
        del store.rows[f"combos/{cfg}/measured/A2/2013"]
        with pytest.raises(ValueError, match=f"missing combos/{cfg}/measured/A2/2013"):
            runner._check_inventory(store, *plan[:2])


def test_doubled_gate_drops(job, monkeypatch):
    """A rerun success has one doubled attempt and no cells if it fails (Fitting)."""
    runner.main(job.args)
    calls = []

    def fail(model, data, seed, **kwargs):
        if model != "A0":
            return _fixture_fit(model, data, seed, **kwargs)
        calls.append((seed[1], kwargs["kept"], kwargs["reruns"]))
        with patch.object(diagnostics, "convergence_gate", return_value=False):
            return _fit(model, data, seed, **kwargs)

    monkeypatch.setattr(arms, "fit", fail)
    runner.main([*job.args, "--doubled"])
    assert calls == [(2010, 64, False), (2013, 16, True)]
    for o in (2010, 2013):
        row = records.load(job.out / f"fits/k0d/A0/{o}.json")
        assert not row["passed"] and row["kept"] == 64 and row["rerun"] == (o == 2013)
        assert not (job.out / f"paths/k0d/A0/{o}.json").exists()
        assert not (job.out / f"combos/k0d/measured/A2/{o}.npy").exists()
    assert _verify(job.out)["complete"]


def test_no_retained_and_undefined(job, monkeypatch):
    """Exclude a zero-retention fit and explain diagnostic nulls (REGISTRATION.md, Fitting)."""
    def unstable(model, data, seed, **kwargs):
        result = _fixture_fit(model, data, seed, **kwargs)
        if model == "A0" and seed[1] == 2010:
            result["draws"][..., :4] = [1., 0., 0., 1.]
            result["diagnostics"]["phi_cc"]["rhat"] = np.nan
            result["first_diagnostics"]["phi_cc"]["ess_tail"] = np.inf
        return result

    monkeypatch.setattr(arms, "fit", unstable)
    runner.main(job.args)
    row = records.load(job.out / "fits/k0/A0/2010.json")
    assert row["retained"] == 0 and not row["passed"] and "radius" in row["failure"]
    for key, stat in (("diagnostics", "rhat"), ("first_diagnostics", "ess_tail")):
        assert row[key]["phi_cc"][stat] is None
        assert row["undefined_diagnostics"][f"{key}.phi_cc.{stat}"]
    assert "fits/k0/A0/2010" in _verify(job.out)["failed_fits"]
    assert not (job.out / "paths/k0/A0/2010.json").exists()
    assert records.load(job.out / "combos/k0/measured/A2/2013.json")["used"] == [[], []]


def test_latest_standalone(job, monkeypatch):
    """No mappings or backtest shifts for the latest autumn fits (Forward distributions)."""
    latest = tuple(configs.Fit("k0-s14", base, base, (2026,), vintage="latest", s=14)
                   for base in ("A0", "A0M"))
    fits = (*configs.fits(), *latest)
    monkeypatch.setattr(configs, "fits", lambda: fits)
    runner.main([*job.args, "--stage", "sensitivities"])
    assert not job.log.forward
    for fit in latest:
        meta = records.load(job.out / f"forward/{fit.arm}-s14.json")
        assert meta["cfg"] == "k0-s14" and meta["fit_seed"] == seeds.arm_fit(2026, fit.arm, 0, 14)
        assert np.load(job.out / f"forward/{fit.arm}-s14.npy").shape == (meta["R"], 2, 20, 12, 2)
    assert len(list((job.out / "forward").glob("*.npy"))) == 2
    assert not list((job.out / "paths").rglob("2026.json"))


@pytest.mark.parametrize("source,variant", [
    ("S3", "wedge_2011"), ("S4", None), ("S3", "eight_month"), ("S3", "september"),
    ("OBR", None), ("OBR", "forward"),
])
def test_wrong_forecast_coverage_stops_before_fits(job, monkeypatch, source, variant):
    """Reject missing or extra forecasts before starting a worker (REGISTRATION.md, Signals)."""
    if source == "OBR":
        name = "obr_forward" if variant else "obr_matrix"
        matrix = getattr(job.forecasts, name)()
        matrix[0, 1] = np.nan
        monkeypatch.setattr(job.forecasts, name, lambda: matrix)
    else:
        shift = configs.Combo("k0", "A0M", "measured", source, source=source, variant=variant)
        monkeypatch.setattr(configs, "combinations", lambda: [shift])
        matrix = job.forecasts.signal_matrix(source, variant)
        if variant == "wedge_2011":
            matrix[:] = np.nan
        elif variant == "eight_month":
            matrix[np.flatnonzero(np.isfinite(matrix[:, 0]))[0], 0] = np.nan
            matrix[0, 0] = 1.  # Same total, different horizon.
        else:
            matrix[0, 1] = 1.
        monkeypatch.setattr(job.forecasts, "signal_matrix", lambda name, variant: matrix)
    monkeypatch.setattr(runner, "_fits", lambda *args: pytest.fail("started a fit"))
    with pytest.raises(ValueError, match=f"{source}.*{variant}"):
        runner.main(job.args)
    assert not (job.out / "fits").exists()


def test_committed_forecast_coverage(triple_lock):
    """Check only the loaders' masks, without fitting or combining (REGISTRATION.md, Signals)."""
    from uprating_model import forecasts

    matrices = {(job.source, job.variant): forecasts.signal_matrix(job.source, job.variant)
                for job in configs.combinations() if job.source != "OBR"}
    matrices["OBR", None] = forecasts.obr_matrix()
    runner._check_coverage(matrices, forecasts.obr_forward())


def test_missing_signals_bitwise(job, monkeypatch):
    """Exercise all three uncovered marginals and both S3 masks on disk (Signals)."""
    fit = configs.Fit("k0", "A0M", "A0M")
    rng = np.random.default_rng(92)
    matrices = {key: np.where(mask, 1., np.nan) for key, mask in synthetic_run._masks().items()}
    jobs = [
        configs.Combo(cfg, "A0M", "measured", name, source=name, variant=variant)
        for cfg, name, variant in [
            ("k0", "S2", None), ("k0", "S3", None), ("k0", "S4", None),
            ("k0-s19", "S3", "eight_month"), ("k0-s20", "S3", "september"),
        ]
    ]
    monkeypatch.setattr(job.forecasts, "signal_matrix", lambda name, variant: matrices[name, variant])
    monkeypatch.setattr(job.combos, "learn", combos.learn)
    store = runner._Store(job.out, job.provenance)
    pairs = np.full((6, 2, 4, 2), -0.0)
    for o in fit.origins:
        draws = params.prior_draw(fit.model, rng, 8).reshape(4, 2, 17)
        sources = _data(fit, o)["sources"]["input_sha256"]
        store.save(f"fits/k0/A0M/{o}", dict(passed=True, input_sha256=sources), draws=draws)
        store.save(f"paths/k0/A0M/{o}", {}, pairs=pairs, means=pairs[:, 0])
    given = runner._Inputs(store, [fit], jobs, job.combos, job.forecasts)
    runner._combinations(store, [fit], jobs, 6, job.combos, given)
    for shift in jobs:
        f = matrices[shift.source, shift.variant]
        for o in fit.origins:
            path = job.out / f"combos/{shift.cfg}/measured/{shift.arm}/{o}.npy"
            result = np.load(path)
            mask = np.isnan(f[CELLS[:, 0] == o])
            assert result[:, :, mask].tobytes() == pairs[:, :, mask].tobytes()
            assert (result[:, :, ~mask] != 0).all()
            row = records.load(path.with_suffix(".json"))
            assert row["used"] == [np.flatnonzero((CELLS.sum(axis=1) < o) & np.isfinite(f[:, k])).tolist()
                                   for k in range(2)]
            assert row["base_cfg"] == "k0" and row["cfg"] == shift.cfg


def test_one_reading_route(job, monkeypatch):
    """Send masked histories and selected draws through all four CPI-only calls (Sensitivities)."""
    fit = configs.Fit("k0-s24", "A0M", "A0M", (2010, 2013), s=24)
    shift = configs.Combo(fit.cfg, fit.arm, "measured", "A2M", base_cfg=fit.cfg)
    calls = []

    def data(item, o):
        assert item == fit
        d = _data(item, o)
        d["z"][:, 1] = d["z_o"][1] = np.nan
        return d

    def check(model, p, d):
        assert model == "A0M" and np.isnan(d["z_o"][1]) and np.isnan(d["z"][:, 1]).all()
        assert len(p["nu"]) <= 128 and d["origin"] in fit.origins

    def paths(model, p, d, u, z, f):
        assert model == "A0M" and np.isnan(d["z_o"][1]) and f is None
        assert len(p["nu"]) == 130
        np.testing.assert_array_equal(u, _crn(d["origin"], 0, 130)[0])
        np.testing.assert_array_equal(z, _crn(d["origin"], 0, 130)[1])
        calls.append("paths")
        return np.ones((130, 2, 4, 2)), np.ones((130, 4, 2))

    def weights(model, p, d, u):
        check(model, p, d)
        assert u.shape == (len(p["nu"]), 200, 5)
        calls.append(("weights", len(u)))
        return u + 1

    def components(model, p, d, w, f=None):
        check(model, p, d)
        assert f is None and w.shape == (len(p["nu"]), 200, 5) and (w >= 1).all()
        calls.append("components")
        return np.zeros((*w.shape[:2], 4, 2)), np.zeros((*w.shape[:2], 4, 2, 2))

    def covariance(model, p, cells, info):
        assert model == "A0M" and len(p["nu"]) == 130
        assert info["var_mu"].shape == (len(cells), 2)
        if len(cells):
            np.testing.assert_array_equal(cells, [[2010, 1], [2010, 2]])
            assert info["q"].shape == (130, 3) and np.isfinite(info["q"]).all()
        calls.append(("covariance", len(cells)))
        return np.eye(len(cells)), np.eye(len(cells))

    fake = SimpleNamespace(paths=paths, forecast_weights=weights, gaussian_components=components,
                           error_covariance=covariance)
    monkeypatch.setattr(uprating_model, "one_reading", fake, raising=False)
    monkeypatch.setattr(configs, "fits", lambda: [fit])
    monkeypatch.setattr(configs, "combinations", lambda: [shift])
    monkeypatch.setattr(configs, "data", data)
    monkeypatch.setattr(job.combos, "learn", combos.learn)
    monkeypatch.setattr(runner, "N_DRAWS", 130)
    runner.main([*job.args, "--stage", "sensitivities"])
    for o in fit.origins:
        meta = records.load(job.out / f"paths/k0-s24/A0M/{o}.json")
        assert meta["w_sha256"] == hashlib.sha256((_crn(o, 0, 130)[3] + 1).tobytes()).hexdigest()
    assert calls == ["paths", ("weights", 128), "components", ("weights", 2), "components"] * 2 + [
        ("covariance", 0), ("covariance", 2)]


def test_wider_identity(job, monkeypatch):
    """Bind the imported pool, signal family and both OBR files (Software and seeds)."""
    runner.main(job.args)
    for name in ("forward", "signal_family", "obr_forecast_errors", "obr_central_forecast"):
        with monkeypatch.context() as m:
            m.setitem(job.provenance["inputs"], name + "_sha256", "different")
            with pytest.raises(ValueError, match="provenance changed"):
                runner.main(job.args)


def test_provenance_files(tmp_path, monkeypatch):
    """Exercise the actual identity builder on synthetic files (Software and seeds)."""
    base = {"code": {"uncommitted_changes": False}, "inputs": {}, "software": {}, "triple_lock": {}}
    monkeypatch.setattr(runner.fit_forward, "_provenance", lambda: base)
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **kw: "")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    pinned = tmp_path / "pinned"
    monkeypatch.setattr(env, "triple_lock_src", lambda: pinned / "src")
    paths = [tmp_path / "data/signal_family.csv", pinned / "data/obr_forecast_errors.csv",
             pinned / "data/obr_central_forecast.csv"]
    for path in paths + [tmp_path / "data" / f for files in runner.SIGNAL_FILES.values() for f in files]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name)
    result = runner._provenance()
    # Every record carries this and the manifest covers them all, so no local path can come out later.
    assert str(tmp_path) not in json.dumps(result) and str(Path.home()) not in json.dumps(result)
    assert result["platform"] and runs.identity(result) == runs.identity({**result, "platform": ""})
    assert {"blas", "lapack"}.issubset(result["software"])
    for path in paths:
        assert result["inputs"][path.stem + "_sha256"] == hashlib.sha256(path.name.encode()).hexdigest()
    assert result["inputs"]["forward_sha256"] == runner.FORWARD_SHA256


@pytest.mark.parametrize("arm,vintage", [("A1", "latest"), ("A1prime", "as_published")])
def test_b1_file_list(monkeypatch, arm, vintage):
    """Use the B1 source inventory without copying observations (REGISTRATION.md, Outputs)."""
    def inventory(origin, version, *, prime, record):
        assert (origin, version, prime, record) == (2014, vintage, arm == "A1prime", True)
        return {"sources": {"input_sha256": {"fake.csv": "test"}, "observations": []}}

    monkeypatch.setattr(inputs, "_b1_data", inventory)
    fit = configs.Fit("a1" if arm == "A1" else "k0", arm, "B1", vintage=vintage)
    assert runner._fit_inputs(fit, 2014, {}) == {"fake.csv": "test"}


@pytest.mark.parametrize("claimed", [False, True])
def test_foreign_temporary_survives(job, claimed):
    """Refuse unrelated files before claiming or resuming (REGISTRATION.md, Outputs)."""
    job.out.mkdir()
    if claimed:
        runner.main(job.args)
    notes = job.out / "notes.tmp"
    notes.write_bytes(b"keep")
    with pytest.raises(ValueError, match="notes.tmp"):
        runner.main(job.args)
    assert notes.read_bytes() == b"keep"
    if not claimed:
        assert list(job.out.iterdir()) == [notes]


def test_swapped_record_stops_publication(job, monkeypatch):
    """A valid new seal cannot replace a saved fit (REGISTRATION.md, Outputs)."""
    save = runner._Store.save

    def swap(store, name, row, **arrays):
        save(store, name, row, **arrays)
        if name == "fits/k0/A0/2010":
            records.write(job.out / (name + ".json"), {**store.rows[name], "origin": 2012})

    monkeypatch.setattr(runner._Store, "save", swap)
    with pytest.raises(ValueError, match="checksum mismatch in fits/k0/A0/2010.json"):
        runner.main(job.args)
    assert not (job.out / "arms.json").exists()
    assert not (job.out / "manifest.sha256").exists()


def test_manifest_inventory(job):
    """Check the full manifest even if its index line survives (REGISTRATION.md, Outputs)."""
    runner.main(job.args)
    manifest = job.out / "manifest.sha256"
    before = manifest.read_bytes()
    manifest.write_bytes(b"".join(line for line in before.splitlines(True) if b"./RUN.json" not in line))
    runner.main(job.args)
    assert manifest.read_bytes() == before


def test_extra_file_stops_publication(job):
    """Refuse unlisted files below the output root (REGISTRATION.md, Outputs)."""
    runs.claim(job.out, "arms", job.provenance, runner.ROOT)
    extra = job.out / "fits/extra.txt"
    extra.parent.mkdir()
    extra.touch()
    with pytest.raises(ValueError, match="fits/extra.txt"):
        runner.main(job.args)
    assert extra.exists() and not (job.out / "arms.json").exists()


def test_finder_file_does_not_stop_publication(job):
    """A folder opened in Finder still publishes, without that file (REGISTRATION.md, Outputs)."""
    runs.claim(job.out, "arms", job.provenance, runner.ROOT)
    finder = [job.out / "fits" / runner.FINDER, job.out / runner.FINDER]
    finder[0].parent.mkdir()
    for path in finder:
        path.write_bytes(b"view settings")
    assert runner.main(job.args) == 0
    assert all(path.exists() for path in finder)
    assert runner.FINDER not in (job.out / "manifest.sha256").read_text()


def test_interrupted_manifest_and_doubling(job):
    """Repair a missing manifest without publishing unindexed doubled work (Outputs)."""
    runner.main(job.args)
    manifest = job.out / "manifest.sha256"
    before = manifest.read_bytes()
    manifest.unlink()
    killed = job.out / f"paths/k0/A0/{records.TEMP_PREFIX}killed.tmp"
    killed.write_bytes(b"partial")
    runner.main(job.args)
    assert manifest.read_bytes() == before and not killed.exists()
    store = runner._Store(job.out, job.provenance)
    store.save("fits/k0d/A0/2010", {"passed": False}, draws=np.zeros((4, 2, 10)))
    runner.main(job.args)
    assert manifest.read_bytes() == before


def test_submissions(monkeypatch):
    """Send every scheduled fit its own inputs, prior, seed and length (REGISTRATION.md, Sensitivities)."""
    sent, stored = {}, {}
    monkeypatch.setattr(seeds, "arm_fit", lambda o, arm, k=0, s=None: [95, o, _CODES[arm], k, s or 0])

    class Pool(ThreadPoolExecutor):
        def __init__(self, **kwargs):
            super().__init__(1)

        def submit(self, function, model, data, seed, **kwargs):
            assert function is arms.fit and tuple(seed) not in sent
            sent[tuple(seed)] = model, data["fit"], kwargs
            return super().submit(lambda: {"seed": seed, "draws": None})

    monkeypatch.setattr(runner, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(configs, "data", lambda fit, o: {
        "fit": (fit, o), "sources": {"input_sha256": {"fit": (fit, o)}}})
    monkeypatch.setattr(runner, "_fit_record", lambda fit, result: {"fit": fit})
    store = SimpleNamespace(
        provenance={"code": {"digest": ""}, "inputs": {"digest": ""}}, get=lambda *a, **kw: None,
        rows={}, save=lambda name, row, draws: stored.update({name: row}))
    given = runner._Inputs(store, configs.fits(), (), *_interfaces(None))
    runner._fits(store, configs.fits(), 4, given)
    expected = {
        tuple(seeds.arm_fit(o, fit.arm, fit.k, fit.s)): (fit.model, (fit, o), dict(
            adapt=20_000, kept=100_000, thin=40, priors=fit.priors, nu_fixed=fit.nu_fixed, reruns=True))
        for fit in configs.fits() for o in fit.origins
    }
    assert sent == expected and len(stored) == len(sent) == 796
    for row in stored.values():
        assert row["input_sha256"]["fit"] == (row["fit"], row["origin"]) == sent[tuple(row["seed"])][1]


@pytest.mark.parametrize("cause", ["worker", "disk"])
def test_first_failure_stops_the_fits(job, monkeypatch, cause):
    """No fit may wait behind one that fails, or it would still run (REGISTRATION.md, Outputs)."""
    calls, live, peak = [], set(), []
    fit = arms.fit

    class Pool(ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            future = super().submit(*args, **kwargs)
            live.add(future)
            peak.append(sum(not f.done() for f in live))
            return future

        def shutdown(self, wait=True, *, cancel_futures=False):
            calls.append(cancel_futures)
            super().shutdown(wait, cancel_futures=cancel_futures)

    def full(self, name, row, **arrays):
        raise OSError("no space")

    def broken(*args, **kwargs):
        raise OSError("no space")

    schedule = [f for f in configs.fits() if not f.forward]
    store = runner._Store(job.out, job.provenance)
    given = runner._Inputs(store, schedule, (), job.combos, job.forecasts)
    monkeypatch.setattr(runner, "ProcessPoolExecutor", lambda **kwargs: Pool(2))
    if cause == "disk":
        monkeypatch.setattr(runner._Store, "save", full)
    else:
        monkeypatch.setattr(arms, "fit", lambda model, *a, **kw: (broken if model == "A0" else fit)(
            model, *a, **kw))
    with pytest.raises(OSError, match="no space"):
        runner._fits(store, schedule, 2, given)
    assert calls[0] is True
    # Eight fits are scheduled. One failed, and at most one more was already running.
    assert max(peak) <= 2 and 1 <= len(live) <= 2


@pytest.mark.parametrize("disk_error", [False, True])
def test_failure_during_save(job, monkeypatch, disk_error):
    """The first failing worker stops refills even during a save (REGISTRATION.md, Fitting)."""
    submitted, saved = [], []

    class Pool(ThreadPoolExecutor):
        def submit(self, function, model, data, seed, **kwargs):
            future = Future()
            submitted.append(future)
            if len(submitted) == 2:
                future.set_result({"seed": seed, "draws": None})
            return future

    def save(name, row, draws):
        saved.append(name)
        submitted[0].set_exception(RuntimeError("worker failed"))
        if disk_error:
            raise OSError("later write failure")

    store = runner._Store(job.out, job.provenance)
    fits = [configs.fits()[0]]
    given = runner._Inputs(store, fits, (), job.combos, job.forecasts)
    monkeypatch.setattr(runner, "ProcessPoolExecutor", lambda **kw: Pool(2))
    monkeypatch.setattr(runner, "_fit_record", lambda *args: {})
    monkeypatch.setattr(store, "save", save)
    with pytest.raises(RuntimeError, match="worker failed"):
        runner._fits(store, fits, 2, given)
    assert len(submitted) == 2 and saved == ["fits/k0/A0/2011"]


_PHASES = ("_fits", "_paths", "_combinations", "_forward")


@pytest.mark.parametrize("phase", ["_Inputs", *_PHASES])
def test_changed_identity_stops(job, monkeypatch, phase):
    """Start no phase after the code or inputs change (REGISTRATION.md, Outputs)."""
    run = getattr(runner, phase)
    changed = {**job.provenance, "inputs": {**job.provenance["inputs"], "digest": "changed"}}
    with monkeypatch.context() as m:
        for later in (_PHASES if phase == "_Inputs" else _PHASES[_PHASES.index(phase) + 1:]):
            m.setattr(runner, later, lambda *args: pytest.fail("started the next phase"))

        def edit(*args):
            result = run(*args)
            m.setattr(runner, "_provenance", lambda: changed)
            return result

        m.setattr(runner, phase, edit)
        with pytest.raises(ValueError, match="changed during the run"):
            runner.main(job.args)
    assert not (job.out / "arms.json").exists()
    runner.main(job.args)
    assert _verify(job.out)["complete"]


@pytest.mark.parametrize("doubled", [False, True])
def test_edited_files_cannot_reach_a_record(job, monkeypatch, doubled):
    """Use the copies read before the first fit, whatever happens on disk later (Outputs)."""
    other = job.out.with_name("other")
    extra = ["--doubled"] if doubled else []
    for out in (job.out, other):
        if doubled:
            runner.main([*job.args[:-1], str(out)])
    runner.main([*job.args, *extra])
    load = runner._Inputs

    def then_edit(*args):
        given = load(*args)
        # Every later read of a file would now fail.
        for module, name in ((configs, "data"), (job.forecasts, "obr_matrix"),
                             (job.forecasts, "signal_matrix"), (job.forecasts, "obr_forward"),
                             (job.combos, "y_matrix")):
            monkeypatch.setattr(module, name, lambda *a, **kw: pytest.fail("read an input again"))
        return given

    monkeypatch.setattr(runner, "_Inputs", then_edit)
    runner.main([*job.args[:-1], str(other), *extra])
    assert (other / "manifest.sha256").read_bytes() == (job.out / "manifest.sha256").read_bytes()


def test_inputs_are_read_only(job):
    """No phase can edit what the next one reads (REGISTRATION.md, On failure)."""
    store = runner._Store(job.out, job.provenance)
    given = runner._Inputs(store, configs.fits(), configs.combinations(), job.combos, job.forecasts)
    arrays = [*given.matrices.values(), *given.outturns.values(), given.forward,
              *(v for data in given.data.values() for v in data.values() if isinstance(v, np.ndarray))]
    assert len(arrays) > 20 and not any(a.flags.writeable for a in arrays)
    assert all("sources" not in data for data in given.data.values())


@pytest.mark.parametrize("name", ["fits/k0/A0/2013", "fits/k0/A1prime/2010", "fits/fwd/A0M/2026"])
def test_resumed_fits_need_the_same_files(job, name):
    """A stored fit must name exactly the files a new one would (REGISTRATION.md, Outputs)."""
    runner.main([*job.args, "--stage", "core"])
    store = runner._Store(job.out, job.provenance)
    files = store.rows[name]["input_sha256"]
    for other in ({}, {**files, "fake.csv": "edited"}, {**files, "more.csv": "example"}):
        store.rows[name] = {**store.rows[name], "input_sha256": other}
        with pytest.raises(ValueError, match=f"input files changed since {name}"):
            runner._Inputs(store, *runner._plan("core")[:2], job.combos, job.forecasts)


@pytest.mark.parametrize("change", ["during", "after"])
def test_changed_array_stops(job, monkeypatch, change):
    """Verify the bytes used, and every file again before publishing (Forecast draws)."""
    forward, finish = runner._forward, runner._Store.finish
    source = job.out / "fits/fwd/A0M/2026.npy"

    def drift():
        draws = np.load(source)
        draws[..., 4] += .125
        records.write_array(source, draws)

    if change == "during":
        monkeypatch.setattr(runner, "_forward", lambda *args: (drift(), forward(*args)))
    else:
        monkeypatch.setattr(runner._Store, "finish", lambda *args: (drift(), finish(*args)))
    with pytest.raises(ValueError, match="checksum mismatch in fits/fwd/A0M/2026.npy"):
        runner.main(job.args)
    assert not (job.out / "arms.json").exists() and not (job.out / "manifest.sha256").exists()
    # A changed pool must stop the phase that reads it, before that phase writes anything.
    assert (job.out / "forward/A0M.json").exists() == (change == "after")


def test_no_output_inside_the_repository(job, capsys):
    """New files there would make the tree dirty and stop the run after its fits (On failure)."""
    for folder in (runner.ROOT, runner.ROOT / "results"):
        with pytest.raises(SystemExit):
            runner.main([*job.args[:-1], str(folder)])
        assert "outside the repository" in capsys.readouterr().err
    assert not (runner.ROOT / "results").exists()


def test_no_local_names_in_records(job, monkeypatch):
    """Refuse a path or host name before any record holds it (REGISTRATION.md, Outputs)."""
    path = job.external.with_suffix(".json")
    record = json.loads(path.read_text())
    for private in ("/opt/private", f"built in {Path.home()}", f"on {runner.platform.node()}"):
        runs.write(path, {**record, "provenance": {"code": {"built": private}}})
        monkeypatch.setattr(runner, "FORWARD_RECORD_SHA256", records.sha256(path))
        with pytest.raises(ValueError, match="local path or host"):
            runner.main(job.args)
        runs.write(path, record)
        with monkeypatch.context() as m:
            m.setattr(runner, "_provenance", lambda: {**job.provenance, "software": {"built": private}})
            with pytest.raises(ValueError, match="local path or host"):
                runner.main(job.args)
    assert not job.out.exists()


@pytest.mark.parametrize("host", ["pc", "arm", "openblas", "accelerate"])
def test_build_names_are_public(monkeypatch, host):
    """Allow machine-independent build fields but keep path checks (REGISTRATION.md, Outputs)."""
    monkeypatch.setattr(runner.platform, "node", lambda: host)
    build = {"platform": f"system-{host}", "software": {"blas": {"name": host}, "lapack": [host]}}
    runner._public(build)
    with pytest.raises(ValueError, match="local path or host"):
        runner._public({**build, "other": [{"built": f"on {host}"}]})
    for private in (f"built in {Path.home()}", "/opt/private"):
        with pytest.raises(ValueError, match="local path or host"):
            runner._public({"software": {"blas": {"library": private}}})


def test_a_short_host_name_does_not_stop_a_run(monkeypatch):
    """Let a laptop change networks between two starts (REGISTRATION.md, On failure)."""
    monkeypatch.setattr(runner.platform, "node", lambda: "Mac")
    runner._public({"platform": "macOS-27.2.1-arm64-arm-64bit-Mach-O", "code": {"built": "Machine"}})
    with pytest.raises(ValueError, match="local path or host"):
        runner._public({"built": "on Mac, locally"})


def test_a_non_ascii_host_name_is_found(monkeypatch):
    """Search the decoded text, where JSON would escape the name (REGISTRATION.md, Outputs)."""
    monkeypatch.setattr(runner.platform, "node", lambda: "Zoë")
    runner._public({"built": "on Zoey"})
    with pytest.raises(ValueError, match="local path or host"):
        runner._public({"built": "on Zoë, locally"})


def test_missing_callable_writes_nothing(job, monkeypatch):
    """Require the forward mapping before the first write (REGISTRATION.md, Outputs)."""
    monkeypatch.delattr(job.combos, "forward")
    with pytest.raises(ValueError, match="combos.forward"):
        runner.main(job.args)
    assert not job.out.exists()


@pytest.mark.parametrize("missing", ["fit", "module", "S2", "S3", "S4", "september", "outturn",
                                     "OBR", "autumn", "paths", "forecast_weights",
                                     "gaussian_components", "error_covariance"])
def test_missing_input_stops_before_any_fit(job, monkeypatch, missing):
    """Load what the later phases need before the first fit (REGISTRATION.md, Outputs)."""
    def absent(*args, **kwargs):
        raise FileNotFoundError("missing")

    signals = [("S2", None), ("S3", None), ("S4", None), ("S3", "september")]
    shifts = (*configs.combinations(), *(configs.Combo("k0", "A0M", "measured", s, source=s, variant=v)
                                         for s, v in signals))
    monkeypatch.setattr(configs, "combinations", lambda: shifts)
    signal = job.forecasts.signal_matrix
    monkeypatch.setattr(job.forecasts, "signal_matrix", lambda source, variant=None: (
        absent() if missing in (source if variant is None else "", variant) else signal(source, variant)))
    calls = ("paths", "forecast_weights", "gaussian_components", "error_covariance")
    if missing in ("module", *calls):
        fits = (*configs.fits(), configs.Fit("k0-s24", "A0M", "A0M", (2010,), s=24))
        monkeypatch.setattr(configs, "fits", lambda: fits)
        monkeypatch.delattr(uprating_model, "one_reading", raising=False)
        module = SimpleNamespace(**{name: absent for name in calls if name != missing})
        monkeypatch.setitem(sys.modules, "uprating_model.one_reading",
                            None if missing == "module" else module)
    elif missing == "fit":
        monkeypatch.setattr(configs, "data", lambda fit, o: absent() if o == 2026 else _data(fit, o))
    elif missing in ("outturn", "OBR", "autumn"):
        module, name = {"outturn": (job.combos, "y_matrix"), "OBR": (job.forecasts, "obr_matrix"),
                        "autumn": (job.forecasts, "obr_forward")}[missing]
        monkeypatch.setattr(module, name, absent)
    monkeypatch.setattr(runner, "_fits", lambda *args: pytest.fail("fitted first"))
    expected = ValueError if missing in calls else (ImportError, FileNotFoundError)
    with pytest.raises(expected, match=missing if missing in calls else None):
        runner.main(job.args)


def test_system_update_keeps_the_run(job, monkeypatch):
    """Resume and double a run under another system version or commit (Software and seeds)."""
    def system(version):
        return lambda: {**job.provenance, "platform": version,
                        "code": {**job.provenance["code"], "commit": version}}

    monkeypatch.setattr(runner, "_provenance", system("old"))
    runner.main([*job.args, "--stage", "core"])
    monkeypatch.setattr(runner, "_provenance", system("new"))
    runner.main(job.args)
    runner.main(["--out", str(job.out), "--workers", "2", "--doubled"])
    assert _verify(job.out)["complete"]
    for name, version in (("fits/k0/A0/2010", "old"), ("fits/k0-s23/A0/2010", "new"),
                          ("fits/k0d/A0/2010", "new")):
        assert records.load(job.out / f"{name}.json")["provenance"]["platform"] == version


def test_code_files(job):
    """Record each source file once, so a scoring fix need not repeat the fits (Outputs)."""
    runner.main(job.args)
    files = records.load(job.out / "arms.json")["code_files"]
    tracked = subprocess.check_output(["git", "--no-optional-locks", "ls-files", "src", "scripts"],
                                      cwd=runner.ROOT, text=True).split()
    assert files == {name: records.sha256(runner.ROOT / name) for name in tracked
                     if name.endswith(".py")}
