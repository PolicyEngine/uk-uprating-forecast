"""Synthetic, unregistered runner checks (REGISTRATION.md, Forecast draws and Outputs)."""

import ast
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import uprating_model
from scripts import fit_arms as runner
from uprating_model import arms, configs, diagnostics, env, generator, params, records, runs, sbc, seeds
from uprating_model.inference import CELLS

_fit = arms.fit
_check_worker = env.check_worker
_crn = generator.crn
_CODES = {"A0": 0, "A0M": 1, "A1prime": 3, "S5": 4}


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


def _data(fit, origin):
    """Construct all histories without loaders (REGISTRATION.md, Models)."""
    rng = np.random.default_rng([94, origin])
    theta = params.prior_draw("A0M", rng, 1)[0]
    data = sbc.simulate("A0M", theta, origin + (fit.cfg == "fwd"), [2., 4.], rng)
    data.update(synthetic=True, origin=origin)
    if fit.cfg == "fwd":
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

    def signal(name, variant=None):
        assert name == "S3" and variant == 18
        result = obr.copy()
        result[:, 1] = np.nan
        return result

    def outturns(vintage, treatment):
        assert vintage == "as_published"
        return np.full((52, 2), 1. if treatment == "measured" else 2.)

    def learn(base, p, data, earlier, mu, var_mu, y, f, *, b_mu=0.5, independent=False):
        log.learn.append((base, data["origin"], earlier, mu, var_mu, p))
        used = [CELLS[earlier & np.isfinite(f[:, j])] for j in range(2)]
        return np.full((2, 4), b_mu), np.stack([np.eye(4)] * 2), used

    def shift(pairs, mu_o, f_o, mean, chol, Z_beta, *, kind="draw", rng=None):
        assert np.isfinite(f_o).all()
        if kind == "truncated":
            log.truncated.append(rng.random(3))
        else:
            assert rng is None
        if kind in ("one", "mean"):
            chol = np.zeros_like(chol)
        if kind == "one":
            mean = np.ones_like(mean)
        log.shift.append((kind, Z_beta))
        return generator.combine(pairs, mu_o, f_o, mean, chol, Z_beta)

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

    return (SimpleNamespace(y_matrix=outturns, learn=learn, shift=shift, forward=forward),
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
        configs.Combo("k0-s18", "A0M", "measured", "S3", source="S3", variant=18),
        configs.Combo("k0-s23", "A0", "measured", "A2", base_cfg="k0-s23"),
    )
    monkeypatch.setattr(configs, "fits", lambda: fits)
    monkeypatch.setattr(configs, "combinations", lambda: shifts)
    monkeypatch.setattr(configs, "data", _data)
    monkeypatch.setattr(seeds, "arm_fit", lambda o, arm, k=0, s=None: [95, o, _CODES[arm], k, s or 0])
    monkeypatch.setattr(seeds, "forecast_paths", lambda o, k=0: [96, o, k])
    monkeypatch.setattr(seeds, "all_registered", lambda: [[95, 0], [96, 0]])
    monkeypatch.setattr(generator, "_streams", _streams)
    monkeypatch.setattr(arms, "fit", _short_fit)
    monkeypatch.setattr(arms, "ADAPT", 10)
    monkeypatch.setattr(arms, "KEPT", 8)
    monkeypatch.setattr(arms, "THIN", 1)
    monkeypatch.setattr(runner, "N_DRAWS", 6)
    monkeypatch.setattr(env, "check_worker", _worker)
    provenance = {"code": {"digest": env.code_digest(runner.ROOT)}, "inputs": {"digest": "synthetic"}}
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
    runs.write(path.with_suffix(".json"), dict(passed=True, usable=True, draws_sha256=digest,
                                               seed=seeds.arm_fit(2026, "A0M", 0)))
    monkeypatch.setattr(runner, "FORWARD_SHA256", digest)
    args = ["--workers", "2", "--a0m-forward", str(directory), "--out", str(out)]
    return SimpleNamespace(out=out, external=path, args=args, log=log, provenance=provenance,
                           combos=combos, forecasts=forecasts)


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
    assert runner.main(job.args) == 0
    out = job.out
    summary = _verify(out)
    assert summary["complete"] and summary["failed_fits"] == ["fits/k0/A0/2011"]
    assert summary["counts"] == {"fits": 9, "paths": 7, "combos": 10, "forward": 6}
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
    assert len(common) >= 5
    for streams in common:
        for actual, expected in zip(streams, _crn(2010, 0, 6)[:3], strict=True):
            np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(job.log.shift[0][1], common[0][2])
    np.testing.assert_array_equal(job.log.shift[-2][1], _crn(2010, 1, 6)[2])
    for arm, weight in (("A2M_beta1", 1.), ("A2M_betamean", 0.5)):
        row = records.load(out / f"combos/k0/suspended/{arm}/2010.json")
        np.testing.assert_array_equal(row["beta_mean"], np.full((2, 4), weight))
        np.testing.assert_array_equal(row["beta_chol"], np.zeros((2, 4, 4)))
    child = np.random.SeedSequence([96, 2010, 0]).spawn(5)[4]
    np.testing.assert_array_equal(job.log.truncated[0], np.random.default_rng(child).random(3))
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
    for out, order in ((job.out, iter), (other, reversed)):
        monkeypatch.setattr(runner, "as_completed", lambda pending: order(list(pending)))
        runner.main([*job.args[:-1], str(out)])
    manifest = (job.out / "manifest.sha256").read_bytes()
    assert manifest == (other / "manifest.sha256").read_bytes()

    def unexpected(*args, **kwargs):
        pytest.fail("recomputed a sealed result")

    for module, functions in ((configs, ("data",)), (generator, ("crn", "paths", "forward")),
                              (job.combos, ("learn", "shift", "forward", "y_matrix")),
                              (records, ("write_array", "write"))):
        for function in functions:
            monkeypatch.setattr(module, function, unexpected)
    assert runner.main(job.args) == 0
    assert manifest == (job.out / "manifest.sha256").read_bytes()
    for name in ("fits/k0/A0/2011.npy", "paths/k0/A0/2010.pairs.npy", "paths/k0/A0/2010.means.npy",
                 "combos/k0/measured/A2/2010.npy", "forward/A0M.npy", "forward/A0-primary.npy",
                 "paths/k0/A0/2010.json", "arms.json"):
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
    runner.main([*job.args, "--doubled", "--cfg", "k0", "--arm", "A0"])
    doubled = _verify(job.out)
    assert summary["records"].items() <= doubled["records"].items()
    for origin, expected in [(2010, 64), (2013, 16)]:
        fit = records.load(job.out / f"fits/k0d/A0/{origin}.json")
        assert fit["kept"] == expected and fit["seed"] == seeds.arm_fit(origin, "A0")
        path = job.out / f"paths/k0d/A0/{origin}.pairs.npy"
        assert np.load(path).shape == (12, 2, 4, 2)
        assert np.load(job.out / f"combos/k0d/measured/A2/{origin}.npy").shape == (12, 2, 4, 2)
    assert not (job.out / "fits/k0d/A0M").exists()
    assert not (job.out / "paths/k0d/A0/2011.json").exists()
    for o, k, u, z, beta in job.log.streams:
        if len(u) == 12:
            for array, prefix in zip((u, z, beta), _crn(o, k, 6)[:3], strict=True):
                np.testing.assert_array_equal(array[:6], prefix)


def test_resume_partial_forward(job, monkeypatch):
    """Keep the first mapping after an interruption (REGISTRATION.md, Forward distributions)."""
    write = records.write

    def interrupt(path, row):
        if path.name == "A0-by_target_year.json":
            raise InterruptedError
        return write(path, row)

    with monkeypatch.context() as m:
        m.setattr(records, "write", interrupt)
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


def test_refuse_wrong_forward(job):
    """The previous fit's record cannot substitute a new seed or digest (REGISTRATION.md, Outputs)."""
    path = job.external.with_suffix(".json")
    record = json.loads(path.read_text())
    for key, value in (("seed", [97]), ("draws_sha256", "changed"), ("passed", False)):
        runs.write(path, {**record, key: value})
        with pytest.raises(ValueError, match="forward"):
            runner.main(job.args)
    runs.write(path, record)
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
