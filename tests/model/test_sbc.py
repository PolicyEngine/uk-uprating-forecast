"""Synthetic checks for REGISTRATION.md, Simulation-based calibration."""

import json
import os
import runpy
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import sbc as runner
from uprating_model import env, params, runs, sbc, seeds

S0 = np.array([1.8, 3.7])


@pytest.mark.parametrize("arm", sbc.ARMS)
def test_simulation_moments(arm):
    """Recover the lag equations and Student-t shock moments (REGISTRATION.md, Models)."""
    nu = 12
    theta = [0.4, -0.1, 0.2, 0.5, np.log(1.3), np.log(0.8), 0.35, np.log(nu - 2), 2, 4]
    if arm == "A0M":
        theta += [0.6, 0.8, 0.3, 0.7, np.log(0.7), np.log(1.1), -0.4]
    p = {k: v[0] for k, v in params.unpack(arm, [theta]).items()}
    data = sbc.simulate(arm, theta, 1993 + 100_000, S0, np.random.default_rng(50))
    years, s, z = data["years"], data["s"], data["z"]
    np.testing.assert_array_equal(s[0], S0)
    assert s.shape == (100_000, 2) and z.shape == (99_999, 2)
    assert data["z_o"].shape == (2,)
    np.testing.assert_allclose(s.mean(axis=0), p["m"], atol=0.04)
    x = s - p["m"]
    phi = np.linalg.lstsq(x[:-1], x[1:], rcond=None)[0].T
    np.testing.assert_allclose(phi, p["Phi"], atol=0.02)
    u = x[1:] - x[:-1] @ p["Phi"].T
    if arm == "A0":
        assert np.isnan(z).all() and np.isnan(data["z_o"]).all()
    else:
        assert np.isfinite(z[:, 0]).all() and np.isfinite(data["z_o"]).all()
        np.testing.assert_array_equal(np.isnan(z[:, 1]), years[1:] < 2002)
        observed = years[1:] >= 2002
        np.testing.assert_allclose(z[observed].mean(axis=0), p["m"], atol=0.04)
        lag = x[:-1][observed]
        reading = z[observed] - p["m"]
        psi = np.linalg.lstsq(lag, reading, rcond=None)[0]
        np.testing.assert_allclose(psi, np.diag(p["Psi"]), atol=0.02)
        v = reading - lag * p["Psi"]
        u = u[observed] - p["G"] * v
        np.testing.assert_allclose(np.cov(v.T), nu / (nu - 2) * p["Sigma_v"], atol=0.04)
        np.testing.assert_allclose(u.T @ v / len(u), 0, atol=0.025)

        # Whitened squared norms are independent chi-squares times the same w.
        # E[w²] / E[w]² = (nu - 2) / (nu - 4) within a year, 1 across years.
        a = (np.linalg.solve(p["L"], u.T) ** 2).sum(axis=0)
        b = (np.linalg.solve(p["Lv"], v.T) ** 2).sum(axis=0)
        denominator = a.mean() * b.mean()
        assert (a * b).mean() / denominator == pytest.approx(1.25, abs=0.08)
        assert (a[1:] * b[:-1]).mean() / denominator == pytest.approx(1, abs=0.06)
    np.testing.assert_allclose(np.cov(u.T), nu / (nu - 2) * p["Sigma"], atol=0.04)


def test_readings_and_origin_in_draw_order():
    """Check latent early earnings shocks and the fresh origin scale (REGISTRATION.md, Models)."""
    rng = np.random.default_rng(19)
    theta = params.prior_draw("A0M", rng, 1)[0]
    p = {k: v[0] for k, v in params.unpack("A0M", theta[None, :]).items()}
    data = sbc.simulate("A0M", theta, 2003, S0, np.random.default_rng(32))
    np.testing.assert_array_equal(data["years"], np.arange(1993, 2003))
    rng = np.random.default_rng(32)
    for i, year in enumerate(range(1994, 2004)):
        scale = np.sqrt(p["nu"] / rng.chisquare(p["nu"]))
        lag = data["s"][i] - p["m"]
        if year < 2003:
            u = scale * (p["L"] @ rng.standard_normal(2))
        v = scale * (p["Lv"] @ rng.standard_normal(2))
        z = p["m"] + p["Psi"] * lag + v
        if year == 2003:
            np.testing.assert_allclose(data["z_o"], z)
        else:
            if year < 2002:
                z[1] = np.nan
            np.testing.assert_allclose(data["z"][i], z)
            s = p["m"] + p["Phi"] @ lag + p["G"] * v + u
            np.testing.assert_allclose(data["s"][i + 1], s)


@pytest.mark.parametrize("first,second,miss", [
    (99, None, False), (98, 99, False), (98, 90, True), (98, np.nan, True),
])
def test_streams_and_ess_rerun(monkeypatch, first, second, miss):
    """Check each child stream on both runs (REGISTRATION.md, Software and seeds)."""
    arm, origin = "A0M", 2004
    seed = [20261204, 1, origin, 17, 1]
    theta_ss, data_ss, fit_ss = np.random.SeedSequence(seed).spawn(3)
    truth = params.prior_draw(arm, np.random.default_rng(theta_ss), 1)[0]
    expected = sbc.simulate(arm, truth, origin, S0, np.random.default_rng(data_ss))
    start_ss, *chains = fit_ss.spawn(5)
    starts = params.prior_draw(arm, np.random.default_rng(start_ss), 4)
    calls = []
    simulate = sbc.simulate

    def check_history(arm, theta, origin, s0, rng):
        np.testing.assert_array_equal(theta, truth)
        data = simulate(arm, theta, origin, s0, rng)
        for k in ("s", "z", "z_o"):
            np.testing.assert_array_equal(data[k], expected[k])
        return data

    def run(logpost, initial, chain_rngs, adapt, kept, thin):
        calls.append((adapt, kept, thin))
        np.testing.assert_array_equal(initial, starts)
        for rng, child in zip(chain_rngs, chains, strict=True):
            np.testing.assert_array_equal(rng.random(10), np.random.default_rng(child).random(10))
        draws = np.broadcast_to(initial[:, None, :], (4, 25, len(truth)))
        return SimpleNamespace(draws=draws, kept=kept, accept=np.full(4, 0.1))

    def diagnostics(draws, names):
        assert draws.shape == (4, 25, 17)
        bulk = first if len(calls) == 1 else second
        return {k: {"ess_bulk": bulk if k == names[-1] else 150} for k in names}

    monkeypatch.setattr(sbc, "simulate", check_history)
    monkeypatch.setattr(sbc.sampler, "run", run)
    monkeypatch.setattr(sbc.diagnostics, "diagnostics", diagnostics)
    record = sbc.replication(arm, origin, 17, S0, attempt=1)
    assert calls == [(5000, 25000, 1)] + ([(5000, 100000, 1)] if second else [])
    assert record["seed"] == seed and record["attempt"] == 1
    assert record["rerun"] is (second is not None)
    assert record["miss"] is miss
    assert record["retained"] == 100 and len(record["ranks"]) == 17
    if second is not None:
        assert record["initial_ess_bulk"]["z_rho_v"] == first
        assert record["ess_bulk"]["z_rho_v"] == (second if np.isfinite(second) else None)


def test_ranks_and_bins():
    """Check rejection, spacing and strict comparisons (REGISTRATION.md, Checks before any fit)."""
    draws = np.zeros((4, 50, 10))
    draws[:, :, 4:] = np.arange(200).reshape(4, 50, 1)
    draws[0, :2, 0] = [0.98, -1]
    # Surviving indices 2..199, hence selected indices 2, 4, ..., 198.
    truth = np.array([0, 0, 0, 0, 2, 10, 12, 190, 192, 199])
    ranks, retained = sbc.ranks("A0", truth, draws)
    assert retained == 198
    assert list(ranks.values()) == [0, 0, 0, 0, 0, 4, 5, 94, 95, 99]
    for rank in range(100):
        counts = sbc.histogram([rank])["histogram"]
        assert sum(counts) == 1 and counts[rank // 5] == 1
    for invalid in (-1, 100):
        with pytest.raises(ValueError, match="ranks"):
            sbc.histogram([invalid])
    draws[:, :, 0] = 1
    with pytest.raises(ValueError, match="no retained draws"):
        sbc.ranks("A0", truth, draws)


def test_gate_includes_misses():
    """Check all 200 ranks including a second ESS miss (REGISTRATION.md, Checks before any fit)."""
    names = params.names("A0")
    rows = [
        {"replication": r, "rerun": False, "ess_bulk": dict.fromkeys(names, 99),
         "ranks": dict.fromkeys(names, r % 100)}
        for r in range(200)
    ]
    uniform = sbc.gate("A0", rows)
    assert uniform["passed"] and uniform["tolerance"]["min_p_value"] == 0.01 / 54
    assert uniform["parameters"]["m_e"] == {"histogram": [10] * 20, "chi2": 0, "p_value": 1}
    rows[1]["rerun"] = True
    rows[1]["ess_bulk"]["phi_ec"] = 98.99
    miss = sbc.gate("A0", rows)
    assert not miss["passed"] and miss["misses"] == miss["reruns"] == [1]
    assert miss["parameters"] == uniform["parameters"]
    rows[1]["ess_bulk"]["phi_ec"] = 99
    for row in rows:
        row["ranks"]["m_e"] = 99
    skew = sbc.gate("A0", rows)
    assert not skew["passed"] and skew["misses"] == []
    assert skew["parameters"]["m_e"]["chi2"] == 3800
    assert skew["worst"] < 0.01 / 54
    del rows[1]["ess_bulk"]["m_e"]
    with pytest.raises(ValueError, match="bulk ESS"):
        sbc.gate("A0", rows)


@pytest.fixture
def workers(monkeypatch):
    """Keep synthetic CLI tests in one process (REGISTRATION.md, Checks before any fit)."""
    sizes = []

    def pool(max_workers, mp_context, initializer, initargs):
        assert mp_context.get_start_method() == "spawn"
        assert initializer is env.check_worker
        initializer(*initargs)
        sizes.append(max_workers)
        return ThreadPoolExecutor(max_workers=1)

    monkeypatch.setattr(runner, "ProcessPoolExecutor", pool)
    monkeypatch.setattr(runner, "_initial", lambda origin: S0)
    monkeypatch.setattr(sbc, "ORIGINS", (2004, 2005))
    return sizes


def _provenance(code, digest=None):
    """A run record with real digests unless one is given (REGISTRATION.md, On failure)."""
    return {"code": {"commit": code, "digest": digest or env.code_digest(runner.ROOT)},
            "inputs": {"digest": env.inputs_digest(runner.ROOT)},
            "conditioning": {str(o): S0.tolist() for o in sbc.ORIGINS}}


def test_two_short_fits_and_resume(tmp_path, monkeypatch, workers):
    """Run the sampler, save checkpoints and resume (REGISTRATION.md, Outputs)."""
    out = tmp_path / "replications"
    summary = tmp_path / "sbc.json"
    monkeypatch.setattr(runner, "OUT", summary)
    tl = {"file": str(tmp_path), "head": "abc", "module": "src/triple_lock/__init__.py"}
    monkeypatch.setattr(runner.env, "check_triple_lock", lambda: tl)
    revision = "abc"
    monkeypatch.setattr(runner.subprocess, "check_output",
                        lambda cmd, **kwargs: revision if cmd[1] == "rev-parse" else "")
    monkeypatch.setattr(sbc, "ADAPT", 100)
    monkeypatch.setattr(sbc, "KEPT", 200)
    replication = sbc.replication
    calls = []

    def short_fit(arm, origin, r, s0, attempt):
        calls.append(r)
        return replication(arm, origin, r, s0, attempt, adapt=sbc.ADAPT, kept=sbc.KEPT)

    monkeypatch.setattr(sbc, "replication", short_fit)
    argv = ["--out", str(out), "--arms", "A0M", "--origins", "2004", "--reps"]
    runner.main([*argv, "1"])
    assert calls == [0]
    # Fits from other code, other inputs or another conditioning pair are never
    # reused, even at the same commit with the same recorded tree status.
    digest = runner.env.code_digest
    for name, value in (("code_digest", lambda root: "0" * 64), ("inputs_digest", lambda root: "1" * 64),
                        ("check_triple_lock", lambda: dict(tl, module="elsewhere/triple_lock/__init__.py"))):
        with monkeypatch.context() as m:
            m.setattr(runner.env, name, value)
            with pytest.raises(ValueError, match="provenance"):
                runner.main([*argv, "2"])
    with monkeypatch.context() as m:
        m.setattr(runner, "_initial", lambda origin: S0 + 1e-9)
        with pytest.raises(ValueError, match="provenance"):
            runner.main([*argv, "2"])
    assert calls == [0] and runner.env.code_digest is digest
    # A new commit that changes no fitting code or input resumes the same fits.
    revision = "def"
    # An interrupted write must not count as a completed replication.
    (out / "A0M-2004-1-a0.json.tmp").write_text("{", encoding="utf-8")
    status = runner.main([*argv, "2"])
    assert calls == [0, 1] and workers == [1, 1]
    assert len(list(out.glob("*-a0.json"))) == 2
    # A subset never writes the registered record.
    assert not summary.exists()
    summary = out / "summary.json"
    for r in range(2):
        row = json.loads((out / f"A0M-2004-{r}-a0.json").read_text(encoding="utf-8"))
        assert row["seed"] == [20261204, 1, 2004, r, 0]
        assert len(row["accept"]) == 4 and row["retained"] <= 4 * row["kept"]
        assert row["kept"] == (800 if row["rerun"] else 200)
        assert row["ranks"].keys() == row["ess_bulk"].keys() == set(params.names("A0M"))
        assert "draws" not in row and "theta" not in row
    before = summary.read_text(encoding="utf-8")
    assert str(tmp_path) not in before
    report = json.loads(before)
    assert not report["complete"] and report["passed"] is None
    assert report["provenance"]["code"]["commit"] == "def"
    assert len(report["provenance"]["code"]["digest"]) == 64
    assert report["provenance"]["conditioning"]["2004"] == S0.tolist()
    assert report["attempts"] == [{k: report[k] for k in ("attempt", "complete", "passed", "groups")}]
    assert set(report["provenance"]["software"]) == {"python", "numpy", "scipy"}
    group = report["groups"]["A0M/2004"]
    assert status == int(not group["passed"])
    assert all(sum(p["histogram"]) == 2 for p in group["parameters"].values())
    runner.main([*argv, "2"])
    assert calls == [0, 1] and workers == [1, 1]
    assert summary.read_text(encoding="utf-8") == before
    path = out / "A0M-2004-1-a0.json"
    with pytest.raises(ValueError, match="wrong SBC replication"):
        runner._read(path, "A0M", 2004, 1, 1)
    monkeypatch.setattr(sbc, "KEPT", 25_000)
    with pytest.raises(ValueError, match="chain lengths"):
        runner._read(path, "A0M", 2004, 1, 0)


def test_full_gate_progress_and_worker_cap(tmp_path, monkeypatch, workers, capsys):
    """Exercise all 54 histograms using fake ranks (REGISTRATION.md, Checks before any fit)."""
    def uniform(arm, origin, r, s0, attempt):
        assert attempt == 0
        names = params.names(arm)
        return {
            "arm": arm, "origin": origin, "replication": r, "rerun": r == 10,
            "ranks": dict.fromkeys(names, r % 100), "ess_bulk": dict.fromkeys(names, 99),
        }

    monkeypatch.setattr(sbc, "replication", uniform)
    monkeypatch.setattr(runner, "_write", lambda path, row: None)
    argv = ["--out", str(tmp_path)]
    assert runner._arguments(argv).workers == 4
    assert runner._arguments([*argv, "--workers", "2"]).workers == 2
    args = runner._arguments([*argv, "--workers", "12"])
    report = runner._run(args, _provenance("abc"))
    assert workers == [4]
    assert report["complete"] and report["passed"]
    assert sum(len(g["parameters"]) for g in report["groups"].values()) == 54
    progress = capsys.readouterr().out.splitlines()
    for arm in sbc.ARMS:
        for origin in sbc.ORIGINS:
            assert report["groups"][f"{arm}/{origin}"]["reruns"] == [10]
            for n in range(20, 201, 20):
                assert f"{arm} {origin}  {n}/200" in progress


def test_worker_thread_limits(monkeypatch):
    """Check worker startup overrides inherited values (REGISTRATION.md, Software and seeds)."""
    variables = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    for name in variables:
        monkeypatch.setenv(name, "8")
    runpy.run_path(runner.__file__, run_name="__mp_main__")
    assert all(os.environ[name] == "1" for name in variables)


def test_attempt_one_needs_a_complete_failed_attempt_zero(tmp_path, monkeypatch, workers):
    """One registered rerun, with both runs reported (REGISTRATION.md, On failure)."""
    state = {"skew": True}

    def fake(arm, origin, r, s0, attempt):
        names = params.names(arm)
        skew = state["skew"] and attempt == 0 and arm == "A0"
        return {
            "arm": arm, "origin": origin, "replication": r, "attempt": attempt,
            "seed": seeds.sbc(arm, origin, r, attempt), "adapt": sbc.ADAPT, "kept": sbc.KEPT,
            "thin": 1, "rerun": False, "miss": False,
            "ranks": dict.fromkeys(names, 99 if skew else r % 100),
            "ess_bulk": dict.fromkeys(names, 99),
        }

    monkeypatch.setattr(sbc, "replication", fake)
    out = tmp_path / "reps"
    argv = ["--out", str(out)]
    one, two = _provenance("abc"), _provenance("abc", "0" * 64)
    with pytest.raises(ValueError, match="complete attempt 0"):
        runner._run(runner._arguments([*argv, "--attempt", "1"]), one)
    with pytest.raises(ValueError, match="whole check"):
        runner._run(runner._arguments([*argv, "--attempt", "1", "--reps", "5"]), one)
    first = runner._run(runner._arguments(argv), one)
    assert first["complete"] and first["passed"] is False
    with pytest.raises(ValueError, match="provenance"):
        runner._run(runner._arguments([*argv, "--attempt", "1"]), two)
    second = runner._run(runner._arguments([*argv, "--attempt", "1"]), one)
    assert second["passed"] and [a["attempt"] for a in second["attempts"]] == [0, 1]
    assert second["attempts"][0]["passed"] is False and second["attempts"][1]["passed"]
    # Once attempt 1 has started, a default run cannot overwrite the record of both.
    for extra in ([], ["--arms", "A0"]):
        with pytest.raises(ValueError, match="attempt 1 has started"):
            runner._run(runner._arguments([*argv, *extra]), one)
    assert runner._run(runner._arguments([*argv, "--attempt", "1"]), one)["attempts"] == second["attempts"]
    state["skew"] = False
    passed = tmp_path / "passed"
    assert runner._run(runner._arguments(["--out", str(passed)]), one)["passed"]
    with pytest.raises(ValueError, match="nothing to rerun"):
        runner._run(runner._arguments(["--out", str(passed), "--attempt", "1"]), one)


def test_no_retained_draw_is_a_miss_not_a_crash(monkeypatch):
    """No replication is dropped (REGISTRATION.md, Checks before any fit)."""
    names = params.names("A0")

    class Fit:
        def __init__(self, kept):
            self.kept = kept
            self.draws = np.zeros((4, 5, len(names)))
            self.draws[:, :, 0] = 1.0  # every draw has spectral radius 1
            self.accept = np.full(4, 0.2)

    calls = []

    def fit(arm, origin, s0, seed, adapt, kept):
        calls.append(kept)
        return np.zeros(len(names)), Fit(kept), dict.fromkeys(names, 500.0)

    monkeypatch.setattr(sbc, "_fit", fit)
    # Only a bulk-ESS miss reruns; a fit with no retained draw is kept as a miss.
    row = sbc.replication("A0", 2010, 3, S0)
    assert calls == [sbc.KEPT]
    assert not row["rerun"] and row["miss"] and row["ranks"] is None and row["retained"] == 0
    good = {"replication": 0, "rerun": False, "ess_bulk": dict.fromkeys(names, 500.0),
            "ranks": dict.fromkeys(names, 50)}
    result = sbc.gate("A0", [good, {**row, "replication": 1}])
    assert not result["passed"] and result["misses"] == [1] and result["ranked"] == 1
    # No shortened histogram stands in for the registered 200-replication test.
    assert result["parameters"] == {} and result["worst"] is None


def test_validation_retry_files_do_not_count_as_sbc_attempts(tmp_path):
    (tmp_path / "1-2010-a1.json").write_text("{}")
    assert not runner._attempt_one_started(tmp_path)
    (tmp_path / "A0M-2010-3-a1.json").write_text("{}")
    assert runner._attempt_one_started(tmp_path)


def test_record_keeps_both_attempts_across_directories(tmp_path, monkeypatch, workers):
    """The record reports both runs (REGISTRATION.md, On failure)."""
    state = {"skew": True}

    calls = []

    def fake(arm, origin, r, s0, attempt):
        calls.append((arm, origin, r, attempt))
        names = params.names(arm)
        skew = state["skew"] and attempt == 0 and arm == "A0"
        return {
            "arm": arm, "origin": origin, "replication": r, "attempt": attempt,
            "seed": seeds.sbc(arm, origin, r, attempt), "adapt": sbc.ADAPT, "kept": sbc.KEPT,
            "thin": 1, "rerun": False, "miss": False,
            "ranks": dict.fromkeys(names, 99 if skew else r % 100),
            "ess_bulk": dict.fromkeys(names, 99),
        }

    monkeypatch.setattr(sbc, "replication", fake)
    monkeypatch.setattr(runner, "_provenance", lambda: _provenance("abc"))
    monkeypatch.setattr(runner, "OUT", tmp_path / "sbc.json")
    a = ["--out", str(tmp_path / "a")]
    assert runner.main(a) == 1
    assert runner.main([*a, "--attempt", "1"]) == 0
    both = runner.OUT.read_bytes()
    assert [x["attempt"] for x in json.loads(both)["attempts"]] == [0, 1]
    # Same code and inputs in a fresh directory: its attempt 0 cannot replace the record.
    with pytest.raises(ValueError, match="another checkpoint directory"):
        runner.main(["--out", str(tmp_path / "b")])
    assert runner.OUT.read_bytes() == both
    # Nor can a commit that changes no fitting code or input.
    with monkeypatch.context() as m:
        m.setattr(runner, "_provenance", lambda: _provenance("def"))
        with pytest.raises(ValueError, match="another checkpoint directory"):
            runner.main(["--out", str(tmp_path / "b")])
    assert runner.OUT.read_bytes() == both
    # A subset reports in its own directory.
    runner.main(["--out", str(tmp_path / "c"), "--arms", "A0"])
    assert runner.OUT.read_bytes() == both and (tmp_path / "c" / "summary.json").exists()
    # A directory holding another runner's fits, or with no marker, is refused before any fit.
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "1-2010-a0.json").write_text("{}")
    with pytest.raises(ValueError, match="not empty"):
        runner.main(["--out", str(tmp_path / "d")])
    with pytest.raises(ValueError, match="outside src/"):
        runner.main(["--out", str(runner.ROOT / "src" / "reps")])
    assert not (runner.ROOT / "src" / "reps").exists()


def test_directories_refuse_other_runners_and_identities_before_fitting(tmp_path, monkeypatch, workers):
    """After a correction every check reruns (REGISTRATION.md, On failure)."""
    calls = []

    def fake(arm, origin, r, s0, attempt):
        calls.append(arm)
        names = params.names(arm)
        return {"arm": arm, "origin": origin, "replication": r, "attempt": attempt,
                "seed": seeds.sbc(arm, origin, r, attempt), "adapt": sbc.ADAPT, "kept": sbc.KEPT,
                "thin": 1, "rerun": False, "miss": False, "ranks": dict.fromkeys(names, r % 100),
                "ess_bulk": dict.fromkeys(names, 99)}

    monkeypatch.setattr(sbc, "replication", fake)
    monkeypatch.setattr(runner, "_provenance", lambda: _provenance("abc"))
    small = ["--reps", "2"]
    # A directory marked by the validation runner, with the same identity.
    foreign = tmp_path / "foreign"
    runs.claim(foreign, "validation", _provenance("abc"), runner.ROOT)
    with pytest.raises(ValueError, match="validation runner"):
        runner.main(["--out", str(foreign), *small])
    # Disjoint subsets either side of a code change.
    mixed = tmp_path / "mixed"
    runner.main(["--out", str(mixed), "--arms", "A0", *small])
    fitted = len(calls)
    monkeypatch.setattr(runner, "_provenance", lambda: _provenance("abc", "0" * 64))
    with pytest.raises(ValueError, match="provenance changed"):
        runner.main(["--out", str(mixed), "--arms", "A0M", *small])
    assert fitted == 4 and len(calls) == fitted and workers == [4]  # one pool, the first run's
