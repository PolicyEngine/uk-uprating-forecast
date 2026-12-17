"""Synthetic runner checks (REGISTRATION.md, Power simulation)."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from time import perf_counter

import numpy as np
import pytest

from scripts import fit_forward
from scripts import power as runner
from uprating_model import arms, diagnostics, env, frozen, inference, inputs, params, power, runs, seeds


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _row(path):
    """One replication from a one-replication checkpoint."""
    rows = runner.load(path)
    assert len(rows) == 1
    return rows[0]


def _synthetic(directory, offset=0.0):
    """Write tiny synthetic chains with one unstable row (REGISTRATION.md, Models)."""
    directory.mkdir(exist_ok=True)
    theta = [0.5, 0.1, -0.1, 0.4, 0.1, -0.1, 0.25, np.log(8), 2.0, 4.0,
             0.7, 0.6, 0.5, 0.6, -0.2, 0.1, -0.3]
    draws = np.random.default_rng(93).normal(theta, 0.02, (4, 2, 17))
    draws[0, 0, :4] = [1.0, 0.0, 0.0, 0.5]
    draws[1, 0, 8] += offset
    path = directory / "forward-A0M.npy"
    np.save(path, draws, allow_pickle=False)
    runs.write(path.with_suffix(".json"), {
        "passed": True, "usable": True, "draws_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "s1993": [1.4, 3.6], "parameters": params.names("A0M"), "retained": 7,
        "seed": seeds.arm_fit(2026, "A0M", 0), "provenance": fit_forward._provenance(),
    })


@pytest.fixture
def job(tmp_path, monkeypatch):
    """Use one process and unregistered streams (REGISTRATION.md, Software and seeds)."""
    forward, out = tmp_path / "forward", tmp_path / "out"
    monkeypatch.setattr(env, "inputs_digest", lambda root: "synthetic")
    monkeypatch.setattr(inputs, "arm_data", lambda origin, vintage, forward=False, **k: {
        "s": np.array([[1.4, 3.6], [1.5, 3.7]])})
    monkeypatch.setattr(env, "check_triple_lock", lambda: {"head": "test", "module": "test"})
    monkeypatch.setattr(seeds, "lambda_search", lambda g, r: [94, g, r])
    monkeypatch.setattr(seeds, "power", lambda s, r: [95, s, r])
    monkeypatch.setattr(seeds, "permutation", lambda j: [96, j])
    monkeypatch.setattr(seeds, "all_registered", lambda: [[94, 0, 0], [95, 0, 0]])
    monkeypatch.setattr(seeds, "arm_fit", lambda origin, arm, k=0, s=None: [93, origin, 1, k])
    monkeypatch.setattr(runner, "SEARCH_REPS", 6)
    monkeypatch.setattr(runner, "SCENARIO_REPS", 4)
    monkeypatch.setattr(runner, "CHECK_REPS", 2)
    monkeypatch.setattr(runner, "CHUNK", 1)
    monkeypatch.setattr(power, "N_DRAWS", 100)
    monkeypatch.setattr(power, "LAPLACE_DRAWS", 20)
    monkeypatch.setattr(power, "MCMC_DRAWS", 10)

    def pool(max_workers, mp_context, initializer, initargs):
        assert max_workers == 4 and mp_context.get_start_method() == "spawn"
        assert initializer is env.check_worker
        initializer(*initargs)
        return ThreadPoolExecutor(max_workers=1)

    monkeypatch.setattr(runner, "ProcessPoolExecutor", pool)
    _synthetic(forward)
    return forward, out, ["--forward", str(forward), "--out", str(out), "--workers", "8"]


def test_real_search_step_and_short_check(job, monkeypatch):
    """Time replay, scoring and a short four-chain check (REGISTRATION.md, Plug-in check)."""
    directory, out, _ = job
    forward, provenance = runner._forward(directory)
    run = runs.claim(out, "power", provenance, runner.ROOT)
    monkeypatch.setattr(runner, "SEARCH_REPS", 2)
    mode = power._mode
    monkeypatch.setattr(power, "_mode", lambda data, starts: mode(data, starts[:1]))
    monkeypatch.setattr(arms, "fit", partial(arms.fit, adapt=60, kept=32, thin=2))
    # Such short chains cannot reach ESS 1,000. Exercise all 13 path calculations.
    monkeypatch.setattr(diagnostics, "convergence_gate", lambda diag, rates: True)
    with ThreadPoolExecutor(max_workers=1) as executor:
        task = runner._Run(out, run, provenance, forward, executor)
        task._rows("search", 0, 2)
        plugin = task._rows("scenario", 3, 1, "oracle", 0.25)
        monkeypatch.setattr(power, "_mode", lambda *a: pytest.fail("unexpected refit"))

        def first_step(evaluate, target):
            evaluate(0.0, 1.0, 0.0)
            raise InterruptedError

        monkeypatch.setattr(runner, "_bisect", first_step)
        start = perf_counter()
        with pytest.raises(InterruptedError):
            task.search(0)
        print(f"phase 1 step (2 replications) {perf_counter() - start:.6f} s")
        log = _read(out / "search-0.json")
        assert len(log["steps"]) == 1 and np.isfinite(log["steps"][0]["value"])
        assert log["modes"]["count"] == 26
        block = {"scenarios": {3: {"form": "oracle", "lambda": 0.25}},
                 "calibration": {"test_b": {"kappa": 1.0}}}
        start = perf_counter()
        checked = task.check(3, block, plugin)
        print(f"phase 6 replication {perf_counter() - start:.6f} s")
        assert checked["nominal"]["test_b"]["excluded"] == 0
        record = _row(out / "check-3" / "0.json")
        assert record["seed"] == [95, 3, 0] and "draws" not in record
        assert len(record["fits"]) == 13 and all(f["passed"] for f in record["fits"].values())
        assert np.isfinite(record["delta"]).all()
        assert plugin[0]["delta_bar"] == plugin[0]["statistics"]["test_b"]["statistic"]


@pytest.fixture
def controlled(monkeypatch):
    """Give each phase predictable roots, misses and failures (REGISTRATION.md, Power simulation)."""
    fitted, evaluated, checked = [], [], []

    class Synthetic:
        def __init__(self, seed, pool, s1993, modes=None):
            assert seed[0] in (94, 95) and len(pool) == 7
            np.testing.assert_array_equal(s1993, [1.4, 3.6])
            self.seed = seed
            if modes is None:
                fitted.append(seed)
            else:
                assert modes == [seed]
            self.replay = modes is not None

        def record(self):
            info = {int(o): {"success": None if self.replay else i != 0,
                             "spectral_radius": 0.98 if i == 1 else 0.7,
                             "laplace_kept": 5 + i, "laplace_blocks": {3: 2, 5: 20}.get(i, 1),
                             "laplace_uncut": i == 5, "hessian_floored": i == 2}
                    for i, o in enumerate(inference.ORIGINS)}
            return {"seed": self.seed, "index": 0, "modes": [self.seed], "mode_info": info}

        def evaluate(self, form, lam, iid=False):
            source, group, r = self.seed
            if source == 94:
                assert self.replay and form == "base"
            else:
                assert form == power.SCENARIOS[group][0]
            evaluated.append((self.seed, lam, iid))
            base = np.full(52, 1.0 + r)
            # The 10% gain is reached only under iid errors.
            delta = base * (0.25 if iid else 0.12) * (0.271 + 0.07 * iid - lam)
            delta += 0.01 * np.sin(np.arange(52)) + 0.002 * r
            return {"delta": delta, "base": base}

    def check(rep, form, lam):
        checked.append((rep.seed, form, lam))
        assert rep.replay and rep.seed[0] == 95
        # Origin 2010 alone supplies 2011. Losing 2011's origin loses no year.
        missing = 2010 + rep.seed[2]
        delta = np.cos(np.arange(52) / 5.0)
        delta[inference.CELLS[:, 0] == missing] = np.nan
        fits = {int(o): {"passed": bool(o != missing), "rerun": bool(o == missing),
                         "accept": [0.25] * 4} for o in inference.ORIGINS}
        return {"delta": delta, "fits": fits}

    monkeypatch.setattr(power, "Replication", Synthetic)
    monkeypatch.setattr(power, "mcmc_check", check)
    return fitted, evaluated, checked


def test_resume_search_scenario_and_all_phases(job, controlled, monkeypatch):
    """Interrupt parent writes and compare to an independent run (REGISTRATION.md, Outputs)."""
    directory, out, argv = job
    fitted, evaluated, checked = controlled
    write = runs.write
    writes = []

    def interrupt(path, record):
        writes.append(path)
        write(path, record)
        if path == out / "search-0.json" and len(record["steps"]) == 4:
            raise InterruptedError
        if path.parent == out / "scenario-0" and len(list(path.parent.glob("*.json"))) == 2:
            raise InterruptedError

    with monkeypatch.context() as m:
        m.setattr(runs, "write", interrupt)
        with pytest.raises(InterruptedError):
            runner.main(argv)
        log = _read(out / "search-0.json")
        assert len(log["steps"]) == 4 and len(evaluated) == 4 * 6
        with pytest.raises(InterruptedError):
            runner.main(argv)
        saved = list((out / "scenario-0").glob("*.json"))
        assert len(saved) == 2
    assert all(p.is_relative_to(out) for p in writes)
    assert not (out / "power.json").exists()
    log = _read(out / "search-0.json")
    assert len(log["steps"]) == 12
    assert [lam for (root, _, r), lam, _ in evaluated if root == 94 and r == 0] == [
        step["lambda"] for step in log["steps"]]
    clean = out.parent / "clean"
    assert runner.main([*argv, "--out", str(clean), "--stop-after", "1"]) == 0
    ref = _read(clean / "search-0.json")
    assert ref["lambda"].hex() == log["lambda"].hex() and ref["steps"] == log["steps"]
    assert not (clean / "scenario-0").exists()
    fitted.clear()
    evaluated.clear()
    assert runner.main([*argv, "--stop-after", "2"]) == 0
    assert sorted(seed[2] for seed in fitted) == sorted(set(range(4)) - {int(p.stem) for p in saved})
    assert (out / "calibration.json").exists() and not (out / "search-1").exists()
    fitted.clear()
    assert runner.main(argv) == 0
    summary = _read(out / "power.json")
    assert summary["complete"] and summary["run"] == _read(out / "RUN.json")["run"]
    assert summary["provenance"]["inputs"]["frozen"] == frozen.FROZEN
    assert summary["provenance"]["inputs"]["pool_size"] == 7
    assert summary["provenance"]["inputs"]["forward_sha256"] == _read(
        directory / "forward-A0M.json")["draws_sha256"]
    assert sorted(fitted) == sorted(
        [[94, g, r] for g in range(1, 5) for r in range(6)]
        + [[95, s, r] for s in range(1, 9) for r in range(4)])
    assert summary["scenarios"]["8"]["status"] == "not reached in [0, 1]"
    assert summary["scenarios"]["8"]["end_values"] == summary["searches"]["4"]["end_values"]
    assert not (out / "scenario-8").exists()
    assert summary["iid"]["scenarios"]["8"]["replications"] == 4
    assert summary["iid"]["searches"]["0"]["lambda"] != log["lambda"]
    assert summary["searches"]["0"]["modes"] == {
        "count": 78, "optimiser_misses": 6, "spectral_radius_ge_098": 6,
        "laplace_kept_min": 5, "laplace_kept_median": 11, "laplace_extended": 12,
        "laplace_blocks_max": 20, "laplace_uncut": 6, "hessian_floored": 6,
    }
    for block, root in ((summary, out), (summary["iid"], out / "iid")):
        null = [_row(root / "scenario-0" / f"{r}.json") for r in range(4)]
        for name in inference.SUBSETS:
            stats = [r["statistics"][name] for r in null]
            x = np.array([s["statistic"] for s in stats])
            centre = 0.0 if name == "test_b" else x.mean()
            expected, shares = inference.critical_value(x, [s["se"] for s in stats], 2, centre)
            assert block["calibration"][name] == {
                "centre": centre, "c_star": expected, "kappa": inference.kappa(expected, 2),
                "nominal_shares": shares,
            }
        scenario = block["scenarios"]["5"]
        assert scenario["lambda"] == block["searches"]["1"]["lambda"]
        assert scenario["modes"]["optimiser_misses"] == 4
        assert scenario["mean_gain_percent"] == pytest.approx(1, abs=0.15)
        assert scenario["nominal"]["kappa"] == 1
        kappa = block["calibration"]["test_b"]["kappa"]
        assert scenario["calibrated"]["kappa"] == kappa
        assert block["scenarios"]["0"]["calibrated"]["test_b"]["shares"]["improves"]["share"] == 0
        rows = [_row(root / "scenario-5" / f"{r}.json") for r in range(4)]
        intervals = [inference.summary(row["delta"], kappa=kappa) for row in rows]
        x = [s["statistic"] for s in intervals]
        assert scenario["calibrated"]["test_b"] == {
            "mean": np.mean(x), "mc_se": np.std(x, ddof=1) / 2,
            "shares": inference.shares([s["verdict"] for s in intervals]),
            "coverage": inference.coverage([s["low"] for s in intervals],
                                           [s["high"] for s in intervals], np.mean(x)),
        }
    assert set(summary["checks"]) == {"0", "3"}
    null_lambda = summary["searches"]["0"]["lambda"]
    assert checked == [([95, 0, 0], "base", null_lambda), ([95, 0, 1], "base", null_lambda),
                       ([95, 3, 0], "oracle", 0.25), ([95, 3, 1], "oracle", 0.25)]
    check = summary["checks"]["0"]
    assert not check["fits"][0]["2010"]["passed"] and check["fits"][0]["2010"]["rerun"]
    b = check["nominal"]["test_b"]
    assert b["excluded"] == 1 and b["excluded_replications"] == [0]
    assert b["width_ratios"] == [None, b["median_width_ratio"]]
    assert check["calibrated"]["test_a"]["excluded"] == 0
    assert check["nominal"]["test_b_ex_2021_23"]["excluded"] == 1
    ok = inference.CELLS[:, 0] != 2011
    s = inference.summary(np.cos(np.arange(52) / 5.0), subset=ok)
    p = _row(out / "scenario-0/1.json")["statistics"]["test_b"]
    assert b["mean_delta"] == s["statistic"]
    assert b["median_width_ratio"] == (s["high"] - s["low"]) / (p["high"] - p["low"])
    assert b["agreement"] == float(p["verdict"] == s["verdict"])
    monkeypatch.setattr(power, "Replication", lambda *a, **k: pytest.fail("unexpected work"))
    assert runner.main(argv) == 0
    assert _read(out / "power.json") == summary


def test_unreachable_null_keeps_independent_results(job, controlled, monkeypatch):
    """Leave calibration unavailable when the null has no root (REGISTRATION.md, Calibration rule)."""
    _, out, argv = job
    value = runner._value

    def without_null(executor, forward, rows, g, lam, iid):
        if g == 0 and not iid:
            return 1.0 + lam
        return value(executor, forward, rows, g, lam, iid)

    monkeypatch.setattr(runner, "_value", without_null)
    assert runner.main(argv) == 0
    summary = _read(out / "power.json")
    assert summary["scenarios"]["0"]["end_values"] == [1.0, 2.0]
    assert summary["calibration"] is None and not (out / "scenario-0").exists()
    assert summary["scenarios"]["3"]["calibrated"] is None
    assert summary["checks"]["0"]["status"] == runner.UNREACHED
    assert summary["checks"]["3"]["nominal"]["test_b"]["excluded"] == 1
    assert summary["iid"]["calibration"]["test_b"]["kappa"] >= 1


def test_forward_checks_and_checkpoint_identity(job, controlled, monkeypatch):
    """Refuse changed draws, conditioning, code and misfiled records (REGISTRATION.md, On failure)."""
    directory, out, argv = job
    path = directory / "forward-A0M.json"
    original = _read(path)
    old = {**original["provenance"], "inputs": {"digest": "an older input set"}}
    without = {k: v for k, v in original.items() if k != "usable"}
    runs.write(path, without)
    with pytest.raises(ValueError, match="gate"):
        runner.main(argv)
    for change, error in (({"passed": False}, "gate"), ({"usable": False}, "gate"),
                          ({"s1993": [1.3, 3.6]}, r"s\(1993\)"),
                          ({"draws_sha256": "wrong"}, "SHA-256"), ({"retained": 8}, "retained"),
                          ({"seed": [93, 2026, 1, 1]}, "seed"), ({"provenance": old}, "provenance differs")):
        runs.write(path, {**original, **change})
        with pytest.raises(ValueError, match=error):
            runner.main(argv)
        assert not out.exists()
    runs.write(path, original)
    assert runner.main([*argv, "--stop-after", "1"]) == 0
    with monkeypatch.context() as m:
        m.setattr(env, "code_digest", lambda root: "changed")
        with pytest.raises(ValueError, match="provenance"):
            runner.main(argv)
    _synthetic(directory, offset=0.01)
    with pytest.raises(ValueError, match="provenance"):
        runner.main(argv)
    _synthetic(directory)
    first = out / "search-0/0.json"
    row = _read(first)
    stored = row["rows"][0]
    runs.write(first, {**row, "rows": [{**stored, "index": stored["index"] + 1}]})
    with pytest.raises(ValueError, match="checksum mismatch in .*search-0/0.json"):
        runner.main(argv)
    with pytest.raises(ValueError, match="checksum"):
        runner.load(first)
    runs.write(first, row)
    log = _read(out / "search-0.json")
    runs.write(out / "search-0.json", {**log, "steps": [{**log["steps"][0], "value": 0.5}]})
    with pytest.raises(ValueError, match="checksum mismatch in .*search-0.json"):
        runner.main(argv)
    runs.write(out / "search-0.json", log)
    runs.write(first, runner.seal({**row, "provenance": {}}))
    with pytest.raises(ValueError, match="provenance"):
        runner.main(argv)
    runs.write(first, runner.seal({**row, "rows": [{**stored, "seed": [94, 0, 1]}]}))
    with pytest.raises(ValueError, match="wrong power checkpoint"):
        runner.main(argv)
    runs.write(first, row)
    elsewhere = out.parent / "elsewhere"
    elsewhere.mkdir()
    (out / "iid").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        runner.main(argv)
    assert not any(elsewhere.iterdir())
    # runs.claim's own files: a dangling .lock link or a linked RUN.json is refused before use.
    fresh = out.parent / "fresh"
    fresh.mkdir()
    (fresh / ".lock").symlink_to(elsewhere / "planted")
    with pytest.raises(ValueError, match="outside"):
        runner.main([*argv, "--out", str(fresh)])
    assert not (elsewhere / "planted").exists()
    (fresh / ".lock").unlink()
    (elsewhere / "RUN.json").write_text("{}")
    (fresh / "RUN.json").symlink_to(elsewhere / "RUN.json")
    with pytest.raises(ValueError, match="outside"):
        runner.main([*argv, "--out", str(fresh)])
    with pytest.raises(ValueError, match="outside data/"):
        runner.main([*argv, "--out", str(runner.ROOT / "data" / "power-test")])


def test_exact_roots_and_empty_comparisons():
    """Cover endpoints and loss of all target years (REGISTRATION.md, Power simulation)."""
    for target in (0.0, 0.5, 1.0):
        calls = []

        def decreasing(lo, hi, lam):
            calls.append(lam)
            return 1 - lam

        assert runner._bisect(decreasing, target) == 1 - target
        assert calls[:2] == [0.0, 1.0]
    missing = {"statistics": runner._statistics(np.full(52, np.nan))}
    plugin = {"statistics": runner._statistics(np.arange(52))}
    comparison = runner._comparison([missing], [plugin], 1.0)
    for name in inference.SUBSETS:
        result = comparison[name]
        assert result["excluded"] == 1 and result["width_ratios"] == [None]
        assert result["median_width_ratio"] is result["agreement"] is result["mean_delta"] is None


def test_chunks_store_exact_modes_once(job, monkeypatch):
    """Chunked checkpoints round-trip modes exactly; iid rows do not repeat them (REGISTRATION.md, Outputs)."""
    directory, out, _ = job
    monkeypatch.setattr(runner, "CHUNK", 3)
    forward, provenance = runner._forward(directory)
    run = runs.claim(out, "power", provenance, runner.ROOT)
    with ThreadPoolExecutor(max_workers=1) as executor:
        task = runner._Run(out, run, provenance, forward, executor)
        rows = task._rows("scenario", 3, 4, "oracle", 0.25)
        assert sorted(p.name for p in (out / "scenario-3").glob("*.json")) == ["0.json", "3.json"]
        stored = runner.load(out / "scenario-3" / "0.json") + runner.load(out / "scenario-3" / "3.json")
        for row, back in zip(rows, stored):
            assert np.asarray(back["modes"]).tobytes() == np.asarray(row["modes"]).tobytes()
            assert back["delta"] == row["delta"] and back["mode_info"] == json.loads(json.dumps(row["mode_info"]))
        again = task._rows("scenario", 3, 4, "oracle", 0.25)
        assert [r["delta"] for r in again] == [r["delta"] for r in rows]
        iid = task._rows("scenario", 3, 4, "oracle", 0.25, iid=True, original=rows)
        for row in runner.load(out / "iid" / "scenario-3" / "0.json"):
            assert "modes" not in row and "mode_info" not in row
        assert all(np.isfinite(r["delta"]).all() for r in iid)


def test_chunks_complete_out_of_order_and_resume(job, controlled, monkeypatch):
    """A chunk is written only when all its rows finish, whatever their order (REGISTRATION.md, Outputs)."""
    directory, out, _ = job
    monkeypatch.setattr(runner, "CHUNK", 3)
    write = runs.write

    def stop_after_tail(path, record):
        write(path, record)
        if path.name == "3.json":
            raise InterruptedError

    forward, provenance = runner._forward(directory)
    run = runs.claim(out, "power", provenance, runner.ROOT)
    with ThreadPoolExecutor(max_workers=4) as executor, monkeypatch.context() as order:
        # Replications finish in reverse: the tail chunk [3] completes before [0, 1, 2].
        order.setattr(runner, "as_completed", lambda pending: sorted(pending, key=pending.get, reverse=True))
        task = runner._Run(out, run, provenance, forward, executor)
        with monkeypatch.context() as m:
            m.setattr(runs, "write", stop_after_tail)
            with pytest.raises(InterruptedError):
                task._rows("scenario", 3, 4, "oracle", 0.25)
        assert sorted(p.name for p in (out / "scenario-3").glob("*.json")) == ["3.json"]
        resumed = task._rows("scenario", 3, 4, "oracle", 0.25)
    clean = out.parent / "ordered"
    run = runs.claim(clean, "power", provenance, runner.ROOT)
    with ThreadPoolExecutor(max_workers=1) as executor:
        ordered = runner._Run(clean, run, provenance, forward, executor)._rows("scenario", 3, 4, "oracle", 0.25)
    assert [r["delta"] for r in resumed] == [r["delta"] for r in ordered]
    assert [r["statistics"] for r in resumed] == [r["statistics"] for r in ordered]
