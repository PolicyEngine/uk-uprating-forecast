"""Synthetic checks of arm fits and forward records (REGISTRATION.md, Fitting and Outputs)."""

import hashlib
import json
import shutil

import numpy as np
import pytest

from scripts import fit_forward
from uprating_model import (
    arms, diagnostics, env, frozen, inputs, params, posterior, sampler, sbc, seeds,
)


def _history(origin):
    """A synthetic monthly history (REGISTRATION.md, Models, A0M)."""
    rng = np.random.default_rng([95, 10])
    theta = params.prior_draw("A0M", rng, 1)[0]
    return sbc.simulate("A0M", theta, origin, [1.4, 3.5], rng)


@pytest.mark.parametrize("nested", [False, True])
def test_rerun_rebuilds_five_streams(monkeypatch, nested):
    """Check starts, chain streams and the rerun's prefix (REGISTRATION.md, Software and seeds)."""
    data = _history(2010)
    seed = [95, 11]
    root = np.random.SeedSequence(seed)
    if nested:
        seed = np.random.SeedSequence(seed).spawn(5)[4].spawn(13)[1].spawn(2)[0]
        seed.spawn(2)  # A fit must ignore and leave alone a caller's spawn counter.
        root = np.random.SeedSequence(root.entropy, spawn_key=(4, 1, 0))
    start, *chains = root.spawn(5)
    starts = params.prior_draw("A0M", np.random.default_rng(start), 4)
    calls = []
    gates = []
    run = sampler.run

    def traced(logpost, initial, chain_rngs, adapt, kept, thin):
        np.testing.assert_array_equal(initial, starts)
        np.testing.assert_array_equal(logpost(initial), posterior.logpost("A0M", starts, data))
        for rng, child in zip(chain_rngs, chains, strict=True):
            assert rng.bit_generator.state == np.random.default_rng(child).bit_generator.state
        assert (adapt, thin) == (60, 2)
        result = run(logpost, initial, chain_rngs, adapt=adapt, kept=kept, thin=thin)
        calls.append(result)
        return result

    def gate(diag, accept):
        assert tuple(diag) == params.names("A0M")
        np.testing.assert_array_equal(accept, calls[-1].accept)
        gates.append(diag)
        return len(gates) == 2

    monkeypatch.setattr(sampler, "run", traced)
    monkeypatch.setattr(diagnostics, "convergence_gate", gate)
    fit = arms.fit("A0M", data, seed, adapt=60, kept=32, thin=2)
    assert [result.kept for result in calls] == [32, 128]
    assert fit["passed"] and fit["rerun"] and fit["kept"] == 128
    assert fit["first_diagnostics"] == gates[0] and fit["diagnostics"] == gates[1]
    assert fit["first_accept"] == calls[0].accept.tolist()
    assert fit["accept"] == calls[1].accept.tolist()
    assert fit["draws"].shape == (4, 64, 17) and fit["draws"].dtype == np.float64
    np.testing.assert_array_equal(fit["draws"][:, :16], calls[0].draws)
    if nested:
        assert seed.n_children_spawned == 2
        assert fit["seed"]["spawn_key"] == [4, 1, 0]
    else:
        assert fit["seed"] == seed


@pytest.mark.parametrize("arm", ["A1", "A1prime", "A1′"])
def test_registered_b1_layout(monkeypatch, arm):
    """Both registered B1 refits have the B1 layout (REGISTRATION.md, Models, A1 and A1′)."""
    def seed(origin, label, k):
        assert (origin, label, k) == (2019, arm, 3)
        return [95, origin, 2 if label == "A1" else 3, k]

    monkeypatch.setattr(seeds, "arm_fit", seed)
    monkeypatch.setattr(arms, "fit", lambda model, data, seed, **kwargs: (model, seed))
    assert arms.fit_registered(arm, {}, 2019, 3) == ("B1", seed(2019, arm, 3))


def test_frozen_tree(tmp_path):
    """Refuse changes and missing modules (REGISTRATION.md, On failure)."""
    root = fit_forward.ROOT
    frozen.check(root)
    assert frozen.hashes(root) == frozen.FROZEN
    for path in frozen.FROZEN:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / path, tmp_path / path)
    frozen.check(tmp_path)
    copy = tmp_path / "src/uprating_model/sampler.py"
    copy.write_bytes(copy.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="sampler.py"):
        frozen.check(tmp_path)
    copy.unlink()
    with pytest.raises(ValueError, match="sampler.py"):
        frozen.check(tmp_path)


@pytest.mark.parametrize("passed", [False, True])
def test_forward_record_and_refusal(tmp_path, monkeypatch, passed):
    """Write tiny synthetic fits and refuse either existing output (REGISTRATION.md, Outputs)."""
    data = dict(_history(2027), origin=2026, z_o=None)

    def synthetic(origin, vintage, *, forward):
        assert (origin, vintage, forward) == (2026, "as_published", True)
        return data

    def seed(origin, arm, k):
        assert (origin, arm, k) == (2026, "A0M", 0)
        return [95, 12]

    tl = {"file": str(tmp_path), "head": "abc", "module": "src/triple_lock/__init__.py"}
    monkeypatch.setattr(env, "check_triple_lock", lambda: tl)
    monkeypatch.setattr(env, "inputs_digest", lambda root: "b" * 64)
    monkeypatch.setattr(inputs, "arm_data", synthetic)
    monkeypatch.setattr(seeds, "arm_fit", seed)
    monkeypatch.setattr(arms, "ADAPT", 60)
    monkeypatch.setattr(arms, "KEPT", 32)
    monkeypatch.setattr(arms, "THIN", 2)
    if passed:
        monkeypatch.setattr(diagnostics, "convergence_gate", lambda diag, accept: True)

    argv = ["--out", str(tmp_path)]
    assert fit_forward.main(argv) == int(not passed)
    array = tmp_path / "forward-A0M.npy"
    record = tmp_path / "forward-A0M.json"
    draws = np.load(array, allow_pickle=False)
    row = json.loads(record.read_text(encoding="utf-8"))
    assert row["passed"] is passed and row["rerun"] is (not passed)
    assert row["seed"] == [95, 12] and row["s1993"] == data["s"][0].tolist()
    assert (row["adapt"], row["kept"], row["thin"]) == (60, 32 if passed else 128, 2)
    assert draws.shape == (4, row["kept"] // 2, 17) and draws.dtype.str == "<f8"
    assert row["retained"] == len(diagnostics.retained(draws, "A0M")[0])
    assert row["usable"] is (passed and row["retained"] > 0)
    assert row["draws_sha256"] == hashlib.sha256(array.read_bytes()).hexdigest()
    assert len(row["accept"]) == 4 and set(row["diagnostics"]) == set(params.names("A0M"))
    assert ("first_accept" in row) == ("first_diagnostics" in row) == (not passed)
    provenance = row["provenance"]
    assert provenance["code"]["digest"] == env.code_digest(fit_forward.ROOT)
    assert provenance["inputs"]["digest"] == "b" * 64
    assert provenance["triple_lock"] == {"head": "abc", "module": tl["module"]}
    assert set(provenance["software"]) == {"python", "numpy", "scipy"}
    assert provenance["frozen"] == frozen.FROZEN

    monkeypatch.setattr(arms, "fit_registered", lambda *args: pytest.fail("refit"))
    existing, missing = (array, record) if passed else (record, array)
    missing.unlink()
    before = existing.read_bytes()
    with pytest.raises(FileExistsError):
        fit_forward.main(argv)
    assert existing.read_bytes() == before and not missing.exists()


def test_forward_pool_with_no_stable_draw(tmp_path, monkeypatch):
    """A converged fit with every draw at radius 0.98 or more is unusable (power_choices.md item 1)."""
    from uprating_model import power

    unstable = np.zeros((4, 3, 17))
    unstable[..., :4] = [0.99, 0, 0, 0.5]
    fit = {"draws": unstable, "accept": [0.2] * 4, "passed": True, "rerun": False,
           "diagnostics": {name: {"rhat": 1.0} for name in params.names("A0M")},
           "adapt": 1, "kept": 3, "thin": 1, "seed": [95, 13]}
    tl = {"file": str(tmp_path), "head": "abc", "module": "src/triple_lock/__init__.py"}
    monkeypatch.setattr(env, "check_triple_lock", lambda: tl)
    monkeypatch.setattr(env, "inputs_digest", lambda root: "b" * 64)
    monkeypatch.setattr(inputs, "arm_data", lambda *a, **k: dict(_history(2027), origin=2026, z_o=None))
    monkeypatch.setattr(arms, "fit_registered", lambda *a: fit)
    assert fit_forward.main(["--out", str(tmp_path)]) == 1
    row = json.loads((tmp_path / "forward-A0M.json").read_text(encoding="utf-8"))
    assert row["passed"] is True and row["retained"] == 0 and row["usable"] is False
    with pytest.raises(ValueError, match="no retained draws"):
        power.Replication([95, 14], power.pool(unstable), np.array([1.5, 3.5]))
