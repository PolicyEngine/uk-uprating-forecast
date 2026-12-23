"""Synthetic checks for REGISTRATION.md, Fitting and Checks before any fit."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import beta, norm

from uprating_model import diagnostics as diag
from uprating_model.gates.diagnostics import ARM_NAMES, gate_5


def test_gate_5():
    report = gate_5()
    json.dumps(report, allow_nan=False)
    assert report["gate"] == 5
    assert report["passed"], report
    assert {arm: len(names) for arm, names in ARM_NAMES.items()} == {
        "A0": 10, "A0M": 17, "S5": 21, "B1": 13,
    }


def test_diagnostics_use_supplied_names_and_check_width():
    names = ("second", "first")
    draws = np.random.default_rng(41).normal(size=(4, 101, 2))
    result = diag.diagnostics(draws, names)
    assert tuple(result) == names
    for j, name in enumerate(names):
        x = diag._split(draws[:, :, j])
        assert result[name]["ess_bulk"] == diag._ess(diag._rank_normal(x))
    for wrong in (names[:1], names + ("third",)):
        with pytest.raises(ValueError):
            diag.diagnostics(draws, wrong)


def test_b1_reference():
    src = os.environ.get("UPRATING_TRIPLE_LOCK_SRC")
    if not src:
        pytest.skip("UPRATING_TRIPLE_LOCK_SRC is unset")
    import triple_lock

    assert Path(triple_lock.__file__).resolve().is_relative_to(Path(src).resolve())
    from triple_lock import b1_bayes as reference

    rng = np.random.default_rng(42)
    draws = rng.normal(size=(4, 255, 13))
    draws[:, 1::2] = draws[:, :-1:2]  # tied ranks
    x = draws[:, :, 0]
    for name in ("_split", "_rank_normal", "_rhat", "_ess"):
        np.testing.assert_allclose(
            getattr(diag, name)(x), getattr(reference, name)(x), rtol=0, atol=1e-12
        )

    expected = reference.diagnostics(draws, divergences=0)["parameters"]
    actual = diag.diagnostics(draws, ARM_NAMES["B1"])
    for name, ref_name in zip(ARM_NAMES["B1"], reference.PARAMS, strict=True):
        assert actual[name] == pytest.approx(expected[ref_name], rel=0, abs=1e-12)


def test_convergence_gate_includes_limits_and_checks_every_parameter_and_chain():
    limits = {"rhat": 1.01, "ess_bulk": 1000.0, "ess_tail": 1000.0}
    good = {"a": limits, "b": limits}
    accept = np.array([0.15, 0.23, 0.23, 0.40])
    assert diag.convergence_gate(good, accept)
    for field, value in (("rhat", 1.011), ("ess_bulk", 999), ("ess_tail", 999)):
        for bad in (value, np.nan):
            failed = {"a": limits, "b": {**limits, field: bad}}
            assert not diag.convergence_gate(failed, accept)
    for bad in (0.149, 0.401, np.nan):
        accept[2] = bad
        assert not diag.convergence_gate(good, accept)


def test_quantile_mcse_iid_normal():
    x = np.random.default_rng(43).normal(2, 3, size=(4, 100_000))
    for p in (0.05, 0.50, 0.95):
        density = norm.pdf(norm.ppf(p)) / 3
        expected = np.sqrt(p * (1 - p) / x.size) / density
        # The empirical interval spans only a few hundred order statistics.
        assert diag.quantile_mcse(x, p) == pytest.approx(expected, rel=0.20)


def test_quantile_mcse_indicator_and_validation_ess():
    x = np.random.default_rng(44).standard_normal((4, 500)).repeat(4, axis=1)
    summary = diag.diagnostics(x[..., None], ["x"])["x"]
    for p, key in ((0.05, "ess_tail"), (0.50, "ess_bulk"), (0.95, "ess_tail")):
        indicator = (x <= np.quantile(x, p)).astype(float)
        ess = diag._ess(diag._split(indicator))
        assert diag.quantile_mcse(x, p) == diag.quantile_mcse(x, p, ess=ess)

        ess = summary[key]
        lower, upper = beta.ppf(norm.cdf([-1, 1]), p * ess + 1, (1 - p) * ess + 1)
        ordered = np.sort(x.ravel())
        lo = ordered[int(np.floor(lower * x.size)) - 1]
        hi = ordered[int(np.ceil(upper * x.size)) - 1]
        assert diag.quantile_mcse(x, p, ess=ess) == (hi - lo) / 2


def test_retained_pools_in_chain_order_and_respects_named_columns():
    draws = np.zeros((2, 3, 10))
    draws[..., 0:4] = [
        [[0.98, 0, 0, 0], [0, -0.8, 0.8, 0], [0, 1.2, 0, 0]],
        [[0, 0, 0, -0.98], [0.5, 0.5, 0.5, 0.5], [-0.9, 0, 0, 0.2]],
    ]
    draws[..., -1] = np.arange(6).reshape(2, 3)
    phi = draws[..., :4].reshape(2, 3, 2, 2)
    np.testing.assert_allclose(diag.spectral_radius(phi), [[0.98, 0.8, 0], [0.98, 1, 0.9]])

    expected = draws.reshape(6, 10)[[1, 2, 5]]
    rows, chains = diag.retained(draws, "A0")
    np.testing.assert_array_equal(rows, expected)
    np.testing.assert_array_equal(chains, [0, 0, 1])

    names = ARM_NAMES["A0"][::-1]
    reversed_draws = draws[..., ::-1]
    np.testing.assert_array_equal(diag.phi_from_names(reversed_draws, names), phi)
    rows, chains = diag.retained(reversed_draws, names=names)
    np.testing.assert_array_equal(rows, expected[:, ::-1])
    np.testing.assert_array_equal(chains, [0, 0, 1])


def test_pick_with_and_without_repeated_draws():
    np.testing.assert_array_equal(diag.pick(7, 4), [0, 1, 3, 5])
    np.testing.assert_array_equal(diag.pick(2, 5), [0, 0, 0, 1, 1])
    with pytest.raises(ValueError):
        diag.pick(0, 99)
