"""Synthetic combination checks (REGISTRATION.md, A2, A2M and the weight on the OBR)."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from uprating_model import beta, combos, forecasts, generator, inputs, params, sbc
from uprating_model.inference import CELLS

TARGETS = CELLS.sum(axis=1)


@pytest.fixture(scope="module")
def power():
    """Run just the original plug-in check helpers (REGISTRATION.md, Power simulation).

    Importing the whole module also imports scoring code. Compile only the
    unmodified function definitions used to build the synthetic comparison.
    """
    path = Path(combos.__file__).with_name("power.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"_at_origin", "_q", "_covariance", "_weights"}
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    scope = dict(np=np, beta=beta, ARM="A0M", inference=SimpleNamespace(CELLS=CELLS),
                 _ORIGINS=np.unique(CELLS[:, 0]))
    exec(compile(ast.Module(helpers, []), str(path), "exec"), scope)
    return SimpleNamespace(**{name: scope[name] for name in names})


def _draws(base, rng, n):
    """Supply synthetic retained draws (REGISTRATION.md, Models)."""
    return params.unpack(base, params.prior_draw(base, rng, n))


def _history(rng):
    """Simulate through 2026 (REGISTRATION.md, Power simulation)."""
    theta = params.prior_draw("A0M", rng, 1)[0]
    return sbc.simulate("A0M", theta, 2027, [2.0, 4.0], rng)


def test_learn_matches_mcmc_pipeline(power, monkeypatch):
    """Check z_info, C and the closed-form update (REGISTRATION.md, Plug-in check)."""
    rng = np.random.default_rng([95, 1])
    full = _history(rng)
    y = full["s"][TARGETS - full["start"]]
    mu, var_mu = np.full_like(y, np.nan), np.full_like(y, np.nan)
    n = 24
    for o in np.unique(CELLS[:, 0]):
        if o == 2015:  # A failed fit never supplies a predictive mean.
            continue
        p = _draws("A0M", rng, n)
        data = power._at_origin(full, o)
        pairs, means = generator.paths("A0M", p, data, rng.random((n, 5)),
                                       rng.standard_normal((n, 5, 5)))
        group = CELLS[:, 0] == o
        mu[group], var_mu[group] = pairs.mean(axis=(0, 1)), means.var(axis=0)
    f = mu + rng.standard_normal(y.shape)
    earlier = (TARGETS < o) & np.isfinite(mu[:, 0])
    # Shift the start to exercise calendar indexing under a start-year sensitivity.
    data = dict(data, start=2001, s=data["s"][8:], z=data["z"][8:])
    covariance = beta.error_covariance
    calls = []

    def capture(arm, draws, cells, info):
        assert arm == "A0M" and draws is p
        np.testing.assert_array_equal(cells, CELLS[earlier])
        C = covariance(arm, draws, cells, info)
        calls.append((dict(info), C))
        return C

    monkeypatch.setattr(beta, "error_covariance", capture)
    C = power._covariance(p, data, earlier, var_mu)
    expected = power._weights(earlier, C, y - mu, f - mu)
    mean, chol, used = combos.learn("A0M", p, data, TARGETS < o, mu, var_mu, y, f)
    assert used == [np.flatnonzero(earlier).tolist()] * 2
    assert len(calls) == 2
    for key in ("years", "q", "var_mu"):
        np.testing.assert_array_equal(calls[1][0][key], calls[0][0][key])
    np.testing.assert_array_equal(calls[1][1], C)
    np.testing.assert_array_equal(mean, expected[0])
    np.testing.assert_array_equal(chol, expected[1])


@pytest.mark.parametrize("vintage", ["as_published", "latest"])
def test_treatment(monkeypatch, vintage):
    """Omit only 2021 earnings from suspended learning (REGISTRATION.md, Treatments)."""
    def targets(o, requested):
        assert requested == vintage
        return {str(t): [o, t] for t in range(o + 1, o + 5)}

    monkeypatch.setattr(inputs, "scoring_outturns", targets)
    expected = np.column_stack((CELLS[:, 0], TARGETS)).astype(float)
    measured = combos.y_matrix(vintage, "measured")
    assert measured.dtype == np.float64
    np.testing.assert_array_equal(measured, expected)
    expected[TARGETS == 2021, 1] = np.nan
    np.testing.assert_array_equal(combos.y_matrix(vintage, "suspended"), expected)
    with pytest.raises(ValueError):
        combos.y_matrix(vintage, "other")


@pytest.mark.parametrize("independent,b_mu", [(False, 0.0), (True, 1.0)])
def test_variable_specific_cells(independent, b_mu):
    """Apply the cutoff, missingness and the selected likelihood (REGISTRATION.md, A2)."""
    rng = np.random.default_rng([95, 2])
    p = _draws("A0", rng, 16)
    mu, y, f = rng.normal(size=(3, len(CELLS), 2))
    var_mu = rng.random(mu.shape)
    earlier = np.ones(len(CELLS), bool)
    earlier[0] = False
    mu[1, 0] = var_mu[1, 0] = np.nan
    f[2, 1] = np.nan
    y[TARGETS == 2021, 1] = np.nan
    mean, chol, used = combos.learn("A0", p, {"origin": 2022}, earlier, mu, var_mu, y, f,
                                     independent=independent, b_mu=b_mu)
    for k in range(2):
        rows = [i for i, (o, h) in enumerate(CELLS)
                if o + h <= 2021 and i != 0
                and not (k == 0 and i == 1)
                and not (k == 1 and (i == 2 or o + h == 2021))]
        assert used[k] == rows
        cells = CELLS[rows]
        C = beta.error_covariance("A0", p, cells, {"var_mu": np.nan_to_num(var_mu[rows])})[k]
        update = beta.posterior_independent if independent else beta.posterior
        expected = update(y[rows, k] - mu[rows, k], f[rows, k] - mu[rows, k],
                          cells if independent else cells[:, 1], C, b_mu)
        np.testing.assert_array_equal(mean[k], expected[0])
        np.testing.assert_array_equal(chol[k], expected[2])


@pytest.mark.parametrize("independent", [False, True])
def test_prior_when_no_cells(independent):
    """Take the prior at the first two origins (REGISTRATION.md, A2 and A2M)."""
    a = np.zeros((len(CELLS), 2))
    for o in (2010, 2011):
        mean, chol, used = combos.learn("A0M", {}, {"origin": o}, TARGETS < o,
                                        a, a, a, a, independent=independent)
        assert used == [[], []]
        np.testing.assert_array_equal(mean, np.full((2, 4), 0.5))
        for factor in chol:
            np.testing.assert_allclose(factor @ factor.T, 0.25 + 0.0625 * np.eye(4))


@pytest.mark.parametrize("kind", ["draw", "one", "mean", "truncated"])
def test_shift(kind):
    """Use one beta per pair and preserve missing cells bitwise (REGISTRATION.md, Signals)."""
    rng = np.random.default_rng([95, 3])
    pairs = rng.normal(size=(40, 2, 4, 2))
    pairs[0, 0, :, 1] = -0.0
    mu = pairs.mean(axis=(0, 1))
    f = mu + 1
    f[:, 1] = np.nan
    f[0, 0] = np.nan
    mean = rng.uniform(0.25, 0.75, size=(2, 4))
    chol = np.stack([np.eye(4) * 0.3, np.eye(4) * 0.4])
    chol[:, 2, 0] = 0.1
    z = rng.normal(size=(len(pairs), 2, 4))
    result = combos.shift(pairs, mu, f, mean, chol, z, kind=kind, rng=rng)
    missing = np.isnan(f)
    np.testing.assert_array_equal(result.view("u8")[:, :, missing], pairs.view("u8")[:, :, missing])
    change = result - pairs
    np.testing.assert_allclose(change[:, 0], change[:, 1], atol=1e-15)
    if kind == "truncated":
        # Unit gaps and zero paths expose every weight, including the redraws.
        zero = np.zeros_like(mu)
        draws = combos.shift(np.zeros_like(pairs), zero, zero + 1, mean, chol, z,
                             kind=kind, rng=np.random.default_rng([95, 4]))
        assert ((draws >= 0) & (draws <= 1)).all()
        np.testing.assert_array_equal(draws[:, 0], draws[:, 1])
        expected = beta.draw_truncated(mean, chol, z, np.random.default_rng([95, 4]))
        np.testing.assert_array_equal(draws[:, 0], expected.swapaxes(-1, -2))
    else:
        if kind == "draw":
            weights = mean + (chol @ z[..., None])[..., 0]
            weights = weights.swapaxes(-1, -2)[:, None]
        else:
            weights = 1 if kind == "one" else mean.T
            other = combos.shift(pairs, mu, f, mean, chol, np.full_like(z, np.nan), kind=kind)
            np.testing.assert_array_equal(result, other)
        np.testing.assert_allclose(result, pairs + weights * np.nan_to_num(f - mu), atol=1e-15)


@pytest.mark.parametrize("base", ["A0", "A0M"])
def test_forward_mappings(base, power):
    """Use every retained draw and share mapped weights (REGISTRATION.md, Forward distributions)."""
    rng = np.random.default_rng([95, 5])
    full = _history(rng)
    data = dict(full, origin=2026, z_o=None)
    p = _draws(base, rng, 12)
    mu, f = rng.normal(size=(2, len(CELLS), 2))
    y = full["s"][TARGETS - full["start"]]
    var_mu = rng.random(mu.shape)
    if base == "A0":
        mu[CELLS[:, 0] == 2012] = np.nan
    eligible = np.isfinite(mu[:, 0])
    if base == "A0M":
        # The synthetic spring 2027 history includes exactly the readings
        # through 2026 that the autumn 2026 fit must use.
        C = power._covariance(p, full, eligible, var_mu)
    else:
        C = beta.error_covariance(base, p, CELLS[eligible], {"var_mu": var_mu[eligible]})
    mean, chol = power._weights(eligible, C, y - mu, f - mu)
    pairs = rng.normal(size=(12, 2, 20, 12, 2))
    pairs[:, :, :, 4:] = np.nan
    z = rng.normal(size=(12, 20, 2, 4))
    forecast = rng.normal(size=(4, 2))
    weights = mean + (chol @ z[..., None])[..., 0]
    for mapping, horizons in (("primary", [1, 1, 2, 3]), ("by_target_year", [1, 2, 3, 4])):
        result, actual_mean, actual_chol = combos.forward(
            base, p, data, pairs, z, mu, var_mu, y, f, forecast, mapping,
        )
        np.testing.assert_array_equal(actual_mean, mean)
        np.testing.assert_array_equal(actual_chol, chol)
        assert result.shape == (12, 2, 20, 4, 2)
        for j, h in enumerate(horizons):
            paths = pairs[:, :, :, j]
            gap = forecast[j] - paths.mean(axis=(0, 1, 2))
            expected = paths + weights[:, None, :, :, h - 1] * gap
            np.testing.assert_allclose(result[:, :, :, j], expected, atol=1e-14)


@pytest.mark.parametrize("module", [combos, forecasts])
def test_forecasts_only(module):
    """Keep scoring and inference out of forecast generation (REGISTRATION.md, Forecast draws)."""
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            source = getattr(node, "module", None) or ""
            for name in node.names:
                parts = (source + "." + name.name).split(".")
                assert "scores" not in parts
                if "inference" in parts:
                    assert parts[-2:] == ["inference", "CELLS"]
        if isinstance(node, ast.Call):
            assert "inference" not in ast.unparse(node.func).split(".")
