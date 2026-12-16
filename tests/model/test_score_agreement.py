"""Cross-check independently implemented formulas on invented inputs (REGISTRATION.md, Scores)."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import t

from uprating_model import beta, generator, inference, params, score_reference as ref


def _agree(left, right):
    """Compare in points near zero and relatively elsewhere (REGISTRATION.md, Scores)."""
    assert_allclose(left, right, rtol=1e-9, atol=1e-12, equal_nan=False)


def _draws(model, rng, n):
    """Use the same invented parameter draws on both sides (REGISTRATION.md, Models)."""
    return params.unpack(model, params.prior_draw(model, rng, n))


@pytest.mark.parametrize("model", ["A0", "A0M", "S5", "B1"])
def test_scales_and_components(model):
    """Compare every scale and Gaussian component (REGISTRATION.md, Forecast draws and Scores)."""
    rng = np.random.default_rng(845)
    p = _draws(model, rng, 37)
    data = {"s": rng.normal(size=(9, 2)), "z_o": rng.normal(size=2), "zS_o": rng.normal()}
    readings = data["s"][-1], data["z_o"], data["zS_o"]
    U = rng.uniform(size=(37, 11, 5))
    centre = rng.normal(size=(4, 2)) if model == "B1" else None
    w = ref.w_paths(model, p, *readings, U)
    other_w = generator.forecast_weights(model, p, data, U)
    _agree(w, other_w)
    means, cov = ref.mixture(model, p, *readings, w, f=centre)
    other_means, other_cov = generator.gaussian_components(model, p, data, other_w, f=centre)
    _agree(means, other_means)
    _agree(cov, other_cov)


@pytest.mark.parametrize("base", ["A0", "A0M"])
@pytest.mark.parametrize("kind", ["draw", "mean", "one"])
def test_combination_components(base, kind):
    """Compare integrated and fixed shifts including partial coverage (REGISTRATION.md, Scores)."""
    rng = np.random.default_rng(846)
    p = _draws(base, rng, 23)
    data = {"s": rng.normal(size=(3, 2)), "z_o": rng.normal(size=2)}
    w = rng.lognormal(size=(23, 7, 5))
    f, mu = rng.normal(size=(2, 4, 2))
    f[::2, 1] = mu[::2, 1]
    mean = np.ones((2, 4)) if kind == "one" else rng.normal(size=(2, 4))
    chol = np.tril(rng.normal(size=(2, 4, 4))) if kind == "draw" else np.zeros((2, 4, 4))
    if kind == "draw":
        chol[:, np.arange(4), np.arange(4)] = rng.uniform(0.1, 0.5, size=(2, 4))
    shift = f, mu, mean, chol @ chol.swapaxes(1, 2)
    means, cov = ref.mixture(base, p, data["s"][-1], data["z_o"], None, w, shift=shift)
    other_means, other_cov = generator.gaussian_components(
        base, p, data, w, f=f, mu_B=mu, beta_mean=mean, beta_chol=chol,
    )
    _agree(means, other_means)
    _agree(cov, other_cov)


@pytest.mark.parametrize("base", ["A0", "A0M"])
@pytest.mark.parametrize("count", [0, 1, 29, 52])
def test_shared_year_covariance(base, count):
    """Compare sparse and complete calendars in random order (REGISTRATION.md, A2 and A2M)."""
    rng = np.random.default_rng([847, count])
    p = _draws(base, rng, 31)
    years = rng.permutation(np.arange(2010, 2027))
    cells = rng.permutation(inference.CELLS)[:count]
    var_mu = rng.exponential(size=(count, 2))
    info = {"var_mu": var_mu}
    q = None
    if base == "A0M":
        q = rng.chisquare(2, size=(31, len(years)))
        info.update(years=years, q=q)
    C = ref.covariance(base, p, years, q, cells, var_mu)
    _agree(C, beta.error_covariance(base, p, cells, info))


@pytest.mark.parametrize("kappa", [1.0, 1.37])
@pytest.mark.parametrize("location", [-2.0, 0.0, 2.0])
def test_paired_inference(kappa, location):
    """Compare registered and reduced subsets (REGISTRATION.md, Paired differences and inference)."""
    rng = np.random.default_rng(848)
    cells = rng.permutation(inference.CELLS)
    o, h = cells.T
    delta = rng.normal(location, size=len(cells))
    for keep in (o >= 2010, o >= 2016, ~np.isin(o + h, [2021, 2022, 2023]),
                 (o != 2010) & (o != 2017), o + h <= 2018, rng.random(len(o)) < 0.47):
        result = ref.statistic(delta[keep], cells[keep], kappa)
        summary = inference.summary(delta, cells, keep, kappa)
        years, annual = inference.target_years(delta[keep], cells[keep])
        table = np.asarray(result["years"])
        np.testing.assert_array_equal(table[:, 0], years)
        np.testing.assert_array_equal(table[:, 1], np.unique((o + h)[keep], return_counts=True)[1])
        _agree(table[:, 2], annual)
        for field in ("n", "m", "kappa", "se", "statistic", "low", "high",
                      "p_improves", "p_worse", "p_two_sided"):
            _agree(result[field], summary[field])
        # summary exposes the t quantile before calibration. The score record
        # gives the multiplier of the unscaled standard error.
        critical = kappa * summary["critical"]
        _agree(result["critical"], critical)
        _agree(result["nominal_level"], t.sf(critical, 2 * summary["m"]))
        assert result["outcome"] == summary["verdict"].item()
