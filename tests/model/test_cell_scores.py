"""Synthetic checks of REGISTRATION.md, Scores and Forward distributions."""

import json
import tracemalloc

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import stats

from uprating_model import cell_scores
from uprating_model.inference import CELLS


@pytest.mark.parametrize("d", (1, 2))
def test_energy_excludes_mirrors_and_is_translation_invariant(d):
    rng = np.random.default_rng(9401)
    pairs = rng.normal(size=(131, 2, d))
    x = pairs.swapaxes(0, 1)
    y = rng.normal(size=d)
    paths = pairs.reshape(-1, d)
    distances = [
        np.linalg.norm(paths[i] - paths[j])
        for i in range(len(paths)) for j in range(i + 1, len(paths))
        if i // 2 != j // 2
    ]
    expected = np.mean([np.linalg.norm(z - y) for z in paths]) - np.mean(distances) / 2
    shift = rng.normal(size=d)
    assert cell_scores.energy(x, y) == pytest.approx(expected, abs=1e-13)
    assert cell_scores.energy(x + shift, y + shift) == pytest.approx(expected, abs=1e-13)


def test_energy_sorted_gaps_and_memory_at_doubled_size():
    x = np.random.default_rng(9402).normal(size=(2, 5000, 2))
    z = x[:, :, 0]
    # The kth gap separates k lower values from N-k upper values.
    k = np.arange(1, z.size)
    total = np.diff(np.sort(z.ravel())) @ (k * (z.size - k))
    total -= np.abs(z[0] - z[1]).sum()
    expected = np.abs(z - 1.5).mean() - total / (z.size * (z.size - 2))
    assert cell_scores.energy(x[:, :, :1], [1.5]) == pytest.approx(expected, abs=1e-12)

    tracemalloc.start()
    try:
        cell_scores.energy(x, [1.5, 0.5])
        assert tracemalloc.get_traced_memory()[1] < 500_000_000
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("d", (1, 2))
def test_energy_unbiased_with_independent_antithetic_pairs(d):
    rng = np.random.default_rng(9403)
    scores = [cell_scores.energy(np.stack([sample, -sample]), np.zeros(d))
              for sample in rng.normal(size=(1000, 16, d))]
    # At zero, E|X| is the half-normal or Rayleigh mean, and X-X' has
    # the law of sqrt(2) X for independent standard Gaussian vectors.
    radius = np.sqrt(2 / np.pi) if d == 1 else np.sqrt(np.pi / 2)
    expected = (1 - 1 / np.sqrt(2)) * radius
    assert abs(np.mean(scores) - expected) < 4 * np.std(scores, ddof=1) / np.sqrt(len(scores))


@pytest.mark.parametrize("cpi_only", (False, True))
def test_log_score_and_draw_concentration_against_component_densities(cpi_only):
    rng = np.random.default_rng(9404)
    means = rng.normal(size=(11, 7, 2))
    a = rng.normal(size=(11, 7, 2, 2))
    cov = a @ a.swapaxes(-1, -2) + 0.3 * np.eye(2)
    y = np.array([0.4, -1.1])
    density = np.empty(means.shape[:2])
    for index in np.ndindex(density.shape):
        mu, v = means[index], cov[index]
        if cpi_only:
            density[index] = stats.norm.pdf(y[0], mu[0], np.sqrt(v[0, 0]))
        else:
            density[index] = stats.multivariate_normal.pdf(y, mu, v)
    shares = density.sum(axis=1) / density.sum()
    score, concentration = cell_scores.log_score(means, cov, y, cpi_only)
    assert score == pytest.approx(-np.log(density.mean()), abs=1e-13)
    assert concentration == pytest.approx(1 / np.sum(shares**2), abs=1e-13)


@pytest.mark.parametrize("cpi_only", (False, True))
def test_log_score_in_the_tail_and_effective_draw_limits(cpi_only):
    means = np.zeros((259, 200, 2))
    cov = np.broadcast_to(np.eye(2), (*means.shape, 2))
    y = np.full(2, 60.0)
    expected = -(1 if cpi_only else 2) * stats.norm.logpdf(60.0)
    score, concentration = cell_scores.log_score(means, cov, y, cpi_only)
    assert score == pytest.approx(expected, abs=1e-12)
    assert concentration == len(means)
    means[1:] = -60.0
    score, concentration = cell_scores.log_score(means, cov, y, cpi_only)
    assert score == pytest.approx(expected + np.log(len(means)), abs=1e-12)
    assert concentration == 1


@pytest.mark.parametrize("origin", (2016, 2017, 2019, 2020, 2021))
def test_suspend_copies_only_2021_earnings(origin):
    pairs = np.arange(48.0).reshape(3, 2, 4, 2)
    expected = pairs.copy()
    for h in range(4):
        if origin + 1 + h == 2021:
            expected[:, :, h, 1] = pairs[:, :, h, 0]
    result = cell_scores.suspend(pairs, origin)
    assert not np.shares_memory(result, pairs)
    assert_array_equal(result, expected)
    assert_array_equal(pairs.ravel(), np.arange(48.0))


@pytest.mark.parametrize("suspended", (False, True))
def test_path_order_seed_units_and_rule_summary(triple_lock, suspended):
    from triple_lock import ts_backtest, ts_methods, ts_obr_errors

    rng = np.random.default_rng(9405)
    rows = []
    for origin in (2012, 2019, 2022):
        pairs = rng.normal(2, 3, (25, 2, 4, 2))
        y = rng.normal(2, 3, (4, 2))
        if suspended:
            pairs = cell_scores.suspend(pairs, origin)
            if origin == 2019:
                y[1, 1] = y[1, 0]
        x, target = pairs[:, :, 0, 0].ravel(), y[0, 0]
        assert cell_scores.crps(x, target) == ts_methods.crps(x, target)
        assert cell_scores.interval_80(x, target) is ts_methods.interval_hit(x, target, 0.1, 0.9)
        draws, outcome = pairs.reshape(-1, 4, 2) / 100, y / 100
        path = ts_backtest.score(draws, outcome, seed=origin)
        keys = ("energy", "vs_serial", "vs_cross", "vs_crosslag")
        assert cell_scores.path_scores(pairs, y, origin) == {key: path[key] for key in keys}
        years = list(range(origin + 1, origin + 5))
        expected = ts_backtest.candidate_score(
            draws, outcome, origin, target_years=years, suspended_years=(2021,),
            exclude_legal_constants=suspended,
        )
        expected.update(ts_obr_errors.central_50(draws, outcome, years, (2021,) if suspended else ()))
        row = cell_scores.rule_statistics(pairs, y, origin, suspended)
        assert row == {"origin_year": origin, "target_years": years, **expected,
                       "annual_gap_cells": 3 if suspended and origin == 2019 else 4}
        rows.append(row)
    summary = cell_scores.rule_summary(rows, suspended, 4)
    assert summary == ts_obr_errors._summary(rows, 4, suspended)
    assert summary["annual_gap_cells"] == (11 if suspended else 12)
    json.dumps([rows, summary], allow_nan=False)


def test_references_and_equal_cell_rmse():
    obr = np.arange(104.0).reshape(52, 2)
    last = np.arange(26.0).reshape(13, 2)
    cpi, pay = np.arange(13.0), -np.arange(13.0)
    rows = cell_scores.reference_means(obr, last, cpi, pay)
    for i, (origin, _) in enumerate(CELLS):
        j = origin - 2010
        assert_array_equal(rows["obr"][i], obr[i])
        assert_array_equal(rows["statutory_walk"][i], last[j])
        assert_array_equal(rows["fixed_month_walk"][i], [cpi[j], pay[j]])
        assert_array_equal(rows["fixed_centre"][i], [2, 4])
    y = np.ones_like(obr)
    keep = np.arange(52) < 5
    y[4, 1] = obr[1, 1] = np.nan
    result = cell_scores.rmse(obr, y, keep)
    assert result["cpi"]["pooled"] == pytest.approx(np.sqrt((1 + 1 + 9 + 25 + 49) / 5))
    assert result["cpi"]["1"] == pytest.approx(5)
    assert result["earnings"]["pooled"] == pytest.approx(np.sqrt((0 + 16 + 36) / 3))
    assert result["earnings"]["2"] is None and result["earnings"]["reason"]
    json.dumps(result, allow_nan=False)


def test_forward_summary_linear_quantiles_and_compounding(triple_lock):
    pairs = np.array([
        [[-2, 2.5], [1, 0], [0, 0], [8, 4]],
        [[4, 2], [0, 4], [5, 3], [2, 3]],
    ])[None, :, None]
    result = cell_scores.forward_summary(pairs, range(2027, 2031))

    def linear(low, high):
        return {f"p{p:02}": low + (high - low) * p / 100 for p in (5, 25, 50, 75, 95)}

    year = result["years"]["2027"]
    assert year["cpi"] == pytest.approx(linear(-2, 4))
    assert year["earnings"] == pytest.approx(linear(2, 2.5))
    assert year["earnings_minus_cpi"] == pytest.approx(linear(-2, 4.5))
    assert year["prob_earnings_below_2_5"] == year["prob_cpi_below_zero"] == 0.5
    assert year["correlation"] == pytest.approx(-1)
    assert result["years"]["2029"]["prob_cpi_below_zero"] == 0
    assert result["lead_changes"] == {"2027-2030": {
        "mean": 2.0, "distribution": {"0": 0.0, "1": 0.5, "2": 0.0, "3": 0.5},
    }}
    growth = result["cumulative_growth_4y"]
    assert growth["cpi"] == pytest.approx(linear(6.8984, 11.384), abs=1e-12)
    assert growth["earnings"] == pytest.approx(linear(6.6, 12.540272), abs=1e-12)

    long = np.zeros((1, 2, 20, 12, 2))
    long[:, :, :, :4] = pairs
    long[:, :, :, 4:, 1] = 1
    base = cell_scores.forward_summary(long, range(2027, 2039))
    assert base["lead_changes"]["2027-2030"]["mean"] == 2
    assert base["lead_changes"]["2027-2038"]["mean"] == 2.5
    assert base["years"]["2031"]["correlation"] is None and base["years"]["2031"]["reason"]
    json.dumps(base, allow_nan=False)
