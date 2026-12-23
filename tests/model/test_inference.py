"""Scores and inference (REGISTRATION.md, Scores; Paired differences and inference)."""

import numpy as np
import pytest
from scipy import stats

from uprating_model import inference, scores


def test_permutations_are_the_registered_streams():
    perms = scores.permutations(50)
    assert perms.shape == (10, 50)
    for j, p in enumerate(perms):
        expected = np.random.default_rng(np.random.SeedSequence([20261130, j])).permutation(50)
        assert np.array_equal(p, expected)
        assert np.array_equal(np.sort(p), np.arange(50))


def test_energy_score_matches_a_direct_sum():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((3, 7, 2))
    y = rng.standard_normal((3, 2))
    perms = np.stack([rng.permutation(7) for _ in range(4)])
    got = scores.energy_score(X, y, perms)
    for c in range(3):
        first = np.mean([np.hypot(*(X[c, i] - y[c])) for i in range(7)])
        second = np.mean([[np.hypot(*(X[c, i] - X[c, p[i]])) for i in range(7)] for p in perms])
        assert got[c] == pytest.approx(first - 0.5 * second, rel=1e-12)


def test_energy_score_of_a_point_mass_is_the_distance():
    X = np.tile([1.0, 2.0], (5, 1))
    assert scores.energy_score(X, np.array([4.0, 6.0]), scores.permutations(5)) == pytest.approx(5.0)


def test_cells_and_subsets():
    assert inference.CELLS.shape == (52, 2)
    assert inference.TEST_A.sum() == 28 and inference.EX_2021_23.sum() == 52 - 12
    for name, n in (("test_b", 16), ("test_a", 10), ("test_b_ex_2021_23", 13)):
        years, _ = inference.target_years(np.zeros(52)[inference.SUBSETS[name]],
                                          inference.CELLS[inference.SUBSETS[name]])
        assert len(years) == n and inference.bandwidth(n) == 2
    assert [inference.bandwidth(n) for n in (1, 7, 8, 26, 27, 63, 64)] == [1, 1, 2, 2, 3, 3, 4]


def test_target_years_weight_each_year_once():
    cells = np.array([(2010, 1), (2010, 2), (2011, 1)])
    years, x = inference.target_years(np.array([1.0, 2.0, 4.0]), cells)
    assert list(years) == [2011, 2012] and x == pytest.approx([1.0, 3.0])


def test_daniell_variance_matches_the_periodogram():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 16))
    m = 2
    fft = np.fft.fft(x, axis=-1)
    expected = (np.abs(fft[:, 1:m + 1]) ** 2).sum(axis=-1) / (m * 16)
    assert inference.daniell_variance(x, m) == pytest.approx(expected, rel=1e-12)
    # The mean drops out at the first m Fourier frequencies.
    assert inference.daniell_variance(x + 5, m) == pytest.approx(expected, rel=1e-9)


def test_summary_interval_and_p_values_agree():
    rng = np.random.default_rng(3)
    delta = rng.standard_normal((200, 52)) * 0.3 - 0.05
    out = inference.summary(delta, kappa=1.3)
    assert out["n"] == 16 and out["m"] == 2
    assert out["critical"] == pytest.approx(stats.t.ppf(0.95, 4))
    lows = out["verdict"] == "improves"
    assert np.all(out["high"][lows] < 0) and np.all(out["p_improves"][lows] < 0.05)
    worse = out["verdict"] == "scored worse"
    assert np.all(out["low"][worse] > 0) and np.all(out["p_worse"][worse] < 0.05)
    tell = out["verdict"] == "this record can't tell"
    assert np.all((out["p_improves"][tell] >= 0.05) & (out["p_worse"][tell] >= 0.05))
    # A side's p-value is 0.05 exactly where the interval's end reaches zero.
    shifted = delta - (out["statistic"] + out["kappa"] * out["critical"] * out["se"])[:, None]
    again = inference.summary(shifted, kappa=1.3)
    assert again["p_improves"] == pytest.approx(0.05, abs=1e-9)


def test_critical_value_is_nominal_unless_a_side_exceeds_the_trigger():
    rng = np.random.default_rng(4)
    nominal = stats.t.ppf(0.95, 4)
    t = stats.t.rvs(4, size=500, random_state=rng)
    c, shares = inference.critical_value(t, np.ones(500), 2)
    assert c == nominal and max(shares.values()) <= 0.075


def test_critical_value_is_the_smallest_with_at_most_25_a_side():
    rng = np.random.default_rng(5)
    t = 1.6 * stats.t.rvs(4, size=500, random_state=rng)
    se = rng.uniform(0.5, 2, 500)
    stat = t * se
    c, shares = inference.critical_value(stat, se, 2)
    assert max(shares.values()) > 0.075
    count = lambda c: max(np.sum(stat + c * se < 0), np.sum(stat - c * se > 0))
    assert count(c) <= 25 and count(c - 1e-9) > 25
    assert inference.kappa(c, 2) == pytest.approx(c / stats.t.ppf(0.95, 4))


def test_critical_value_about_a_statistics_own_mean():
    rng = np.random.default_rng(6)
    stat = rng.standard_normal(500) * 3 + 10
    c, shares = inference.critical_value(stat, np.ones(500), 2, centre=stat.mean())
    assert np.sum(stat + c < stat.mean()) <= 25 and np.sum(stat - c > stat.mean()) <= 25


def test_shares_and_coverage():
    out = inference.shares(np.array(["improves"] * 3 + ["this record can't tell"]))
    assert out["improves"]["share"] == 0.75
    assert out["improves"]["mc_se"] == pytest.approx(np.sqrt(0.75 * 0.25 / 4))
    assert inference.coverage([0, 1], [2, 3], 1.5)["share"] == 1.0


def test_critical_value_with_zero_width_intervals():
    """A zero-width interval at the centre is on no side (REGISTRATION.md, Calibration rule)."""
    statistic = np.concatenate([np.arange(3.0, 41.0), np.zeros(462)])
    se = np.ones(500)
    se[-1] = 0.0
    c, shares = inference.critical_value(statistic, se, 2)
    assert shares["scored worse"] == 38 / 500
    assert c == pytest.approx(15.0, rel=1e-14)
    with pytest.raises(ValueError):
        inference.critical_value(statistic, -se, 2)
    with pytest.raises(ValueError):
        inference.critical_value(np.full(500, np.nan), se, 2)
    # More zero-width intervals off the centre than the cap allows cannot be calibrated.
    off = np.concatenate([np.full(40, 1.0), np.full(460, 0.0)])
    width = np.concatenate([np.zeros(40), np.ones(460)])
    with pytest.raises(ValueError, match="zero-width"):
        inference.critical_value(off * 50, width, 2)


def test_critical_value_with_mixed_width_ties():
    """Rounded ties may still count, never past the cap (power_choices.md A3)."""
    m, centre = 2, 0.2
    t = stats.t.ppf(0.95, 2 * m)
    se = np.r_[1.0, np.full(37, 0.25), np.ones(462)]
    x = np.r_[centre + 2 * t * se[:38], np.full(462, centre)]
    c, shares = inference.critical_value(x, se, m, centre)
    assert shares["improves"] == 0 and shares["scored worse"] == pytest.approx(38 / 500)
    assert c == pytest.approx(2 * t, rel=1e-14)
    half = inference.kappa(c, m) * t * se
    assert np.count_nonzero(x - half > centre) <= 25 and np.count_nonzero(x + half < centre) == 0
