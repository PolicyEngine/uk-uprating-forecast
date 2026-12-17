"""Independent synthetic checks of REGISTRATION.md, Scores through Power simulation."""

import numpy as np
import pytest
from scipy.stats import t

from uprating_model import inference, scores


_SEEDS = (95, 123, 781)
_SUBSETS = ("test_b", "test_a", "test_b_ex_2021_23")
_VERDICTS = ("improves", "scored worse", "this record can't tell")


def _permutations(n):
    """REGISTRATION.md, Scores and docs/power_choices.md item 10."""
    return np.array([
        np.random.default_rng(np.random.SeedSequence([20261130, j])).permutation(n)
        for j in range(10)
    ])


def _energy_score(x, y, perms):
    """REGISTRATION.md, Scores, retaining fixed points in each permutation."""
    first = np.hypot(x[:, 0] - y[0], x[:, 1] - y[1]).mean()
    second = []
    for perm in perms:
        dx, dy = (x - x[perm]).T
        second.append(np.hypot(dx, dy).mean())
    return first - 0.5 * np.mean(second)


def _cells(subset):
    """REGISTRATION.md, Paired differences and inference, power choices item 11."""
    first = 2016 if subset == "test_a" else 2010
    excluded = (2021, 2022, 2023) if subset == "test_b_ex_2021_23" else ()
    return [
        (origin, h)
        for origin in range(first, 2023)
        for h in range(1, 5)
        if origin + h not in excluded
    ]


def _target_years(delta, cells):
    """REGISTRATION.md, Paired differences and inference, equal weights within year."""
    groups = {}
    for (origin, h), values in zip(cells, np.moveaxis(delta, -1, 0), strict=True):
        groups.setdefault(origin + h, []).append(values)
    years = sorted(groups)
    means = [sum(groups[year]) / len(groups[year]) for year in years]
    return years, np.stack(means, axis=-1)


def _bandwidth(n):
    """REGISTRATION.md, Paired differences and inference, exact floor cube root."""
    m = 0
    while (m + 1) ** 3 <= n:
        m += 1
    return m


def _daniell_variance(x, m):
    """REGISTRATION.md, Paired differences and inference, direct periodogram."""
    n = x.shape[-1]
    power = 0.0
    for j in range(1, m + 1):
        amplitude = 0j
        for s in range(1, n + 1):
            amplitude += x[..., s - 1] * np.exp(2j * np.pi * j * s / n)
        power += abs(amplitude) ** 2
    return power / (m * n)


def _verdict(low, high):
    """REGISTRATION.md, Paired differences and inference, strict interval ends."""
    return np.select([high < 0, low > 0], _VERDICTS[:2], default=_VERDICTS[2])


def _summary(delta, cells, kappa):
    """REGISTRATION.md, Paired differences and inference, on the selected cells."""
    years, means = _target_years(delta, cells)
    n = len(years)
    m = _bandwidth(n)
    statistic = means.mean(axis=-1)
    se = np.sqrt(_daniell_variance(means, m) / n)
    critical = kappa * t.ppf(0.95, 2 * m)
    low, high = statistic - critical * se, statistic + critical * se
    z = statistic / (kappa * se)
    return {
        "n": n,
        "m": m,
        "statistic": statistic,
        "se": se,
        "low": low,
        "high": high,
        "verdict": _verdict(low, high),
        "p_improves": t.cdf(z, 2 * m),
        "p_worse": t.cdf(-z, 2 * m),
        "p_two_sided": 2 * t.cdf(-abs(z), 2 * m),
        "critical": critical,
        "kappa": kappa,
    }


def _critical_value(statistic, se, m, centre):
    """REGISTRATION.md, Paired differences and inference, search all breakpoints."""
    z = (statistic - centre) / se
    r = len(z)
    nominal = t.ppf(0.95, 2 * m)

    def counts(c):
        return np.count_nonzero(z < -c), np.count_nonzero(z > c)

    sides = counts(nominal)
    critical = nominal
    if 40 * max(sides) > 3 * r:
        critical = next(c for c in np.unique(abs(z)) if max(counts(c)) <= r // 20)
    return critical, np.array(sides) / r


def _kappa(critical, m):
    """REGISTRATION.md, Paired differences and inference, calibration multiplier."""
    return critical / t.ppf(0.95, 2 * m)


def _shares(verdicts):
    """REGISTRATION.md, Power simulation, shares and Monte Carlo standard errors."""
    result = {}
    for label in _VERDICTS:
        p = np.mean(verdicts == label)
        result[label] = (p, np.sqrt(p * (1 - p) / len(verdicts)))
    return result


def _coverage(low, high, value):
    """REGISTRATION.md, Power simulation, coverage includes the endpoints."""
    return np.mean((low <= value) & (value <= high))


def _e_correlation():
    """REGISTRATION.md, Power simulation, combine independent a and epsilon."""
    variables = np.array([[1.0, 0.5], [0.5, 1.0]])
    lag = abs(np.subtract.outer(np.arange(4), np.arange(4)))
    shared = np.kron(variables, np.ones((4, 4)))
    innovations = np.kron(variables, 0.7 ** lag)
    return 0.3 * shared + 0.7 * innovations


@pytest.mark.parametrize("seed", _SEEDS)
def test_permutation_energy(seed):
    """REGISTRATION.md, Scores, including plug-in and full draw counts."""
    rng = np.random.default_rng(seed)
    for n in (7, 2000, 5000):
        perms = _permutations(n)
        np.testing.assert_array_equal(scores.permutations(n), perms)
        x, y = rng.normal(size=(n, 2)), rng.normal(size=2)
        expected = _energy_score(x, y, perms)
        np.testing.assert_allclose(scores.energy_score(x, y, perms), expected, rtol=1e-13)

    x, y = rng.normal(size=(500, 17, 2)), rng.normal(size=(500, 2))
    perms = _permutations(17)
    expected = [_energy_score(draws, point, perms) for draws, point in zip(x, y, strict=True)]
    np.testing.assert_allclose(scores.energy_score(x, y, perms), expected, rtol=1e-13)


def test_permutation_fixed_points():
    """REGISTRATION.md, Scores, five identities and five swaps of a 3-4-5 pair."""
    x = np.array([[0.0, 0.0], [3.0, 4.0]])
    perms = np.array([[0, 1], [1, 0]] * 5)
    assert _energy_score(x, x[0], perms) == 1.25
    assert scores.energy_score(x, x[0], perms) == 1.25


def test_cells_and_bandwidth():
    """REGISTRATION.md, Paired differences and inference, including exact cubes."""
    np.testing.assert_array_equal(inference.CELLS, _cells("test_b"))
    for subset in _SUBSETS:
        selected = inference.CELLS[inference.SUBSETS[subset]]
        np.testing.assert_array_equal(selected, _cells(subset))
    for n in (7, 8, 9, 10, 13, 16, 26, 27, 28, 63, 64, 65):
        assert inference.bandwidth(n) == _bandwidth(n)


@pytest.mark.parametrize("seed", _SEEDS)
@pytest.mark.parametrize("subset,n", zip(_SUBSETS, (16, 10, 13), strict=True))
def test_calendar_series_and_inference(seed, subset, n):
    """REGISTRATION.md, Paired differences and inference, 500 synthetic records."""
    rng = np.random.default_rng(seed)
    cells = _cells("test_b")
    delta = rng.normal(size=(500, len(cells))) + rng.normal(size=(500, 1)) * 0.4
    selected = _cells(subset)
    values = delta[:, [cells.index(cell) for cell in selected]]
    years, means = _target_years(values, selected)
    assert len(years) == n

    # Shuffle the inputs to exercise calendar ordering independently of cell order.
    order = rng.permutation(len(cells))
    shuffled = inference.CELLS[order]
    mask = inference.SUBSETS[subset][order]
    actual_years, actual_means = inference.target_years(delta[:, order[mask]], shuffled[mask])
    np.testing.assert_array_equal(actual_years, years)
    np.testing.assert_allclose(actual_means, means, rtol=1e-13, atol=1e-14)
    m = _bandwidth(n)
    np.testing.assert_allclose(
        inference.daniell_variance(means, m), _daniell_variance(means, m),
        rtol=1e-12, atol=1e-14,
    )

    for kappa in (1.0, 1.45):
        expected = _summary(values, selected, kappa)
        actual = inference.summary(delta[:, order], shuffled, mask, kappa)
        _check_summary(actual, expected)
    _check_calibration(expected["statistic"], expected["se"], m, subset != "test_b")


def _check_summary(actual, expected):
    """REGISTRATION.md, Paired differences and inference and Power simulation."""
    for key, value in expected.items():
        if key == "verdict":
            np.testing.assert_array_equal(actual[key], value)
        elif key == "critical":
            # The API reports the nominal quantile and multiplier separately.
            np.testing.assert_allclose(actual[key] * actual["kappa"], value, rtol=1e-14)
        else:
            np.testing.assert_allclose(actual[key], value, rtol=1e-12, atol=1e-14, err_msg=key)

    shares = inference.shares(actual["verdict"])
    for label, pair in _shares(expected["verdict"]).items():
        row = shares[label]
        np.testing.assert_allclose([row["share"], row["mc_se"]], pair, rtol=1e-14)
    centre = expected["statistic"].mean()
    coverage = inference.coverage(actual["low"], actual["high"], centre)
    p = _coverage(expected["low"], expected["high"], centre)
    assert coverage["share"] == p
    r = len(expected["statistic"])
    np.testing.assert_allclose(coverage["mc_se"], np.sqrt(p * (1 - p) / r), rtol=1e-14)


def test_intervals_touching_zero():
    """REGISTRATION.md, Paired differences and inference, strict three-way rule."""
    cells = _cells("test_b")
    # A single final-year impulse gives mean and SE exactly 1. Use a unit
    # cutoff to put the endpoints exactly at zero in floating point.
    x = np.zeros(len(cells))
    x[-1] = 16.0
    result = inference.summary(
        np.stack([x, -x]), cells, inference.SUBSETS["test_b"], _kappa(1.0, 2)
    )
    np.testing.assert_array_equal(result["se"], 1.0)
    np.testing.assert_array_equal([result["low"][0], result["high"][1]], 0.0)
    np.testing.assert_array_equal(result["verdict"], [_VERDICTS[2]] * 2)
    np.testing.assert_allclose([result["p_worse"][0], result["p_improves"][1]], 0.05, atol=1e-14)
    low, high = np.array([-1.0, 0.0, 1.0, -2.0]), np.array([0.0, 1.0, 2.0, -1.0])
    assert inference.coverage(low, high, 0.0)["share"] == _coverage(low, high, 0.0) == 0.5


def test_shifted_impulse_at_calibrated_cutoff():
    """REGISTRATION.md, Paired differences and inference, analytical boundary."""
    cells = _cells("test_b")
    # Mean 4 and SE 1 in exact arithmetic. Summing roots of unity can shift
    # the zero endpoint by a few ulps in either direction in both calculations.
    x = np.array([19.0] + [3.0] * (len(cells) - 1))
    delta = np.stack([x, -x])
    kappa = _kappa(4.0, 2)
    actual = inference.summary(delta, cells, inference.SUBSETS["test_b"], kappa)
    for result in (actual, _summary(delta, cells, kappa)):
        np.testing.assert_allclose(result["se"], 1.0, rtol=1e-14)
        np.testing.assert_allclose([result["low"][0], result["high"][1]], 0.0, atol=1e-14)
        np.testing.assert_array_equal(result["verdict"], _verdict(result["low"], result["high"]))
        np.testing.assert_allclose([result["p_worse"][0], result["p_improves"][1]], 0.05)


def _check_calibration(statistic, se, m, own_mean):
    """REGISTRATION.md, Paired differences and inference, both null centres."""
    centre = statistic.mean() if own_mean else 0.0
    critical, sides = _critical_value(statistic, se, m, centre)
    kwargs = {"centre": centre} if own_mean else {}
    actual, shares = inference.critical_value(statistic, se, m, **kwargs)
    np.testing.assert_allclose([shares[label] for label in _VERDICTS[:2]], sides, rtol=1e-14)
    np.testing.assert_allclose(actual, critical, rtol=1e-14)
    np.testing.assert_allclose(inference.kappa(actual, m), _kappa(critical, m), rtol=1e-14)


@pytest.mark.parametrize("sign", [-1, 1])
def test_calibration_boundaries(sign):
    """REGISTRATION.md, Paired differences and inference, 7.5% and integer limits."""
    _check_calibration(np.full(500, sign * t.ppf(0.95, 4)), np.ones(500), 2, False)
    for r, count in ((500, 37), (500, 38), (40, 3), (40, 4), (39, 3)):
        statistic = np.zeros(r)
        statistic[:count] = sign * np.arange(3, count + 3)
        _check_calibration(statistic, np.ones(r), 2, False)

    # Zero mean. One side triggers with 38, the other sets c* with 26 ties.
    z = sign * np.repeat([-5., -3., 4., 1., 0.], [25, 13, 26, 60, 376])
    _check_calibration(z, np.ones(500), 2, False)
    _check_calibration(z + 8, np.ones(500), 2, True)


@pytest.mark.parametrize(
    "subset,impulse,shift",
    [("test_b", 5.0, 3.0), ("test_a", 10.0, 4.0), ("test_b_ex_2021_23", 13.0, 4.0)],
)
def test_calibrated_intervals_respect_ties(subset, impulse, shift):
    """REGISTRATION.md, Paired differences and inference, at most 25 a side."""
    # The first target year has just one cell. The shift puts 38 identical
    # records exactly at the calibrated cutoff, so none should count.
    cells = _cells("test_b")
    selected = _cells(subset)
    delta = np.zeros((500, len(cells)))
    delta[:, cells.index(selected[0])] = impulse
    delta[:38] += shift

    values = delta[:, [cells.index(cell) for cell in selected]]
    ref = _summary(values, selected, 1.0)
    centre = 0.0 if subset == "test_b" else ref["statistic"].mean()
    cutoff, sides = _critical_value(ref["statistic"], ref["se"], ref["m"], centre)
    assert max(sides) == 38 / 500
    z = (ref["statistic"] - centre) / ref["se"]
    expected = (np.count_nonzero(z < -cutoff), np.count_nonzero(z > cutoff))
    assert expected == (0, 0)

    mask = inference.SUBSETS[subset]
    nominal = inference.summary(delta, cells, mask, 1.0)
    c, _ = inference.critical_value(nominal["statistic"], nominal["se"], nominal["m"], centre)
    np.testing.assert_allclose(c, cutoff, rtol=1e-14)
    calibrated = inference.summary(delta, cells, mask, inference.kappa(c, nominal["m"]))
    counts = (
        np.count_nonzero(calibrated["high"] < centre),
        np.count_nonzero(calibrated["low"] > centre),
    )
    assert counts == expected


def test_noise_correlation():
    """REGISTRATION.md, Power simulation, rounded correlations and eigenvalue."""
    corr = _e_correlation()
    within = corr[:4, :4]
    np.testing.assert_allclose(np.diag(corr), 1.0)
    for lag, rounded in enumerate((0.79, 0.64, 0.54), start=1):
        np.testing.assert_array_equal(np.diag(within, lag).round(2), rounded)
    np.testing.assert_allclose(corr[4:, 4:], within)
    np.testing.assert_allclose(corr[:4, 4:], within / 2)
    assert np.linalg.eigvalsh(corr)[0].round(3) == 0.071
