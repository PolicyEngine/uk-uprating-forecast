"""Independent examples for REGISTRATION.md, Models, Forecast draws and Scores."""

from itertools import combinations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import invgamma, multivariate_normal, norm

from uprating_model import score_reference as ref
from uprating_model.params import unpack


LAST = np.array([3.1, 2.3])
READING = np.array([1.2, 2.8])
SURVEY = 5.7
FORECAST = np.array([[2.0, 3.1], [1.8, 3.4], [2.2, 3.6], [2.1, 3.9]])


def parameters(model, nu=(12.0,)):
    """Fixed non-diagonal dynamics and shock scales (REGISTRATION.md, Models)."""
    common = [0.45, -0.14, 0.32, 0.6, -0.2, 0.12, 0.28]
    if model == "B1":
        common += [-0.5, 0.5, -0.3]
    extra = []
    if model in ("A0M", "S5"):
        extra += [0.7, 0.4, 0.85, 0.6, 0.1, -0.3, -0.45]
    if model == "S5":
        extra += [-0.5, 0.23, 0.72, 0.2]
    return unpack(model, [common + [np.log(v - 2), 2.1, 4.2] + extra for v in nu])


@pytest.mark.parametrize("d", [1, 2])
def test_energy_gaussian(d):
    """At zero, the Gaussian norm is half-normal or Rayleigh (REGISTRATION.md, Scores)."""
    x = np.random.default_rng(831).normal(size=(2500, d))
    expected_norm = np.sqrt(2 / np.pi) if d == 1 else np.sqrt(np.pi / 2)
    # An independent difference has sqrt(2) times the original scale.
    expected = expected_norm * (1 - 1 / np.sqrt(2))
    assert ref.energy(np.stack([x, -x]), np.zeros(d)) == pytest.approx(expected, abs=0.02)


def test_energy_enumerates_only_nonmirrors():
    """Use pairs with distinct centres to make mirror identity matter (REGISTRATION.md, Scores)."""
    x = np.array([[[1., 2.], [5., 3.], [2., 1.]], [[1., 4.], [9., 0.], [0., 2.]]])
    y = np.array([0.1, 1.2])
    paths = list(np.ndindex(x.shape[:2]))
    distances = [
        np.linalg.norm(x[i] - x[j]) for i, j in combinations(paths, 2) if i[1] != j[1]
    ]
    expected = np.mean([np.linalg.norm(x[i] - y) for i in paths]) - np.mean(distances) / 2
    assert_allclose(ref.energy(x, y), expected, rtol=1e-13)


@pytest.mark.parametrize("model", ["A0", "A0M", "S5", "B1"])
def test_scale_quantiles(model):
    """IG at 1-U, including bridge readings (REGISTRATION.md, Forecast draws)."""
    p = parameters(model, (8.0, 23.0))
    u = np.random.default_rng(832).uniform(size=(2, 3, 5))
    w = ref.w_paths(model, p, LAST, READING, SURVEY, u)
    for i, nu in enumerate(p["nu"]):
        expected = invgamma.isf(u[i], nu / 2, scale=nu / 2)
        if model in ("A0M", "S5"):
            v = READING - p["m"][i] - p["Psi"][i] * (LAST - p["m"][i])
            q = np.linalg.norm(np.linalg.solve(p["Lv"][i], v)) ** 2
            k = 2
            if model == "S5":
                surprise = SURVEY - p["m_S"][i] - p["psi_S"][i] * (LAST[1] - p["m"][i, 1])
                q += (surprise / p["sigma_vS"][i]) ** 2
                k += 1
            expected[:, 0] = invgamma.isf(u[i, :, 0], (nu + k) / 2, scale=(nu + q) / 2)
        start = int(model == "B1")
        assert_allclose(w[i, :, start:], expected[:, start:], rtol=1e-12)


@pytest.mark.parametrize(
    "model,combine",
    [("A0", False), ("A0M", False), ("S5", False), ("B1", False), ("A0M", True)],
)
def test_mixture_against_simulated_paths(model, combine):
    """Draw the state equations at fixed scales (REGISTRATION.md, Models and Scores)."""
    rng = np.random.default_rng(833)
    n = 100_000
    p = parameters(model)
    w = np.array([[[1.3, 0.6, 2.1, 0.75, 1.4]]])
    f = FORECAST if model == "B1" else None
    shift = None
    if combine:
        mu = np.array([[4., 3.], [2., 5.], [1., 6.], [3., 2.]])
        beta = np.array([[0.1, 0.4, 0.7, 0.3], [-0.1, 1.2, 0.6, 0.25]])
        B = np.array([0.25 + 0.12 * np.eye(4), 0.1 + 0.06 * np.eye(4)])
        shift = (FORECAST, mu, beta, B)
        draws = np.stack([rng.multivariate_normal(b, V, n) for b, V in zip(beta, B)], axis=-1)
    means, cov = ref.mixture(model, p, LAST, READING, SURVEY, w, f=f, shift=shift)
    phi, m = p["Phi"][0], p["m"][0]
    x = np.zeros((n, 2)) if model == "B1" else np.tile(LAST - m, (n, 1))
    for j in range(int(model == "B1"), 5):
        scale = np.sqrt(w[0, 0, j])
        u = scale * rng.normal(size=(n, 2)) @ p["L_F" if model == "B1" else "L"][0].T
        if model in ("A0M", "S5"):
            if j == 0:
                v = READING - m - x * p["Psi"][0]
            else:
                v = scale * rng.normal(size=(n, 2)) @ p["Lv"][0].T
            u += p["G"][0] * v
            if model == "S5":
                if j == 0:
                    survey = SURVEY - p["m_S"][0] - x[:, 1] * p["psi_S"][0]
                else:
                    survey = scale * p["sigma_vS"][0] * rng.normal(size=n)
                u[:, 1] += p["g_S"][0] * survey
        x = x @ phi.T + u
        if j == 0:
            continue
        a = j - 1
        s = x + (f[a] if model == "B1" else m)
        if combine:
            s += draws[:, a] * (FORECAST[a] - mu[a])
        # Six sampling standard errors of the Gaussian mean and covariance.
        V = cov[0, 0, a]
        var = V.diagonal()
        assert np.all(np.abs(s.mean(axis=0) - means[0, 0, a]) < 6 * np.sqrt(var / n))
        tolerance = 6 * np.sqrt((np.outer(var, var) + V**2) / (n - 1))
        assert np.all(np.abs(np.cov(s.T) - V) < tolerance)


@pytest.mark.parametrize("cpi_only", [False, True])
def test_mixture_density(cpi_only):
    """Average six exact densities and check the remote tail (REGISTRATION.md, Scores)."""
    means = np.arange(12).reshape(2, 3, 2) / 3
    cov = np.arange(1, 7).reshape(2, 3, 1, 1) * np.array([[1.2, -0.4], [-0.4, 0.5]])
    y = np.array([1.5, 1.2])
    density = []
    for i in np.ndindex(2, 3):
        if cpi_only:
            density.append(norm.pdf(y[0], means[i][0], np.sqrt(cov[i][0, 0])))
        else:
            density.append(multivariate_normal.pdf(y, means[i], cov[i]))
    assert_allclose(ref.log_score(means, cov, y, cpi_only), -np.log(np.mean(density)))
    tail = np.array([100., 200.])
    expected = -norm.logpdf(tail[0]) if cpi_only else -norm.logpdf(tail).sum()
    actual = ref.log_score(np.zeros((1, 1, 2)), np.eye(2)[None, None], tail, cpi_only)
    assert_allclose(actual, expected)


def test_ten_year_example():
    """Two opposite impulses five years apart (REGISTRATION.md, Paired differences and inference)."""
    targets = [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2024, 2025, 2026]
    cells = [(t - 1, 1) for t in targets] + [(2012, 2)]
    delta = np.array([1., -2., -2., -2., -2., -7., -2., -2., -2., -2., 5.])
    result = ref.statistic(delta, cells, 1.25)
    annual = [3., -2., -2., -2., -2., -7., -2., -2., -2., -2.]
    assert result["years"] == [[t, 2 if i == 0 else 1, annual[i]] for i, t in enumerate(targets)]
    assert (result["n"], result["m"], result["statistic"]) == (10, 2, -2)
    # The impulses add at frequency 1 and cancel at frequency 2.
    se = np.sqrt((10**2 + 0) / (2 * 10**2))
    assert_allclose(result["se"], se)
    # For t(4), F(t) = 1/2 + (3z-z^3)/4, z=t/sqrt(4+t^2).
    z95 = 2 * np.sin(np.arcsin(0.9) / 3)
    half_width = 1.25 * se * 2 * z95 / np.sqrt(1 - z95**2)
    assert_allclose([result["low"], result["high"]], [-2 - half_width, -2 + half_width])
    assert result["outcome"] == "improves"
    t = -2 / (1.25 * se)
    z = t / np.sqrt(4 + t**2)
    p = 0.5 + (3 * z - z**3) / 4
    actual = [result["p_improves"], result["p_worse"], result["p_two_sided"]]
    assert_allclose(actual, [p, 1 - p, 2 * p])


@pytest.mark.parametrize("delta", [[1., -1.], [1.] * 10, [0.] * 10])
def test_undefined_statistics(delta):
    """Short or degenerate series (REGISTRATION.md, Paired differences and inference)."""
    result = ref.statistic(np.array(delta), [(2010 + i, 1) for i in range(len(delta))], 1.0)
    assert result["reason"]
    for key in ("low", "high", "p_improves", "p_worse", "p_two_sided", "outcome"):
        assert result[key] is None


def test_holm_by_enumeration():
    """Enumerate every intersection hypothesis (REGISTRATION.md, Signals, one at a time)."""
    left = np.array([0.011, 0.997, 0.008, 0.97, 0.011])
    right = 1 - left
    rows = ref.holm(left, right, 0.05)
    for side, p in [("improves", left), ("worse", right)]:
        adjusted = np.zeros(len(p))
        for size in range(1, len(p) + 1):
            for group in combinations(range(len(p)), size):
                intersection = min(1., size * min(p[list(group)]))
                for i in group:
                    adjusted[i] = max(adjusted[i], intersection)
        assert_allclose([row[f"raw_{side}"] for row in rows], p)
        assert_allclose([row[f"adjusted_{side}"] for row in rows], adjusted)
    assert [row["outcome"] for row in rows] == [
        "improves", "scored worse", "improves", "this record can't tell", "improves"
    ]


@pytest.mark.parametrize("base", ["A0", "A0M"])
def test_covariance_against_shared_year_errors(base):
    """Simulate shocks once per year and reuse across cells (REGISTRATION.md, Models, A2)."""
    rng = np.random.default_rng(834)
    n = 80_000
    p = parameters(base, (12., 22.))
    years = np.arange(2010, 2017)
    q = rng.uniform(0.5, 14, size=(2, len(years))) if base == "A0M" else None
    cells = [(2010, 3), (2014, 2), (2011, 1), (2010, 2), (2012, 4)]
    var_mu = rng.uniform(0.03, 0.5, size=(len(cells), 2))
    expected = ref.covariance(base, p, years, q, cells, var_mu)
    simulated = []
    for i, nu in enumerate(p["nu"]):
        df = nu + (2 if base == "A0M" else 0)
        scale = nu + q[i] if base == "A0M" else nu
        sd = np.sqrt(scale / rng.chisquare(df, (n, len(years))))[..., None]
        u = sd * rng.normal(size=sd.shape[:2] + (2,)) @ p["L"][i].T
        if base == "A0M":
            v = sd * rng.normal(size=u.shape) @ p["Lv"][i].T
        errors = []
        for j, (o, h) in enumerate(cells):
            a = o - years[0]
            e = u[:, a]
            for t in range(a + 1, a + h + 1):
                e = e @ p["Phi"][i].T + u[:, t]
                if base == "A0M":
                    e += v[:, t] * p["G"][i]
            errors.append(e + rng.normal(size=(n, 2)) * np.sqrt(var_mu[j]))
        simulated.append([np.cov(np.array(errors)[:, :, k]) for k in range(2)])
    for analytic, estimate in zip(expected, np.mean(simulated, axis=0)):
        scales = np.sqrt(np.outer(analytic.diagonal(), analytic.diagonal()))
        assert np.all(np.abs(analytic - estimate) < 0.035 * scales)


def test_single_cell_encompassing():
    """Condition five jointly normal coefficients on one cell (REGISTRATION.md, Models, A2)."""
    result = ref.encompassing(np.array([1.4]), np.array([-0.6]), np.array([3]), np.array([[0.2]]))
    # Order b, beta_1, ..., beta_4. Only beta_3 shares eta_3 with the observation.
    prior_var = np.array([4, 5, 5, 5, 5]) / 16
    cross = -0.6 * np.array([4, 4, 4, 5, 4]) / 16
    variance = 0.2 + 0.6**2 * 5 / 16
    mean = 0.5 + cross * (1.4 + 0.6 * 0.5) / variance
    sd = np.sqrt(prior_var - cross**2 / variance)
    for key, expected in (("mean", mean), ("sd", sd)):
        assert_allclose(result["pooled"][key], expected[0])
        assert_allclose(result["by_horizon"][key], expected[1:])
