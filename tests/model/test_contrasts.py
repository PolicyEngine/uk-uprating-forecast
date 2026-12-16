"""Synthetic comparisons and verdicts (REGISTRATION.md, Paired differences and inference)."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from uprating_model import beta, contrasts, inference
from uprating_model.inference import CELLS, VERDICTS


_MONTHLY = "the OBR-free forecast that also uses the latest ONS readings"
_ANNUAL = "an annual-only OBR-free forecast"
_REFIT = "refitted under this paper's sampler (on as-published inputs)"
_POSTERIOR = f"B1's posterior, {_REFIT} and centred on the OBR,"
_WEIGHT = "with a weight that starts at equal weights and is learned only from earlier forecasts"

# Fixed text in order of improves, scored worse, can't tell. Keep the expected
# subjects, comparators and verb forms independent of the renderer.
_WORDING = {
    "A2M-A0M": (
        f"On this record, adding the OBR's projection, {_WEIGHT}, improved {_MONTHLY}.",
        "On this record, adding the OBR's projection with this learned weight scored worse "
        f"than {_MONTHLY}; this does not show that the projection carries no information.",
        "This record can't tell whether adding the OBR's projection improves the OBR-free forecast.",
    ),
    "A2-A0": (
        f"On this record, adding the OBR's projection, {_WEIGHT}, improved {_ANNUAL}.",
        "On this record, adding the OBR's projection with this learned weight scored worse "
        f"than {_ANNUAL}; this does not show that the projection carries no information.",
        f"This record can't tell whether adding the OBR's projection improves {_ANNUAL}.",
    ),
    "A1prime-A0M": (
        f"{_POSTERIOR} scored better than {_MONTHLY}.",
        f"{_POSTERIOR} scored worse than {_MONTHLY}.",
        f"This record can't tell whether {_POSTERIOR} scored better or worse than {_MONTHLY}.",
    ),
    "A1prime-A0": (
        f"{_POSTERIOR} scored better than {_ANNUAL}.",
        f"{_POSTERIOR} scored worse than {_ANNUAL}.",
        f"This record can't tell whether {_POSTERIOR} scored better or worse than {_ANNUAL}.",
    ),
    "A2M_beta1-A0M": (
        f"The OBR's projection, given the spread of {_MONTHLY}, scored better than that "
        "OBR-free forecast.",
        f"The OBR's projection, given the spread of {_MONTHLY}, scored worse than that "
        "OBR-free forecast.",
        f"This record can't tell whether the OBR's projection, given the spread of {_MONTHLY}, "
        "scored better or worse than that OBR-free forecast.",
    ),
    "A2_beta1-A0": (
        f"The OBR's projection, given the spread of {_ANNUAL}, scored better than that "
        "annual-only forecast.",
        f"The OBR's projection, given the spread of {_ANNUAL}, scored worse than that "
        "annual-only forecast.",
        f"This record can't tell whether the OBR's projection, given the spread of {_ANNUAL}, "
        "scored better or worse than that annual-only forecast.",
    ),
    "A1prime-A2M_beta1": (
        f"With both centred on the OBR's projection, B1's spread, {_REFIT}, scored better "
        f"than the spread of {_MONTHLY}.",
        f"With both centred on the OBR's projection, B1's spread, {_REFIT}, scored worse "
        f"than the spread of {_MONTHLY}.",
        "This record can't tell whether, with both centred on the OBR's projection, B1's "
        f"spread, {_REFIT}, scored better or worse than the spread of {_MONTHLY}.",
    ),
    "S1": (
        f"On this record, adding the latest ONS readings improved {_ANNUAL}.",
        f"On this record, adding the latest ONS readings scored worse than {_ANNUAL}; "
        "this does not show that the latest ONS readings carry no information.",
        f"This record can't tell whether adding the latest ONS readings improves {_ANNUAL}.",
    ),
    "S2": (
        "On this record, adding HM Treasury's average of independent forecasts, "
        f"{_WEIGHT}, improved {_MONTHLY}.",
        "On this record, adding HM Treasury's average of independent forecasts with this "
        f"learned weight scored worse than {_MONTHLY}; this does not show that HM Treasury's "
        "average of independent forecasts carries no information.",
        "This record can't tell whether adding HM Treasury's average of independent forecasts "
        f"improves {_MONTHLY}.",
    ),
    "S3": (
        f"On this record, adding gilt-implied inflation, {_WEIGHT}, improved {_MONTHLY}.",
        "On this record, adding gilt-implied inflation with this learned weight scored worse "
        f"than {_MONTHLY}; this does not show that gilt-implied inflation carries no information.",
        f"This record can't tell whether adding gilt-implied inflation improves {_MONTHLY}.",
    ),
    "S4": (
        "On this record, adding the Bank of England's projections, "
        f"{_WEIGHT}, improved {_MONTHLY}.",
        "On this record, adding the Bank of England's projections with this learned weight "
        f"scored worse than {_MONTHLY}; this does not show that the Bank of England's "
        "projections carry no information.",
        "This record can't tell whether adding the Bank of England's projections "
        f"improves {_MONTHLY}.",
    ),
    "S5": (
        f"On this record, adding the Agents' pay survey improved {_MONTHLY}.",
        f"On this record, adding the Agents' pay survey scored worse than {_MONTHLY}; "
        "this does not show that the Agents' pay survey carries no information.",
        f"This record can't tell whether adding the Agents' pay survey improves {_MONTHLY}.",
    ),
}


def test_registered_wording():
    """Check the registered fragments (REGISTRATION.md, Wording, fixed in advance)."""
    text = (Path(__file__).resolve().parents[2] / "REGISTRATION.md").read_text(encoding="utf-8")
    wording = text.split("## Wording, fixed in advance")[1].split("## Forward distributions")[0]
    wording = " ".join(wording.replace("**", "").split())
    assert _WORDING.keys() == {k for k, (_, _, kind) in contrasts.CONTRASTS.items()
                               if kind != "beside"}
    for sentence in _WORDING["A2M-A0M"]:
        assert sentence in wording
    assert _ANNUAL in wording
    for name in ("A1prime-A0M", "A1prime-A0", "A2M_beta1-A0M", "A2_beta1-A0", "A1prime-A2M_beta1"):
        subject, comparator = _WORDING[name][0][:-1].split(" scored better than ")
        # Restore the vintage clause to check both sides of it verbatim.
        assert subject.replace("inputs)", "inputs, if that vintage is primary)") in wording
        assert comparator in wording


@pytest.mark.parametrize("name", _WORDING)
@pytest.mark.parametrize("index", range(3))
def test_every_sentence(name, index):
    """Use adjusted signal outcomes and holds (REGISTRATION.md, Wording, fixed in advance)."""
    signal = name.startswith("S")
    # An unadjusted interval below zero can still be inconclusive after Holm.
    raw = 0 if signal and index == 2 else index
    mean, low, high, numbers = (
        (-0.1, -0.196, -0.004, "−0.100, 90% interval −0.196 to −0.004"),
        (0.1, 0.0004, 0.1996, "0.1000, 90% interval 0.0004 to 0.1996"),
        (-0.1, -0.3, 0.1, "−0.10, 90% interval −0.30 to 0.10"),
    )[raw]
    stat = dict(statistic=mean, low=low, high=high, outcome=VERDICTS[raw])
    holds = dict(test_b_ex_2021_23=True, test_a=False)
    result = dict(subsets={"test_b": stat}, holds=holds)
    family = None
    context = ""
    if signal:
        family = dict(subsets={"test_b": {"outcome": VERDICTS[index]}}, holds=holds)
        result["holds"] = dict(test_b_ex_2021_23=False, test_a=True)
        context = "verdict after Holm's adjustment over the five signals; "
    start = _WORDING[name][index][:-1] + f" (mean score difference {numbers}; "
    end = "the verdict holds without 2021–23 but not on test A)."
    assert contrasts.sentence(name, result, "measured", family=family) == start + context + end
    if contrasts.CONTRASTS[name][2] == "secondary":
        context = "with the 2021 earnings outturn set to that year's CPI, as the law applied it; "
        assert contrasts.sentence(name, result, "suspended") == start + context + end


@pytest.mark.parametrize("without,test_a,expected", [
    (True, True, "holds without 2021–23 and on test A"),
    (True, False, "holds without 2021–23 but not on test A"),
    (False, True, "holds on test A but not without 2021–23"),
    (False, False, "holds neither without 2021–23 nor on test A"),
    (None, True, "holds on test A and can't be checked without 2021–23"),
    (None, False, "does not hold on test A and can't be checked without 2021–23"),
    (True, None, "holds without 2021–23 and can't be checked on test A"),
    (False, None, "does not hold without 2021–23 and can't be checked on test A"),
    (None, None, "can't be checked without 2021–23 or on test A"),
])
def test_holds_wording(without, test_a, expected):
    """Cover every combination, including undefined subsets (REGISTRATION.md, Holds)."""
    stat = dict(statistic=-0.2, low=-0.4, high=0.0, outcome=VERDICTS[2])
    result = dict(subsets={"test_b": stat}, holds=dict(test_b_ex_2021_23=without, test_a=test_a))
    assert contrasts.sentence("A2M-A0M", result, "measured") == (
        "This record can't tell whether adding the OBR's projection improves the OBR-free forecast "
        f"(mean score difference −0.20, 90% interval −0.40 to 0.00; the verdict {expected}).")


_KAPPAS = {"test_b": 1.15, "test_a": 1.3, "test_b_ex_2021_23": 1.5}
_TARGETS = CELLS.sum(axis=1)
_SIGNALS = ("S1", "S2", "S3", "S4", "S5")


def _check_stat(row, delta, keep, kappa):
    """Rebuild the statistic on a smaller grid (REGISTRATION.md, The verdict interval)."""
    expected = inference.summary(delta[keep], cells=CELLS[keep], subset=np.ones(keep.sum(), bool),
                                 kappa=kappa)
    assert row["reason"] is None
    assert row["outcome"] == expected["verdict"].item()
    assert row["n"] == expected["n"]
    assert row["m"] == expected["m"]
    assert row["kappa"] == kappa
    assert row["critical"] == pytest.approx(kappa * expected["critical"])
    assert row["nominal_level"] == pytest.approx(stats.t.sf(row["critical"], 2 * row["m"]))
    for key in ("statistic", "low", "high", "se", "p_improves", "p_worse", "p_two_sided"):
        assert row[key] == pytest.approx(expected[key], abs=1e-12)


def test_registered_cells_drops_inference_weights_and_deletions():
    """Only eligible cells enter any output (REGISTRATION.md, Paired differences and inference)."""
    delta = np.random.default_rng(9421).normal(size=len(CELLS))
    registered = (_TARGETS >= 2014) & (_TARGETS <= 2021)
    delta[[8, 9, 15]] = np.nan  # (2012, 1) is outside the registered years.
    keep = registered & np.isfinite(delta)
    result = contrasts.contrast(delta, registered, _KAPPAS)
    delta[~registered] = np.nan
    assert result == contrasts.contrast(delta, registered, _KAPPAS)
    json.dumps(result, allow_nan=False)
    assert result["dropped"] == [[2012, 2], [2013, 4]]
    assert result["cells"] == [[o, h, o + h, d] for (o, h), d in zip(CELLS[keep], delta[keep])]
    years = range(2014, 2022)
    counts = {t: sum(keep & (_TARGETS == t)) for t in years}
    for row, year in zip(result["years"], years, strict=True):
        assert row[:2] == [year, counts[year]]
        assert row[2] == pytest.approx(delta[keep & (_TARGETS == year)].mean())
    assert result["part_2021_23"] == pytest.approx(result["years"][-1][2] / 8)

    for key, mask in inference.SUBSETS.items():
        _check_stat(result["subsets"][key], delta, keep & mask, _KAPPAS[key])
    assert result["subsets"]["test_b"]["m"] == 2
    for name, labels in (("leave_one_origin_out", CELLS[:, 0]),
                         ("leave_one_target_year_out", _TARGETS)):
        assert set(result[name]) == {str(x) for x in labels[keep]}
        for key, row in result[name].items():
            _check_stat(row, delta, keep & (labels != int(key)), _KAPPAS["test_b"])
        values = [row["statistic"] for row in result[name].values()]
        assert result["ranges"][name] == [min(values), max(values)]
    assert {row["m"] for row in result["leave_one_target_year_out"].values()} == {1}

    weights = result["origin_weights"]
    assert sum(weights.values()) == pytest.approx(1)
    for o in set(CELLS[keep, 0]):
        wanted = sum(1 / (8 * counts[o + h]) for origin, h in CELLS[keep] if origin == o)
        assert weights[str(o)] == pytest.approx(wanted)
    assert result["weight_2010_2013"] == pytest.approx(sum(weights[str(o)] for o in range(2010, 2014)))


def test_deleting_one_origin_can_remove_an_entire_target_year():
    """Recompute n, m and n(T) together (REGISTRATION.md, Beside every verdict)."""
    delta = np.random.default_rng(9426).normal(size=len(CELLS))
    keep = _TARGETS <= 2018
    result = contrasts.contrast(delta, keep, _KAPPAS)
    reduced = result["leave_one_origin_out"]["2010"]
    assert result["subsets"]["test_b"]["n"] == 8
    assert (reduced["n"], reduced["m"]) == (7, 1)
    _check_stat(reduced, delta, keep & (CELLS[:, 0] != 2010), _KAPPAS["test_b"])


@pytest.mark.parametrize("n", [0, 1, 2, 16])
@pytest.mark.parametrize("value", [0.0, -0.375])
def test_unavailable_inference_keeps_descriptive_means(n, value):
    """Keep a point estimate when possible (REGISTRATION.md, The verdict interval)."""
    registered = _TARGETS <= 2010 + n
    delta = np.full(len(CELLS), value) if n == 16 else np.arange(len(CELLS), dtype=float)
    result = contrasts.contrast(delta, registered, _KAPPAS)
    row = result["subsets"]["test_b"]
    assert row["n"] == n
    if n == 16:
        assert row["statistic"] == value
    if n == 0:
        assert row["statistic"] is None and not result["cells"] and not result["years"]
    for key in ("low", "high", "p_improves", "p_worse", "p_two_sided", "outcome"):
        assert row[key] is None
    assert row["reason"]
    assert result["holds"] == {"test_a": None, "test_b_ex_2021_23": None}
    json.dumps(result, allow_nan=False)


def test_standard_error_threshold_is_relative_to_target_rms():
    """A small scale alone does not invalidate inference (REGISTRATION.md, The verdict interval)."""
    delta = np.random.default_rng(9422).normal(size=len(CELLS)) * 1e-13
    row = contrasts.contrast(delta, inference.TEST_B, _KAPPAS)["subsets"]["test_b"]
    assert row["outcome"] is not None and row["reason"] is None
    row = contrasts.contrast(1 + delta, inference.TEST_B, _KAPPAS)["subsets"]["test_b"]
    assert row["se"] > 0 and row["outcome"] is None and row["reason"]


def test_secondary_bootstrap_restarts_and_wraps():
    """Draw and truncate circular blocks one by one (REGISTRATION.md, Secondary interval)."""
    delta = np.random.default_rng(9423).normal(size=len(CELLS))
    result = contrasts.contrast(delta, inference.EX_2021_23, _KAPPAS)
    x = [v for _, _, v in result["years"]]
    for length in (2, 3, 4):
        rng = np.random.default_rng(20261129)
        samples = []
        for _ in range(10_000):
            values = []
            while len(values) < len(x):
                start = rng.integers(len(x))
                values.extend(x[(start + j) % len(x)] for j in range(length))
            samples.append(sum(values[:len(x)]) / len(x))
        low, high = np.percentile(samples, [5, 95])
        assert result["bootstrap"][str(length)] == pytest.approx({
            "p05": low, "p95": high, "share_below_zero": sum(v < 0 for v in samples) / 10_000})


def test_monte_carlo_check():
    """Use divisor four and the original unscaled SE (REGISTRATION.md, Monte Carlo check)."""
    x = [0, 0, 0, 0, 1]
    expected = np.sqrt(0.2)
    assert contrasts.monte_carlo_check(x, 4) == dict(sd=pytest.approx(expected), limit=0.4,
                                                     exceeded=True, reason=None)
    assert contrasts.monte_carlo_check(x, 5)["exceeded"] is False
    equal = contrasts.monte_carlo_check([0, 1, 2, 3, 4], 10 * np.std(range(5), ddof=1))
    assert equal["exceeded"] is False
    for values, se in ((x, None), (x, 0), ([None, 1, 2, 3, 4], 1), ([1, 2, 3], 1)):
        missing = contrasts.monte_carlo_check(values, se)
        assert missing["sd"] is missing["limit"] is missing["exceeded"] is None
        assert missing["reason"]


def _signal(p):
    """Supply one pair of one-sided probabilities (REGISTRATION.md, Multiplicity)."""
    if p is None:
        return None
    row = dict(p_improves=p, p_worse=1 - p)
    return dict(subsets=dict.fromkeys(inference.SUBSETS, row),
                leave_one_target_year_out={}, leave_one_origin_out={})


def _closed_bonferroni(p, i):
    """Enumerate every intersection containing i to check Holm (REGISTRATION.md, Multiplicity)."""
    largest = 0
    for mask in range(1, 1 << len(p)):
        if mask & (1 << i):
            selected = [v for j, v in enumerate(p) if mask & (1 << j)]
            largest = max(largest, len(selected) * min(selected))
    return min(1.0, largest)


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_holm_against_direct_enumeration(missing):
    """Keep all five hypotheses on each side, even at ties (REGISTRATION.md, Multiplicity)."""
    rng = np.random.default_rng(9424)
    for _ in range(80):
        values = rng.choice([0.0, 0.008, 0.01, 0.025, 0.03, 0.5, 0.98, 0.997, 1.0], size=5)
        values[0] = values[1]
        values[2] = rng.uniform()
        absent = rng.choice(5, missing, replace=False)
        inputs = {s: _signal(None if i in absent else float(x))
                  for i, (s, x) in enumerate(zip(_SIGNALS, values))}
        family = contrasts.signal_family(inputs)
        better, worse = values.copy(), 1 - values
        better[absent] = worse[absent] = 1
        assert family.keys() == inputs.keys()
        for i, s in enumerate(_SIGNALS):
            row = family[s]["subsets"]["test_b"]
            a, b = _closed_bonferroni(better, i), _closed_bonferroni(worse, i)
            assert row["raw_improves"] == better[i] and row["raw_worse"] == worse[i]
            assert row["adjusted_improves"] == pytest.approx(a)
            assert row["adjusted_worse"] == pytest.approx(b)
            assert not (row["adjusted_improves"] <= 0.05 and row["adjusted_worse"] <= 0.05)
            if i in absent:
                assert row["outcome"] is None and row["reason"]
                assert family[s]["holds"] == {"test_a": None, "test_b_ex_2021_23": None}
            else:
                assert row["outcome"] == VERDICTS[0 if a <= 0.05 else 1 if b <= 0.05 else 2]


def test_holm_reruns_on_subsets_and_each_deletion():
    """Omitting an uncovered year leaves that member unchanged (REGISTRATION.md, Holds)."""
    results = {s: _signal(0.5) for s in _SIGNALS}
    results["S1"] = _signal(0.012)
    results["S2"] = _signal(0.001)
    results["S3"] = contrasts.contrast(np.ones(len(CELLS)), inference.TEST_B, _KAPPAS)
    # S1 improves only if S2 still rejects first. S1's own p stays at 0.012.
    results["S2"]["subsets"]["test_a"] = dict(p_improves=0.5, p_worse=0.5)
    results["S2"]["leave_one_target_year_out"]["2015"] = dict(p_improves=0.5, p_worse=0.5)
    results["S1"]["leave_one_origin_out"]["2010"] = dict(p_improves=0.012, p_worse=0.988)
    family = contrasts.signal_family(results)
    s1 = family["S1"]
    assert s1["subsets"]["test_b"]["outcome"] == VERDICTS[0]
    assert s1["subsets"]["test_a"]["outcome"] == VERDICTS[2]
    assert s1["holds"] == {"test_a": False, "test_b_ex_2021_23": True}
    assert s1["leave_one_target_year_out"]["2015"]["outcome"] == VERDICTS[2]
    assert s1["leave_one_origin_out"]["2010"]["outcome"] == VERDICTS[0]
    assert family["S3"]["subsets"]["test_b"]["outcome"] is None
    json.dumps(family, allow_nan=False)


def _system(keep):
    """A correlated synthetic Gaussian system (REGISTRATION.md, A2 and A2M)."""
    rows = np.flatnonzero(keep).tolist()
    rng = np.random.default_rng(9425)
    n = len(rows)
    a = rng.normal(size=(n, n))
    C = a @ a.T / max(n, 1) + 0.3 * np.eye(n)
    return rng.normal(size=n), rng.normal(size=n), CELLS[rows, 1], C, rows


def _condition(system, weights):
    """Condition b directly on observations, integrating out beta (REGISTRATION.md, A2 and A2M)."""
    r, delta, h, C, _ = system
    r, delta = r * weights, delta * weights
    mean, cov, _ = beta.posterior(r, delta, h, C)
    # Cov(b, r) and Var(r) in the marginal joint Gaussian.
    cross = 0.5**2 * delta
    noise = C + np.outer(delta, delta) * (0.5**2 + 0.25**2 * (h[:, None] == h))
    gain = np.linalg.solve(noise, cross)
    pooled = 0.5 + gain @ (r - 0.5 * delta)
    return np.r_[pooled, mean], np.sqrt(np.r_[0.5**2 - gain @ cross, cov.diagonal()])


def test_encompassing_point_and_positive_definite_refits():
    """Verify pooled and horizon marginals and the all-ones update (Encompassing regression)."""
    systems = [_system(inference.TEST_B), _system(_TARGETS != 2021)]
    result = contrasts.encompassing(systems)
    json.dumps(result, allow_nan=False)
    for system, k in zip(systems, ("cpi", "earnings")):
        row = result[k]
        assert row["rows"] == system[-1]
        full, sd = _condition(system, 1.0)
        for field, expected in (("mean", full), ("sd", sd)):
            actual = [row["pooled"][field], *row["by_horizon"][field]]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        years, index = np.unique(_TARGETS[system[-1]], return_inverse=True)
        counts = np.ones((2, len(years)))
        counts[1, :3] = 0
        counts[1, 3:6] = 2
        precision, rhs = contrasts._weighted_system(system, counts)
        for i, c in enumerate(counts):
            np.linalg.cholesky(precision[i])
            assert np.linalg.eigvalsh(precision[i]).min() > 0
            b, *eta = np.linalg.solve(precision[i], rhs[i])
            expected = _condition(system, np.sqrt(c[index]))[0]
            np.testing.assert_allclose([b, *(b + np.array(eta))], expected, rtol=0, atol=1e-12)


def test_encompassing_bootstrap_against_direct_refits():
    """Rebuild every distinct resample in a small problem (REGISTRATION.md, Encompassing regression)."""
    keep = (2018 <= _TARGETS) & (_TARGETS <= 2023)
    systems = [_system(keep), _system(keep & (_TARGETS != 2021))]
    result = contrasts.encompassing(systems)
    for system, k in zip(systems, ("cpi", "earnings")):
        years, positions = np.unique(_TARGETS[system[-1]], return_inverse=True)
        n = len(years)
        starts = np.random.default_rng(20261206).integers(n, size=(10_000, 2))
        fits = np.empty((n, n, 5))
        for first in range(n):
            for second in range(n):
                indices = [(s + offset) % n for s in (first, second) for offset in range(3)]
                counts = np.bincount(indices[:n], minlength=n)
                fits[first, second] = _condition(system, np.sqrt(counts[positions]))[0]
        refits = fits[starts[:, 0], starts[:, 1]]
        for key, values in zip(("p05", "p50", "p95"), np.percentile(refits, [5, 50, 95], axis=0)):
            row = result[k]
            actual = [row["pooled"][key], *row["by_horizon"][key]]
            np.testing.assert_allclose(actual, values, rtol=0, atol=1e-12)


def test_empty_encompassing_is_prior_only():
    """With no years to resample, keep the prior moments (REGISTRATION.md, A2 and A2M)."""
    system = _system(np.zeros(len(CELLS), dtype=bool))
    result = contrasts.encompassing([system, system])
    for row in result.values():
        assert row["rows"] == []
        assert row["pooled"]["mean"] == row["pooled"]["sd"] == 0.5
        assert row["by_horizon"]["mean"] == [0.5] * 4
        assert row["by_horizon"]["sd"] == pytest.approx([np.sqrt(0.3125)] * 4)
        for level in ("pooled", "by_horizon"):
            assert row[level]["p05"] is None and row[level]["reason"]
