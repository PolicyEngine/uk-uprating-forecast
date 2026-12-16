"""Paired scores and verdicts (REGISTRATION.md, Paired differences and inference)."""

import numpy as np
from scipy import stats

from . import inference, seeds
from .inference import CELLS, SUBSETS, VERDICTS

CONTRASTS = {
    "A2M-A0M": ("A2M", "A0M", "primary"),
    "A2-A0": ("A2", "A0", "secondary"),
    "A1prime-A0M": ("A1prime", "A0M", "secondary"),
    "A1prime-A0": ("A1prime", "A0", "secondary"),
    "A2M_beta1-A0M": ("A2M_beta1", "A0M", "secondary"),
    "A2_beta1-A0": ("A2_beta1", "A0", "secondary"),
    "A1prime-A2M_beta1": ("A1prime", "A2M_beta1", "secondary"),
    "S1": ("A0M", "A0", "signal"),
    "S2": ("S2", "A0M", "signal"),
    "S3": ("S3", "A0M", "signal"),
    "S4": ("S4", "A0M", "signal"),
    "S5": ("S5", "A0M", "signal"),
    "A2M_betamean-A0M": ("A2M_betamean", "A0M", "beside"),
    "A2_betamean-A0": ("A2_betamean", "A0", "beside"),
}
_SIGNALS = tuple(name for name, (_, _, kind) in CONTRASTS.items() if kind == "signal")
_TARGETS = CELLS.sum(axis=1)
_LEAVE_OUT = {"leave_one_target_year_out": _TARGETS, "leave_one_origin_out": CELLS[:, 0]}


def _stat(delta, keep, kappa):
    """Apply the calibration rule to the surviving cells (REGISTRATION.md, The verdict interval)."""
    kappa = float(kappa)
    row = dict(n=0, m=0, statistic=None, se=None, kappa=kappa, critical=None, nominal_level=None,
               low=None, high=None, p_improves=None, p_worse=None, p_two_sided=None,
               outcome=None, reason="fewer than three target years")
    if not keep.any():
        return row
    # summary also studentises constant samples. Suppress division by zero
    # here and withhold the interval and p-values below.
    with np.errstate(divide="ignore", invalid="ignore"):
        result = inference.summary(delta, subset=keep, kappa=kappa)
    n, m = result["n"], result["m"]
    critical = kappa * float(result["critical"])
    row.update(n=n, m=m, statistic=float(result["statistic"]), critical=critical,
               nominal_level=float(stats.t.sf(critical, 2 * m)))
    if n < 3:
        return row
    _, means = inference.target_years(delta[keep], CELLS[keep])
    row["se"] = float(result["se"])
    if row["se"] <= 1e-12 * np.sqrt(np.mean(means**2)):
        row["reason"] = "Daniell standard error at or below 1e-12 of target-year RMS"
        return row
    for key in ("low", "high", "p_improves", "p_worse", "p_two_sided"):
        row[key] = float(result[key])
    row.update(outcome=str(result["verdict"]), reason=None)
    return row


def _holds(subsets):
    """Compare the same three outcomes across subsets (REGISTRATION.md, Holds)."""
    base = subsets["test_b"]["outcome"]
    return {key: None if base is None or row["outcome"] is None else row["outcome"] == base
            for key, row in subsets.items() if key != "test_b"}


def _blocks(n, length, seed):
    """Restart the circular resampling stream (REGISTRATION.md, Secondary interval)."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(10_000, (n + length - 1) // length))
    indices = starts[..., None] + np.arange(length)
    return indices.reshape(len(starts), -1)[:, :n] % n


def _bootstrap(means, length, reason):
    """Resample ordered target-year differences (REGISTRATION.md, Secondary interval)."""
    if reason:
        return dict(p05=None, p95=None, share_below_zero=None, reason=reason)
    sample = _blocks(len(means), length, seeds.block_bootstrap())
    averages = means[sample].mean(axis=1)
    low, high = np.quantile(averages, [0.05, 0.95])
    return dict(p05=float(low), p95=float(high), share_below_zero=float(np.mean(averages < 0)))


def contrast(delta, registered, kappas):
    """Compare registered cells (REGISTRATION.md, Paired differences and inference)."""
    delta = np.asarray(delta, dtype=np.float64)
    registered = np.asarray(registered, dtype=bool)
    if delta.shape != (len(CELLS),) or registered.shape != delta.shape:
        raise ValueError("expected one difference and registration flag per cell")
    keep = registered & np.isfinite(delta)
    subsets = {key: _stat(delta, keep & mask, kappas[key]) for key, mask in SUBSETS.items()}
    years, means = inference.target_years(delta[keep], CELLS[keep])
    n = len(years)
    counts = {int(t): int(np.count_nonzero(keep & (_TARGETS == t))) for t in years}
    cells = []
    weights = {}
    for (o, h), value in zip(CELLS[keep].tolist(), delta[keep].tolist()):
        cells.append([o, h, o + h, value])
        weights[str(o)] = weights.get(str(o), 0.0) + 1 / (n * counts[o + h])
    result = dict(
        subsets=subsets, holds=_holds(subsets), ranges={}, origin_weights=weights,
        weight_2010_2013=sum((w for o, w in weights.items() if int(o) <= 2013), 0.0) if n else None,
        part_2021_23=float(means[(years >= 2021) & (years <= 2023)].sum() / n) if n else None,
        bootstrap={str(b): _bootstrap(means, b, subsets["test_b"]["reason"]) for b in (2, 3, 4)},
        cells=cells, years=[[int(t), counts[t], float(x)] for t, x in zip(years, means)],
        dropped=CELLS[registered & ~keep].tolist(),
    )
    for key, labels in _LEAVE_OUT.items():
        rows = {str(t): _stat(delta, keep & (labels != t), kappas["test_b"])
                for t in np.unique(labels[keep])}
        values = [row["statistic"] for row in rows.values() if row["statistic"] is not None]
        result[key] = rows
        result["ranges"][key] = [min(values), max(values)] if values else [None, None]
    if not n:
        result["reason"] = "no scored cells"
    return result


def _holm(p):
    """Adjust one side of the fixed family (REGISTRATION.md, Multiplicity)."""
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def _family_row(rows):
    """Keep unavailable signals in both Holm runs (REGISTRATION.md, Multiplicity)."""
    p = np.ones((len(rows), 2))
    reasons = []
    for i, row in enumerate(rows):
        if row is None or row["p_improves"] is None or row["p_worse"] is None:
            reasons.append((row or {}).get("reason") or "signal unavailable")
        else:
            p[i] = row["p_improves"], row["p_worse"]
            reasons.append(None)
    better, worse = _holm(p[:, 0]), _holm(p[:, 1])
    for i, reason in enumerate(reasons):
        entry = dict(raw_improves=float(p[i, 0]), raw_worse=float(p[i, 1]),
                     adjusted_improves=float(better[i]), adjusted_worse=float(worse[i]))
        if reason:
            entry.update(outcome=None, reason=reason)
        elif better[i] <= 0.05:
            entry["outcome"] = VERDICTS[0]
        elif worse[i] <= 0.05:
            entry["outcome"] = VERDICTS[1]
        else:
            entry["outcome"] = VERDICTS[2]
        yield entry


def signal_family(results):
    """Repeat Holm for every subset and deletion (REGISTRATION.md, Multiplicity and Holds)."""
    family = {s: {key: {} for key in ("subsets", *_LEAVE_OUT)} for s in _SIGNALS}
    members = [results[s] for s in _SIGNALS]
    for group in ("subsets", *_LEAVE_OUT):
        keys = (SUBSETS if group == "subsets" else
                sorted({key for result in members if result for key in result[group]}))
        for key in keys:
            # Omitting a year outside a signal's coverage leaves its full test B intact.
            rows = [r[group].get(key, r["subsets"]["test_b"]) if r else None
                    for r in members]
            for signal, entry in zip(_SIGNALS, _family_row(rows)):
                family[signal][group][key] = entry
    for result in family.values():
        result["holds"] = _holds(result["subsets"])
    return family


def monte_carlo_check(statistics, se):
    """Compare five sets to a tenth of the base error (REGISTRATION.md, Monte Carlo check)."""
    x = np.asarray(statistics, dtype=np.float64)
    if x.shape != (5,) or not np.isfinite(x).all() or se is None or not np.isfinite(se) or se <= 0:
        return dict(sd=None, limit=None, exceeded=None,
                    reason="five finite statistics and a positive base standard error required")
    sd, limit = float(x.std(ddof=1)), float(se) / 10
    return dict(sd=sd, limit=limit, exceeded=sd > limit, reason=None)


# Coordinates (b, eta_1, ..., eta_4), reported as (b, beta_1, ..., beta_4).
_PRIOR = np.diag(1 / np.square([0.5, 0.25, 0.25, 0.25, 0.25]))
_REPORT = np.eye(5)
_REPORT[:, 0] = 1


def _weighted_system(system, counts):
    """Refit with precision Q C^{-1} Q (REGISTRATION.md, Encompassing regression)."""
    r, delta, h, C, rows = system
    years, index = np.unique(_TARGETS[rows], return_inverse=True)
    design = delta[:, None] * _REPORT[np.asarray(h, dtype=int)]
    # Group both X and r by target year. Compute X_s' W_st [X_t, r_t]
    # once, then combine the year pairs using their two square-root counts.
    grouped = np.zeros((len(years), len(rows), 6))
    grouped[index, np.arange(len(rows))] = np.column_stack((design, r))
    W = np.linalg.solve(C, np.eye(len(rows)))
    blocks = grouped[:, None, :, :5].swapaxes(-1, -2) @ (W @ grouped)[None]
    q = np.sqrt(counts)
    weights = q[:, :, None] * q[:, None, :]
    likelihood = weights.reshape(len(q), -1) @ blocks.reshape(-1, 30)
    terms = likelihood.reshape(-1, 5, 6)
    precision = _PRIOR + terms[:, :, :5]
    rhs = _PRIOR[:, 0] * 0.5 + terms[:, :, 5]
    return precision, rhs


def encompassing(systems):
    """Report joint estimates and year resamples (REGISTRATION.md, Encompassing regression)."""
    result = {}
    for variable, system in zip(("cpi", "earnings"), systems, strict=True):
        rows = list(map(int, system[-1]))
        n = len(np.unique(_TARGETS[rows]))
        if n:
            samples = _blocks(n, 3, seeds.encompassing_bootstrap())
            counts = np.column_stack([(samples == t).sum(axis=1) for t in range(n)])
            # The first row is the unweighted fit, sharing the exact same update.
            precision, rhs = _weighted_system(system, np.vstack((np.ones(n), counts)))
            estimates = np.linalg.solve(precision, rhs[..., None])[..., 0] @ _REPORT.T
            quantiles = np.quantile(estimates[1:], [0.05, 0.50, 0.95], axis=0)
        else:
            # With no history the posterior is the prior. There are no years to resample.
            precision = _PRIOR[None]
            estimates = np.full((1, 5), 0.5)
            quantiles = (None,) * 3
        cov = _REPORT @ np.linalg.solve(precision[0], _REPORT.T)
        fields = {"mean": estimates[0], "sd": np.sqrt(cov.diagonal()),
                  "p05": quantiles[0], "p50": quantiles[1], "p95": quantiles[2]}
        pooled = {k: float(v[0]) if v is not None else None for k, v in fields.items()}
        by_horizon = {k: v[1:].tolist() if v is not None else None for k, v in fields.items()}
        if not n:
            pooled["reason"] = by_horizon["reason"] = "no target years to resample"
        result[variable] = dict(rows=rows, by_horizon=by_horizon, pooled=pooled)
    return result


_MONTHLY = "the OBR-free forecast that also uses the latest ONS readings"
_ANNUAL = "an annual-only OBR-free forecast"
_REFIT = "refitted under this paper's sampler (on as-published inputs)"
_POSTERIOR = f"B1's posterior, {_REFIT} and centred on the OBR,"
_SECONDARY = {
    "A1prime-A0M": (_POSTERIOR, _MONTHLY),
    "A1prime-A0": (_POSTERIOR, _ANNUAL),
    "A2M_beta1-A0M": (f"The OBR's projection, given the spread of {_MONTHLY},",
                      "that OBR-free forecast"),
    "A2_beta1-A0": (f"The OBR's projection, given the spread of {_ANNUAL},",
                    "that annual-only forecast"),
    "A1prime-A2M_beta1": (f"With both centred on the OBR's projection, B1's spread, {_REFIT},",
                          f"the spread of {_MONTHLY}"),
}
_SIGNAL_NAMES = {
    "S1": "the latest ONS readings",
    "S2": "HM Treasury's average of independent forecasts",
    "S3": "gilt-implied inflation",
    "S4": "the Bank of England's projections",
    "S5": "the Agents' pay survey",
}


def _wording(name, outcome):
    """Render the subject and comparison (REGISTRATION.md, Wording, fixed in advance)."""
    if name in _SECONDARY:
        subject, comparator = _SECONDARY[name]
        if outcome == VERDICTS[2]:
            if not subject.startswith("B1"):
                subject = subject[0].lower() + subject[1:]
            # An opening "with both centred ..." is an aside, so it needs a comma before it too.
            whether = "whether," if subject.startswith("with ") else "whether"
            return f"This record can't tell {whether} {subject} scored better or worse than {comparator}"
        direction = "better" if outcome == VERDICTS[0] else "worse"
        return f"{subject} scored {direction} than {comparator}"

    addition = _SIGNAL_NAMES.get(name, "the OBR's projection")
    comparator = _ANNUAL if name in ("A2-A0", "S1") else _MONTHLY
    if outcome == VERDICTS[2]:
        if name == "A2M-A0M":
            comparator = "the OBR-free forecast"
        return f"This record can't tell whether adding {addition} improves {comparator}"
    start = f"On this record, adding {addition}"
    learned = name not in ("S1", "S5")
    if outcome == VERDICTS[0]:
        if learned:
            start += (", with a weight that starts at equal weights and is learned only "
                      "from earlier forecasts,")
        return f"{start} improved {comparator}"
    if learned:
        start += " with this learned weight"
    subject = _SIGNAL_NAMES.get(name, "the projection")
    verb = "carry" if name in ("S1", "S4") else "carries"
    return (f"{start} scored worse than {comparator}; "
            f"this does not show that {subject} {verb} no information")


def _holds_text(holds):
    """Describe both subset checks (REGISTRATION.md, Holds)."""
    without, test_a = holds["test_b_ex_2021_23"], holds["test_a"]
    if without is None and test_a is None:
        return "the verdict can't be checked without 2021–23 or on test A"
    if without is None or test_a is None:
        verb = "holds" if without or test_a else "does not hold"
        known, missing = "without 2021–23", "on test A"
        if without is None:
            known, missing = missing, known
        return f"the verdict {verb} {known} and can't be checked {missing}"
    return "the verdict holds " + {
        (True, True): "without 2021–23 and on test A",
        (True, False): "without 2021–23 but not on test A",
        (False, True): "on test A but not without 2021–23",
        (False, False): "neither without 2021–23 nor on test A",
    }[without, test_a]


def sentence(name, result, treatment, family=None):
    """Use adjusted outcomes and holds for signals (REGISTRATION.md, Wording, fixed in advance)."""
    signal = name in _SIGNALS
    decision = family if signal else result
    if decision is None or CONTRASTS[name][2] == "beside":
        raise ValueError("expected a verdict-bearing contrast with its decision")
    outcome = decision["subsets"]["test_b"]["outcome"]
    if outcome not in VERDICTS:
        raise ValueError("cannot render an undefined outcome")
    stat = result["subsets"]["test_b"]
    places = 2
    while any(x != 0 and round(x, places) == 0 for x in (stat["low"], stat["high"])):
        places += 1
    mean, low, high = (f"{stat[key]:z.{places}f}".replace("-", "−")
                       for key in ("statistic", "low", "high"))
    details = [f"mean score difference {mean}, 90% interval {low} to {high}"]
    if signal:
        details.append("verdict after Holm's adjustment over the five signals")
    if treatment == "suspended":
        details.append("with the 2021 earnings outturn set to that year's CPI, as the law applied it")
    details.append(_holds_text(decision["holds"]))
    return f"{_wording(name, outcome)} ({'; '.join(details)})."
