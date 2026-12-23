"""Score files built in memory from random numbers by the scorer's own summary functions.

No observation, forecast or outturn enters, so nothing here says anything about the paper's series.
"""

import hashlib
from collections import defaultdict
from unittest.mock import patch

import numpy as np

from scripts import fit_arms, score
from uprating_model import cell_scores, configs, contrasts
from uprating_model.inference import CELLS, VERDICTS

PRIMARY = "A2M-A0M"
KAPPAS = {"test_b": 1.0, "test_a": 1.2, "test_b_ex_2021_23": 1.0}
YEARS = list(range(2027, 2039))


def _record(rng, origin, suspended):
    """One origin of random paths, scored by the real functions."""
    y = rng.normal([2, 4], 1, (4, 2))
    pairs = rng.normal([2, 4], 1.5, (6, 2, 4, 2))
    means = np.broadcast_to(rng.normal([2, 4], 0.5, (6, 1, 4, 2)), (6, 3, 4, 2))
    cov = np.broadcast_to(np.eye(2), (6, 3, 4, 2, 2))
    return score._score(pairs, y, origin, suspended, means, cov)


def _moved(row, bump):
    """Tell each forecast and set apart in every field that carries a decimal."""
    def move(x):
        if isinstance(x, list):
            return [move(y) for y in x]
        return x + bump if type(x) is float else x

    return {k: move(v) for k, v in row.items()}


def _schedule(doubled):
    fits, shifts, _ = fit_arms._plan("all")
    if doubled:
        more, extra, _ = fit_arms._plan("all", True)
        fits, shifts = [*fits, *more], [*shifts, *extra]
    result = defaultdict(set)
    for item in (*fits, *shifts):
        if not isinstance(item, configs.Fit) or not item.forward:
            result[item.cfg].add(item.arm)
    return result


def _encompassing(rng):
    systems = []
    for _ in range(2):
        rows = np.arange(len(CELLS))
        systems.append((rng.normal(size=52), rng.normal(size=52), CELLS[:, 1], np.eye(52), rows))
    return contrasts.encompassing(systems)


def build(seed=0, *, shift=0.0, noise=0.0, log_noise=None, doubled=False, late=0.0, surge=0.0,
          dropped=(), only=(), empty=(), no_forward=False):
    """Return the five files.

    shift moves the main comparison's difference, late adds to it at origins from 2016 and surge in
    2021-23. noise separates the five seed sets, and log_noise does so for the log score alone.
    dropped lists forecasts (arm, origin) lost in every set and only lists (cfg, arm, origin) lost in
    one. empty lists signals with no cell left.
    """
    rng = np.random.default_rng([95, 23, seed])
    schedule = _schedule(doubled)
    base = {(t, o): _record(rng, o, t == "suspended") for t in score.TREATMENTS for o in range(2010, 2023)}
    shifts = {arm: rng.normal(0, 0.05) for arm in sorted(set().union(*schedule.values()))}
    offsets = {arm: rng.normal(0, 0.03, len(CELLS)) for arm in sorted(set().union(*schedule.values()))}
    cells = {}
    for cfg, arms in schedule.items():
        for arm in sorted(arms):
            offset = offsets[arm]
            flip = np.random.default_rng([95, 26, *map(ord, cfg + arm)])
            chance = flip.uniform(0, 0.5)
            for t in score.TREATMENTS:
                table = cells[cfg, t, arm] = {}
                for o in range(2010, 2023):
                    if (arm, o) in dropped or (cfg, arm, o) in only or arm in empty:
                        continue
                    source = base[t, o]
                    bump = shifts[arm] + 0.01 * sum(map(ord, cfg)) / 100
                    row = {"cells": {h: _moved(c, bump) for h, c in source["cells"].items()},
                           "path": _moved(source["path"], bump), "rule": _moved(source["rule"], bump)}
                    for h in range(1, 5):
                        cell = row["cells"][str(h)]
                        i = 4 * (o - 2010) + h - 1
                        move = offset[i]
                        cell["energy"] += rng.normal(0, noise)
                        cell["log"] += rng.normal(0, noise if log_noise is None else log_noise)
                        cell["inside_80"] = [None if x is None else bool(x) ^ bool(flip.random() < chance)
                                             for x in cell["inside_80"]]
                        if arm == "A2M":
                            move += shift + late * (o >= 2016) + surge * (2021 <= o + h <= 2023)
                        cell["energy"] += move
                        cell["log"] += move
                    table[o] = row
    masks = score._masks()
    file = lambda **rows: {"run": "made-up", "identity": {}, "doubled": doubled, **rows}
    published = [{"origin_year": o, "treatment": t, **{k: float(rng.normal()) for k in (
        "energy", "gap_bias_pp", "annual_gap_coverage", "annual_gap_coverage_50")}}
        for t in ("published", "suspended") for o in range(2010, 2023)]
    with patch.object(score, "_references", lambda v: {
            k: rng.normal([2, 4], 1, (52, 2)) for k in
            ("obr", "statutory_walk", "fixed_month_walk", "fixed_centre")}), \
         patch.object(score, "_published", lambda: published), \
         patch.object(score.combos, "y_matrix", lambda v, t: rng.normal([2, 4], 1, (52, 2))):
        scores = score._scores(cells, schedule, masks)
    results = score._comparisons(cells, schedule, masks, KAPPAS)
    results["monte_carlo"] = score._monte_carlo(results, KAPPAS, doubled)
    score._verdicts(results)
    failed = {"reason": "forward fit failed the convergence gate"}
    results["encompassing"] = {b: {t: (failed if no_forward and b == "A0" else _encompassing(rng))
                                   for t in score.TREATMENTS} for b in ("A0", "A0M")}
    paths = {}
    for name in ("A0", "A0M"):
        for suffix in ("", "-primary", "-by_target_year", "-s14"):
            long = suffix in ("", "-s14")
            years = YEARS if long else YEARS[:4]
            cfg = results["monte_carlo"]["measured"][PRIMARY]["energy"].get("cfg") if name == "A0M" else "k0"
            contrast = PRIMARY if name == "A0M" else "A2-A0"
            verdict = (None if suffix == "-s14" or cfg is None else
                       results[cfg]["measured"][contrast]["energy"]["subsets"]["test_b"]["outcome"])
            supported = dict(zip(VERDICTS, (contrast.split("-")[0], name, "inconclusive"))).get(verdict)
            paths[name + suffix] = (failed if no_forward and name == "A0" else {
                "verdict": verdict, "supported": supported, "summary":
                cell_scores.forward_summary(rng.normal([2, 4], 1.5, (50, 2, 2, len(years), 2)), years)})
    weights = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for cfg, arms in schedule.items():
        for t in score.TREATMENTS:
            for arm in arms:
                if arm in ("A2", "A2M", "S2", "S3", "S4"):
                    for o in range(2010, 2023):
                        if (arm, o) in dropped or (cfg, arm, o) in only:
                            continue
                        weights[cfg][t][arm][str(o)] = {v: {
                            "mean": rng.normal(0.5, 0.2, 4).tolist(), "sd": [0.5, 0.4, 0.3, 0.2]}
                            for v in ("cpi", "earnings")}
    provenance = {"manifest_sha256": hashlib.sha256(b"made up").hexdigest(),
                  "failed_fits": [f"fits/{c}/{a}/{o}" for c, a, o in
                                  (*(("k0", *x) for x in dropped), *only) if a in ("A0", "A0M")],
                  "score": {"code": {"commit": "c" * 40}, "inputs": {"digest": "d" * 64}}}
    return {"scores": file(**scores), "contrasts": file(**results), "beta": file(**weights),
            "forward": file(**paths), "provenance": file(**provenance)}


def extracts(seed=0, doubled=False, failed=(), missing=()):
    """Diagnostics and percentiles in the layout of paper/extract.py."""
    rng = np.random.default_rng([95, 24, seed])
    row = dict(worst_rhat=1.004, smallest_ess_bulk=2100.4, smallest_ess_tail=1800.2,
               acceptance=[0.21, 0.27], share_discarded=0.012, failed_names=[])
    fits = [dict(group=g, arm=a, fits=13, reruns=1, rerun_passed=1, failed=0, **row)
            for g in ("main", "seeds", "sensitivity", *(("doubled",) if doubled else ()))
            for a in ("A0", "A0M", "A1prime", "S5")]
    for cfg, arm, _ in failed:
        fits[["A0", "A0M", "A1prime", "S5"].index(arm) + 8 * ("-s" in cfg)]["failed"] += 1
    fits += [dict(group="forward", arm=a, fits=2, reruns=0, rerun_passed=0, failed=0, **row)
             for a in ("A0", "A0M")]

    def table():
        return {str(o): {str(h): {v: dict(zip(("p05", "p10", "p25", "p50", "p75", "p90", "p95"),
                                              sorted(rng.normal(3, 1.5, 7)))) for v in ("cpi", "earnings")}
                         for h in range(1, 5)} for o in range(2010, 2023) if o not in missing}

    sets = ("k0", "k0d") if doubled else ("k0",)
    return {"manifest": hashlib.sha256(b"made up").hexdigest(), "fits": fits,
            "forecasts": {k: {a: table() for a in ("A0M", "A2M")} for k in sets}}


def agreement(doubled=False):
    """The second program's clean report on each set of draws."""
    counts = {"energy": 1300, "log": 1300, "contrast": 9000, "holm": 800, "encompassing": 160}
    return {cfg: {"disagreements": 0, "largest_relative_difference": 3.1e-13, "counts": counts,
                  "identity": {"cfg": cfg}} for cfg in (("k0", "k0d") if doubled else ("k0",))}
