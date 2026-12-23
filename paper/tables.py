"""Render the paper's result tables from one scoring run (REGISTRATION.md, Outputs).

Each function returns Markdown. Every table that averages scores says which cells it uses, and a
missing number always comes with its reason.
"""

import csv
from pathlib import Path

import numpy as np

from uprating_model import inference
from uprating_model.inference import CELLS

from .results import (
    MISSING, EX_2021, PRIMARY, SECONDARY, SIGNALS, SUBSETS, TREATMENTS, VARIABLES,
    interval, listing, mean, number, outcome, p_value, part, percent, span, untested,
)

FAMILY = Path(__file__).resolve().parents[1] / "data/signal_family.csv"

ORIGINS = [str(o) for o in inference.ORIGINS]
HORIZONS = ("1", "2", "3", "4")
FORECASTS = ("A0", "A0M", "A2", "A2M", "A1prime", "A2_beta1", "A2M_beta1")
SIGNAL_ARMS = ("S2", "S3", "S4", "S5")
LABELS = {
    "A0": "A0", "A0M": "A0M", "A2": "A2", "A2M": "A2M", "A1prime": "A1′",
    "A2_beta1": "A2(β=1)", "A2M_beta1": "A2M(β=1)", "S2": "A0M + Treasury average",
    "S3": "A0M + gilt-implied inflation", "S4": "A0M + Bank projections",
    "S5": "A0M + Agents' survey", "A1": "Earlier model, refitted",
}
REFERENCES = {
    "obr": "OBR's figures", "statutory_walk": "Last uprating figures repeated",
    "fixed_month_walk": "Latest monthly readings repeated", "fixed_centre": "2% and 4%",
}
SETS = {"test_b": "All origins", "test_b_ex_2021_23": "Without target years 2021–23",
        "test_a": "Origins 2016–2022"}
COMPARISONS = {
    PRIMARY: "Main: combined against OBR-free, latest readings (A2M − A0M)",
    "A2-A0": "Combined against OBR-free, annual history (A2 − A0)",
    "A1prime-A0M": "OBR-centred against OBR-free, latest readings (A1′ − A0M)",
    "A1prime-A0": "OBR-centred against OBR-free, annual history (A1′ − A0)",
    "A2M_beta1-A0M": "OBR's centre with the OBR-free spread, latest readings (A2M(β=1) − A0M)",
    "A2_beta1-A0": "OBR's centre with the OBR-free spread, annual history (A2(β=1) − A0)",
    "A1prime-A2M_beta1": "Two spreads around the OBR's centre (A1′ − A2M(β=1))",
    "S1": "Latest ONS readings", "S2": "Treasury average", "S3": "Gilt-implied inflation",
    "S4": "Bank projections", "S5": "Agents' survey",
}
COMPARED = (PRIMARY, *SECONDARY, *SIGNALS)
SENSITIVITIES = (
    ("01", "History starts in 1989"), ("02", "History starts in 1997"),
    ("03", "History starts in 2001"), ("04", "Median shock scale of 0.75 points"),
    ("05", "Median shock scale of 3.0 points"),
    ("06", "Shock correlation centred on 0.38, as in the OBR-centred model"),
    ("07", "Long-run pay growth: wider prior"),
    ("08", "Long-run pay growth centred on 3.5%"),
    ("09", "Long-run pay growth centred on 4.5%"),
    ("10", "Weight on the OBR starts at zero"), ("11", "Weight on the OBR starts at one"),
    ("12", "Weight held between zero and one"),
    ("13", "Weight learned as if errors were independent"),
    ("14", "October 2026 vintage of CPI and AWE"), ("15", None),
    ("16", "Readings available on the OBR's publication day"), ("17", None),
    ("18", "Gilt signal: shorter RPI–CPI history"), ("19", "Gilt signal: forward ending in May"),
    ("20", "Gilt signal: forward ending in September"), ("21", None), ("22", None),
    ("23", "Near-normal shocks (30 degrees of freedom)"),
    ("24", "January CPI as the only reading"), ("25", None), ("26", None),
)


def markdown(header, align, rows):
    """One pipe table. align holds l or r for each column."""
    width = len(header)
    if len(align) != width or any(len(row) != width for row in rows):
        raise ValueError("a table row has the wrong number of columns")
    marks = {"l": ":--", "r": "--:"}
    lines = [header, None, *rows]
    return "\n".join("|" + "|".join(marks[a] for a in align) + "|" if row is None else
                     "| " + " | ".join(str(cell) for cell in row) + " |" for row in lines)


def holds(checks, order=("test_b_ex_2021_23", "test_a")):
    """Print both subset checks in the column's order."""
    return "; ".join({True: "yes", False: "no", None: "can't be checked"}[checks[k]] for k in order)


def cell_mean(arm, field, k, h=None, keep=None):
    """Average one per-cell field over equal cells and count them; suspended pay cells are null."""
    found = [cell[field][k] for o, row in arm["origins"].items() for hh, cell in row["cells"].items()
             if (h is None or hh == h) and (keep is None or keep(int(o), int(hh)))
             and cell[field][k] is not None]
    return (float(np.mean(found)) if found else None), len(found)


# Main text

def primary(r):
    """The main comparison and the rows the registration puts beside it."""
    def brief(label, stat):
        return [label, "", "", mean(stat), interval(stat), "", "", "", outcome(stat)]

    rows = []
    names = ("All origins (main verdict)", SETS["test_b_ex_2021_23"], SETS["test_a"])
    for label, key in zip(names, SUBSETS):
        stat = r.primary["subsets"][key]
        cells = sum(1 for o, h, _, _ in r.primary["cells"]
                    if inference.SUBSETS[key][_index(o, h)])
        rows.append([label, cells, stat["n"], mean(stat), interval(stat),
                     *(p_value(stat[p]) for p in ("p_improves", "p_worse", "p_two_sided")),
                     outcome(stat)])
    beside = r.primary["beside"]
    rows += [
        brief("Weight fixed at its learned mean", _b(r.follow(beside["posterior_mean"]))),
        brief("Weight held between 0 and 1", _b(r.follow(beside["truncated"]))),
        brief("Log score (main comparison, secondary score)", _b(r.log("measured", PRIMARY))),
        brief("2021 pay set aside, as the law did", _b(r.energy("suspended", PRIMARY))),
        brief("The same, without target year 2021", _b(r.energy("suspended", EX_2021))),
    ]
    return markdown(["Comparison", "Cells", "Target years", "Mean difference", "90% interval",
                     "p, improved", "p, worse", "p, two-sided", "Outcome"], "lrrrlrrrl", rows)


def _index(o, h):
    return int(np.flatnonzero((CELLS == (o, h)).all(axis=1))[0])


def _b(row):
    return row["subsets"]["test_b"]


def signals(r):
    """Five signals, with Holm's outcome and unadjusted intervals."""
    rows = []
    for s in SIGNALS:
        row = r.energy("measured", s)
        stat, holm = _b(row), row["holm"]["subsets"]["test_b"]
        tested = holm["outcome"] is not None  # An untested signal holds its place with p = 1.
        rows.append([COMPARISONS[s], len(row["cells"]), stat["n"], mean(stat),
                     interval(stat) if tested else MISSING,
                     *(p_value(holm[k]) if tested else MISSING
                       for k in ("adjusted_improves", "adjusted_worse")),
                     holm["outcome"] or f"{MISSING}: {untested(row)}", holds(row["holm"]["holds"])])
    return markdown(["Signal", "Cells", "Target years", "Mean difference", "90% interval, unadjusted",
                     "Holm p, improved", "Holm p, worse", "Outcome after Holm",
                     "Holds without 2021–23; on 2016–2022 origins"], "lrrrlrrll", rows)


def scores(r):
    """Average scores of the seven forecasts, with four point-only reference rows."""
    rows = []
    table = r.scores["k0"]["measured"]
    for arm in FORECASTS:
        a = table[arm]
        rows.append([
            LABELS[arm], number(a["means"]["energy"]["mean"]),
            number(a["means"]["energy"]["part_2021_23"]), number(a["means"]["log"]["mean"]),
            *(number(a["crps"][v]) for v in VARIABLES),
            *(number(a["rmse"]["test_b"]["arm"][v]["pooled"]) for v in VARIABLES),
            *(percent(cell_mean(a, "inside_80", k)[0]) for k in range(2))])
    for key, label in REFERENCES.items():
        rmse = table["A0M"]["rmse"]["test_b"][key]
        rows.append([label, "", "", "", "", "", *(number(rmse[v]["pooled"]) for v in VARIABLES),
                     "", ""])
    return markdown(["Forecast", "Energy score", "of which 2021–23", "Log score", "CRPS, CPI",
                     "CRPS, pay", "RMSE, CPI", "RMSE, pay", "80% interval coverage, CPI",
                     "80% interval coverage, pay"], "lrrrrrrrrr", rows)


def secondary(r):
    """Six unadjusted comparisons under both treatments of 2021."""
    rows = []
    for name in SECONDARY:
        a, b = (r.energy(t, name) for t in TREATMENTS)
        rows.append([COMPARISONS[name], mean(_b(a)), interval(_b(a)), outcome(_b(a)),
                     holds(a["holds"]), mean(_b(b)), interval(_b(b)), outcome(_b(b))])
    return markdown(["Secondary comparison (unadjusted)", "Mean, measured", "90% interval", "Outcome",
                     "Holds", "Mean, 2021 pay set aside", "90% interval", "Outcome"], "lrlllrll", rows)


def forward(r):
    """Both inputs to 2038, with the combined medians to 2030."""
    base, combined = _paths(r, "A0M"), _paths(r, "A0M-primary")
    rows = []
    for year in range(2027, 2039):
        label = f"{year} (with OBR: an extrapolation)" if year == 2027 else str(year)
        b = base["years"][str(year)] if base else None
        c = combined["years"].get(str(year)) if combined else None
        row = [label]
        for v in VARIABLES:
            row += ([number(b[v]["p50"], 1), f"{number(b[v]['p05'], 1)} to {number(b[v]['p95'], 1)}"]
                    if b else [MISSING, MISSING])
        row += [number(c[v]["p50"], 1) if c else (MISSING if year < 2031 else "") for v in VARIABLES]
        row += ([percent(b["prob_earnings_below_2_5"]), percent(b["prob_cpi_below_zero"])]
                if b else [MISSING, MISSING])
        rows.append(row)
    return markdown(["Year", "CPI median", "CPI 90% range", "Pay growth median",
                     "Pay growth 90% range", "CPI median, with OBR", "Pay median, with OBR",
                     "Chance pay grows less than 2.5%", "Chance CPI inflation is below zero"],
                    "lrlrlrrrr", rows)


def _paths(r, key):
    return r.forward[key].get("summary")


# Appendices

def _variation(r, s, name):
    """One variation's row; the bounded weight follows the main comparison's draws."""
    if s == "12":
        return r.follow(r.primary["beside"]["truncated"])
    return r.contrasts[f"k0-s{s}"]["measured"][name]["energy"]


def sensitivity(r):
    """Every registered variation, one row each."""
    fixed = {
        "15": ["2021 pay set aside; and without target year 2021", "in @tbl-primary", "", ""],
        "17": ["OBR's quarterly projections nearest the uprating months",
               "not tested on this record", "", ""],
        "25": ["OBR weights for 2027–2030 matched by calendar distance", "forward paths only", "", ""],
        "26": ["Power simulation with independent forecaster errors", "in @sec-app-full", "", ""],
    }
    rows = []
    for s, label in SENSITIVITIES:
        if s in fixed:
            body = fixed[s]
        elif s in ("21", "22"):
            length = {"21": "2", "22": "4"}[s]
            row = r.primary["bootstrap"][length]
            stat = {"low": row["p05"], "high": row["p95"], "reason": row.get("reason")}
            body = [f"Bootstrap blocks of {'two' if length == '2' else 'four'} years",
                    mean(_b(r.primary)), interval(stat), "no outcome"]
        else:
            name = "S3" if s in ("18", "19", "20") else PRIMARY
            stat = _b(_variation(r, s, name))
            body = [label, mean(stat), interval(stat),
                    outcome(stat) + (", unadjusted" if name == "S3" else "")]
        rows.append([str(int(s)), *body])
    return markdown(["No.", "Change", "Mean difference", "90% interval", "Outcome"], "llrll", rows)


def kept_outcome(r):
    """Count the refitted variations of the main comparison that keep its outcome."""
    names = [f"{i:02}" for i in range(1, 15)] + ["16", "23", "24"]
    found = [_b(_variation(r, s, PRIMARY))["outcome"] for s in names]
    return sum(x == r.verdict for x in found), len(found)


GROUPS = {"main": "Main", "seeds": "Four other seed sets", "doubled": "Doubled draws",
          "sensitivity": "Sensitivities", "forward": "Forecasts to 2038", "reproduction": "Earlier model"}


def convergence(r):
    """Fit diagnostics by group and forecast, read from the records beside the draws."""
    rows = []
    for row in r.extracts["fits"]:
        rows.append([GROUPS[row["group"]], LABELS.get(row["arm"], row["arm"]), row["fits"],
                     row["reruns"], row["failed"], number(row["worst_rhat"], 4),
                     f"{row['smallest_ess_bulk']:,.0f}", f"{row['smallest_ess_tail']:,.0f}",
                     f"{number(row['acceptance'][0])} to {number(row['acceptance'][1])}",
                     percent(row["share_discarded"], 2)])
    return markdown(["Fits", "Model", "Number", "Rerun", "Failed", "Worst R-hat",
                     "Smallest effective sample, bulk", "Smallest effective sample, tails",
                     "Acceptance", "Draws discarded"], "llrrrrrrlr", rows)


def fit_counts(r):
    """How many fits, before any doubling, passed at once or after a rerun."""
    rows = [row for row in r.extracts["fits"] if row["group"] != "doubled"]
    total, failed = (sum(row[k] for row in rows) for k in ("fits", "failed"))
    rerun = sum(row["rerun_passed"] for row in rows)
    return {"fits": total, "first": total - failed - rerun, "rerun": rerun, "failed": failed}


def monte_carlo(r):
    """The main comparison under each set of seeds, then every log-score check."""
    item = r.check["measured"][PRIMARY]["energy"]
    rows = []
    for label, key in (("Original draws", "original"), ("Doubled draws", "doubled")):
        if key in item:
            c = item[key]
            for i, (name, value, found) in enumerate(zip(c["sets"], c["statistics"], c["outcomes"])):
                rows.append([label, i + 1, number(value, 4), found or MISSING])
            sd = (f"{number(c['sd'], 4)}; limit {number(c['limit'], 4)}" if c["sd"] is not None
                  else f"{MISSING}: {c['reason']}")
            rows.append([label, "standard deviation", sd, {True: "over", False: "within",
                                                          None: MISSING}[c["exceeded"]]])
    first = markdown(["Main comparison", "Seed set", "Mean difference", "Outcome or check"],
                     "llrl", rows)
    rows = []
    for t in TREATMENTS:
        for name, entry in r.check[t].items():
            c = entry["log"]["original"]
            after = entry["log"].get("doubled")
            rows.append([_log_name(name), TREATMENTS[t], number(c["sd"], 4), number(c["limit"], 4),
                         {True: "over", False: "within", None: MISSING}[c["exceeded"]],
                         {None: "", True: "over", False: "within"}[after and after["exceeded"]],
                         entry["log"]["reported"] or MISSING])
    second = markdown(["Log-score difference", "2021", "Standard deviation", "Limit", "First check",
                       "After doubling", "Draws reported"], "llrrlll", rows)
    return first, second


def _log_name(name):
    extra = {EX_2021: "Main comparison without target year 2021",
             "A2M_betamean-A0M": "Main comparison, weight fixed at its learned mean",
             "A2_betamean-A0": "A2 − A0, weight fixed at its learned mean"}
    return extra.get(name) or COMPARISONS[name]


def two_scorers(r):
    """What the second program recomputed, and how closely it agreed."""
    names = {"energy": "Energy scores", "log": "Log scores",
             "contrast": "Differences, intervals, p-values and outcomes",
             "holm": "Holm's adjustment", "encompassing": "Full-record weights"}
    sets = [(label, r.agreement[cfg]) for cfg, label in (("k0", "Original draws"), ("k0d", "Doubled draws"))
            if cfg in r.agreement]
    return markdown(["Numbers compared", *(label for label, _ in sets)], "l" + "r" * len(sets),
                    [[label, *(f"{a['counts'][k]:,}" for _, a in sets)] for k, label in names.items()]
                    + [["Disagreements", *(a["disagreements"] for _, a in sets)],
                       ["Largest relative difference",
                        *(f"{a['largest_relative_difference']:.1e}" for _, a in sets)]])


def beside(r):
    """H1: subsets, leave-one-out ranges, p-values and weight variants for all twelve comparisons."""
    first, second = [], []
    for name in COMPARED:
        row = r.energy("measured", name)
        first.append([COMPARISONS[name], *(mean(row["subsets"][k]) for k in SUBSETS),
                      span(row["ranges"]["leave_one_target_year_out"], "to"),
                      span(row["ranges"]["leave_one_origin_out"], "to"),
                      part(row), percent(row["weight_2010_2013"])])
        for t in TREATMENTS:
            stat = _b(r.energy(t, name))
            second.append([COMPARISONS[name], TREATMENTS[t],
                           *(p_value(stat[p]) for p in ("p_improves", "p_worse", "p_two_sided"))])
    third = []
    for t in TREATMENTS:
        for name, base in ((PRIMARY, "A0M"), ("A2-A0", "A0")):
            row = r.energy(t, name)
            for label, key in (("weight fixed at its learned mean", "posterior_mean"),
                               ("weight held between 0 and 1", "truncated")):
                stat = _b(r.follow(row["beside"][key]))
                third.append([COMPARISONS[name] + ", " + label, TREATMENTS[t], mean(stat),
                              interval(stat), outcome(stat)])
    columns = []  # Comparisons on the same cells share a column.
    for name in (PRIMARY, *SIGNALS):
        found = r.energy("measured", name)["origin_weights"]
        label = "Main comparison" if name == PRIMARY else COMPARISONS[name]
        same = next((c for c in columns if c[1] == found), None)
        if same:
            same[0].append(label)
        else:
            columns.append(([label], found))
    fourth = [[o, *(percent(w[o], 1) if o in w else "0%" for _, w in columns)] for o in ORIGINS]
    return (
        markdown(["Comparison", "All origins", "Without 2021–23", "Origins 2016–2022",
                  "Range, one target year out", "Range, one origin out", "Part from 2021–23",
                  "Weight on 2010–2013 origins"], "lrrrllrr", first),
        markdown(["Comparison", "2021", "p, improved", "p, worse", "p, two-sided"], "llrrr", second),
        markdown(["Comparison", "2021", "Mean difference", "90% interval", "Outcome"], "llrll", third),
        markdown(["Origin", *("; ".join(names) for names, _ in columns)], "l" + "r" * len(columns),
                 fourth),
    )


def leave_out(r):
    """H2: the main comparison without each target year and each origin."""
    rows = []
    for label, key in (("Target year", "leave_one_target_year_out"), ("Origin", "leave_one_origin_out")):
        for year, stat in r.primary[key].items():
            rows.append([f"{label} {year}", mean(stat), interval(stat), outcome(stat)])
    return markdown(["Left out", "Mean difference", "90% interval", "Outcome"], "lrll", rows)


def changed_by_deletion(r):
    """How many target years and origins change the main outcome when left out."""
    return tuple(sum(s["outcome"] != r.verdict for s in r.primary[k].values())
                 for k in ("leave_one_target_year_out", "leave_one_origin_out"))


def log_scores(r):
    """H3: the log score for twelve comparisons and for each forecast."""
    rows = []
    for t in TREATMENTS:
        for name in COMPARED:
            row = r.log(t, name)
            stat = _b(row)
            rows.append([COMPARISONS[name], TREATMENTS[t], mean(stat), interval(stat), outcome(stat),
                         part(row), f"{row['arm']['draws']:,}"])
    arms = []
    for t in TREATMENTS:
        for arm in (*FORECASTS, *SIGNAL_ARMS):
            a = r.scores["k0"][t][arm]
            c = a["concentration"]
            arms.append([LABELS[arm], TREATMENTS[t], len(a["scored"]), number(a["means"]["log"]["mean"]),
                         number(a["means"]["log"]["part_2021_23"]),
                         *(MISSING if c[k] is None else f"{c[k]:,.0f}" for k in ("minimum", "median"))])
    return (
        markdown(["Comparison (secondary score, unadjusted)", "2021", "Mean difference, nats",
                  "90% interval", "Outcome", "Part from 2021–23", "Draws per forecast"],
                 "llrllrr", rows),
        markdown(["Forecast", "2021", "Cells", "Log score", "Part from 2021–23",
                  "Fewest effective draws", "Median effective draws"], "llrrrrr", arms),
    )


def point_errors(r):
    """H4: root mean squared error by input and horizon on three sets of origins."""
    table = r.scores["k0"]["measured"]
    rows = []
    for key, label in SETS.items():
        lines = [(LABELS[a], table[a]["rmse"][key]["arm"]) for a in (*FORECASTS, *SIGNAL_ARMS)]
        lines += [(name, table["A0M"]["rmse"][key][ref]) for ref, name in REFERENCES.items()]
        for name, rmse in lines:
            rows.append([label, name, *(number(rmse[v][h]) for v in VARIABLES
                                        for h in (*HORIZONS, "pooled"))])
    return markdown(["Origins", "Forecast", *(f"{v}, {h}" for v in ("CPI", "Pay")
                                              for h in ("1 year", "2", "3", "4", "all"))],
                    "ll" + "r" * 10, rows)


def crps_coverage(r):
    """H5: CRPS and 80% interval coverage by input and horizon, with counts."""
    rows = []
    for arm in (*FORECASTS, *SIGNAL_ARMS):
        a = r.scores["k0"]["measured"][arm]
        for k, v in enumerate(("CPI", "Pay")):
            cells = [(cell_mean(a, "crps", k, h), cell_mean(a, "inside_80", k, h)[0]) for h in HORIZONS]
            rows.append([LABELS[arm], v, *(number(c[0][0]) for c in cells),
                         *(percent(c[1]) for c in cells), ", ".join(str(c[0][1]) for c in cells)])
    return markdown(["Forecast", "Input", *(f"CRPS, {h}" for h in ("1 year", "2", "3", "4")),
                     *(f"Coverage, {h}" for h in ("1 year", "2", "3", "4")), "Cells"],
                    "ll" + "r" * 8 + "l", rows)


FEATURES = (
    # field, heading, scale, decimals
    ("Whole-path scores", (("energy", "Energy", 1, 2), ("vs_serial", "Variogram, year to year", 1, 2),
                           ("vs_cross", "Variogram, CPI with pay", 1, 2),
                           ("vs_crosslag", "Variogram, CPI with pay a year apart", 1, 2))),
    ("Gap between pay growth and CPI", (
        ("gap_crps", "CRPS, points", 1, 2), ("gap_bias_pp", "Bias, points", 1, 2),
        ("annual_gap_coverage", "80% interval coverage, %", 100, 0),
        ("annual_gap_coverage_50", "50% interval coverage, %", 100, 0))),
    ("Changes in which input leads", (
        ("switch_crps", "CRPS, changes", 1, 2), ("switch_bias", "Bias, changes", 1, 2),
        ("predicted_switches", "Changes forecast", 1, 2),
        ("realised_switches", "Changes that happened", 1, 2))),
    ("Share of years with pay growth below 2.5%", (
        ("floor_crps", "CRPS, percentage points", 100, 1), ("floor_bias", "Bias, percentage points", 100, 1),
        ("predicted_floor_frequency", "Share forecast, %", 100, 0),
        ("realised_floor_frequency", "Share that happened, %", 100, 0))),
)


def _overlap(values):
    """Average an origin-level score with the same two descriptive errors the scorer uses."""
    from triple_lock import ts_backtest

    if len(values) < 2:
        return {"mean": float(values[0]) if values else None}
    return ts_backtest.mean_with_overlap_se(values)


def _feature(arm, test, field, scale, p):
    if field.startswith("vs_"):
        first = 2016 if test == "test_a" else 2010
        row = _overlap([v["path"][field] for o, v in sorted(arm["origins"].items()) if int(o) >= first])
    else:
        row = arm["rule_summary"][test].get(field)
    if not row or row["mean"] is None:
        return MISSING
    if "se_independent" not in row:
        return number(scale * row["mean"], p)
    return (f"{number(scale * row['mean'], p)} ({number(scale * row['se_independent'], p)}; "
            f"{number(scale * row['se_overlap_hac'], p)})")


def path_features(r):
    """H6: whole-path scores and three features of the inputs, tests B and A, both treatments."""
    out = []
    for title, fields in FEATURES:
        rows = [[SETS[test], TREATMENTS[t], LABELS[arm],
                 *(_feature(r.scores["k0"][t][arm], test, f, scale, p) for f, _, scale, p in fields)]
                for test in ("test_b", "test_a") for t in TREATMENTS
                for arm in (*FORECASTS, *SIGNAL_ARMS)]
        heads = [heading for _, heading, _, _ in fields]
        out.append((title, markdown(["Origins", "2021", "Forecast", *heads], "lllrrrr", rows)))
    return out


def covered():
    """Which signal says anything about which input, by origin and horizon (data/signal_family.csv)."""
    with FAMILY.open(encoding="utf-8") as stream:
        return {(row["signal"], row["origin"], row["h"], v) for row in csv.DictReader(stream)
                for v in VARIABLES if row[v] == "1"}


def weights(r):
    """H7: learned weights by origin, then full-record weights with bootstrap intervals.

    A signal's weight moves no forecast where the signal says nothing, so those entries stay blank.
    """
    family = covered()
    learned = []
    labels = {"A2M": "OBR, latest readings (A2M)", "A2": "OBR, annual history (A2)",
              "S2": "Treasury average", "S3": "Gilt-implied inflation", "S4": "Bank projections"}
    sources = [(r.primary_cfg if arm == "A2M" else "k0", arm, label) for arm, label in labels.items()]
    sources.insert(1, (r.primary["beside"]["truncated"][0], "A2M", "OBR, held between 0 and 1"))
    for cfg, arm, label in sources:
        table = r.beta[cfg]["measured"][arm]
        for v, name in (("cpi", "CPI"), ("earnings", "Pay")):
            for o in ORIGINS:
                keep = [not arm.startswith("S") or (arm, o, h, v) in family for h in HORIZONS]
                if o in table and any(keep):
                    row = table[o][v]
                    learned.append([label, name, o, *(f"{number(m)} ({number(s)})" if k else "" for k, m, s
                                                      in zip(keep, row["mean"], row["sd"]))])
    full = []
    for base, label in (("A0M", labels["A2M"]), ("A0", labels["A2"])):
        for t in TREATMENTS:
            entry = r.contrasts["encompassing"][base][t]
            if "reason" in entry:
                full.append([label, TREATMENTS[t], "", *[f"{MISSING}: {entry['reason']}"] * 5])
                continue
            for v, name in (("cpi", "CPI"), ("earnings", "Pay")):
                e = entry[v]
                full.append([label, TREATMENTS[t], name, encompassing(e["pooled"]),
                             *(encompassing({k: e["by_horizon"][k][i] for k in ("mean", "p05", "p95")})
                               for i in range(4))])
    heads = ["1 year", "2 years", "3 years", "4 years"]
    return (markdown(["Weight on", "Input", "Origin", *heads], "lllrrrr", learned),
            markdown(["Weight on", "2021", "Input", "All horizons", *heads], "lll" + "l" * 5, full))


def encompassing(row):
    """A full-record weight with its descriptive bootstrap interval."""
    if row["p05"] is None:
        return number(row["mean"])
    return f"{number(row['mean'])} ({number(row['p05'])} to {number(row['p95'])})"


def bootstrap(r):
    """H8: percentile intervals at three block lengths."""
    rows = []
    for name in COMPARED:
        row = r.energy("measured", name)
        body = []
        for b in ("2", "3", "4"):
            e = row["bootstrap"][b]
            body.append(interval({"low": e["p05"], "high": e["p95"], "reason": e.get("reason")}))
        body += [percent(row["bootstrap"][b]["share_below_zero"]) for b in ("2", "3", "4")]
        rows.append([COMPARISONS[name], mean(_b(row)), *body])
    return markdown(["Comparison", "Mean difference", "Blocks of 2 years", "3 years", "4 years",
                     "Share below zero, 2", "3", "4"], "lrlllrrr", rows)


REPRODUCED = (("energy", "Energy", 3), ("gap_bias_pp", "Bias of the gap", 3),
              ("annual_gap_coverage", "80% coverage of the gap", 2),
              ("annual_gap_coverage_50", "50% coverage of the gap", 2))


def reproduction(r):
    """H9: the earlier model refitted beside its published rows, joined on the origin."""
    source = r.scores["a1_reproduction"]
    rows, largest = [], dict.fromkeys([f for f, _, _ in REPRODUCED], 0.0)
    for t, published in (("measured", "published"), ("suspended", "suspended")):
        old = {row["origin_year"]: row for row in source["published"] if row["treatment"] == published}
        new = {row["origin_year"]: row for row in source["reproduced"][t]}
        for o in sorted(old.keys() | new.keys()):
            line = [o, {"measured": "8.4% outturn"}.get(t, TREATMENTS[t])]  # The latest vintage.
            for field, _, p in REPRODUCED:
                a, b = (table.get(o, {}).get(field) for table in (old, new))
                line += [number(a, p), number(b, p)]
                if a is not None and b is not None:
                    largest[field] = max(largest[field], abs(a - b))
            rows.append(line)
    rows.append(["Largest gap", "", *(x for f, _, p in REPRODUCED for x in ("", number(largest[f], p)))])
    heads = [f"{label}, {side}" for _, label, _ in REPRODUCED for side in ("published", "refitted")]
    return markdown(["Origin", "2021", *heads], "ll" + "r" * 8, rows)


PATHS = {
    "A0M": "OBR-free, latest readings", "A0M-primary": "Combined, latest readings",
    "A0M-by_target_year": "Combined, weights by calendar distance",
    "A0M-s14": "OBR-free, latest readings, October 2026 vintage",
    "A0": "OBR-free, annual history", "A0-primary": "Combined, annual history",
    "A0-by_target_year": "Combined, annual history, weights by calendar distance",
    "A0-s14": "OBR-free, annual history, October 2026 vintage",
}
LEVELS = ("p05", "p25", "p50", "p75", "p95")


def _pair_note(r, base, label):
    """Label a pair of paths with its verdict and say which the verdict supports."""
    row = next((r.forward[k] for k in (base + "-primary", base) if "summary" in r.forward[k]), None)
    if row is None:
        return ""
    supported = {None: "supports neither path", "inconclusive": "supports neither path over the other",
                 base: "supports the OBR-free path"}.get(row["supported"], "supports the combined path")
    history = "latest readings" if base == "A0M" else "annual history"
    return (f"The pair with {history} ({label}): the comparison of its two forecasts came out as "
            f"“{row['verdict'] or 'no outcome'}”, which {supported}.")


def _lost(cells):
    origins = listing(str(o) for o in sorted({o for o, _ in cells}))
    return f"{len(cells)} cell{'' if len(cells) == 1 else 's'} at {origins}"


def failed_note(r):
    """Name every failed fit and the cells each printed row lost, or say nothing."""
    from .extract import group

    if not r.failed:
        return ""
    fits = []
    for name in r.failed:
        kind, arm = group(name)
        fits.append(f"{LABELS.get(arm, arm)} at {name.rsplit('/', 1)[1]} ({GROUPS[kind].lower()})")
    text = f"These fits missed the convergence standards twice, so we drop their cells: {listing(fits)}."
    energy = {n: r.energy("measured", n)["dropped"] for n in COMPARED}
    lost = [f"{COMPARISONS[n]}, {_lost(cells)}" for n, cells in energy.items() if cells]
    lost += [f"{COMPARISONS[n]} on the log score, {_lost(cells)}" for n in COMPARED
             if (cells := r.log("measured", n)["dropped"]) and cells != energy[n]]
    for s, label in SENSITIVITIES:
        if label:
            name = "S3" if s in ("18", "19", "20") else PRIMARY
            cells = _variation(r, s, name)["dropped"]
            if cells and cells != energy[name]:
                lost.append(f"variation {int(s)}, {_lost(cells)}")
    if lost:
        text += f" Rows that lose cells: {'; '.join(lost)}."
    table = r.scores["k0"]["measured"]
    short = [f"{LABELS[a]} over {len(table[a]['scored'])}" for a in FORECASTS if len(table[a]["scored"]) < 52]
    if short:
        text += f" @tbl-scores averages {listing(short)} cells and the other forecasts over 52."
    return text


def forward_full(r):
    """H10: every registered forward statistic for all eight sets of paths."""
    levels, gaps, spans, gone = [], [], [], []
    for key, label in PATHS.items():
        s = _paths(r, key)
        if s is None:
            gone.append(f"{label} ({r.forward[key]['reason']})")
            continue
        combined = key.endswith(("-primary", "-by_target_year"))
        for year, row in s["years"].items():
            if combined and year == "2027":
                year = "2027, an extrapolation"
            levels.append([label, year, *(number(row[v][q], 1) for v in VARIABLES for q in LEVELS)])
            gaps.append([label, year, *(number(row["earnings_minus_cpi"][q], 1) for q in LEVELS),
                         percent(row["prob_earnings_below_2_5"]), percent(row["prob_cpi_below_zero"]),
                         number(row["correlation"])])
        near = s["lead_changes"]["2027-2030"]
        far = s["lead_changes"].get("2027-2038")
        growth = s["cumulative_growth_4y"]
        spans.append([label, number(near["mean"]),
                      ", ".join(percent(p) for p in near["distribution"].values()),
                      number(far["mean"]) if far else "",
                      *(f"{number(growth[v]['p50'], 1)} ({number(growth[v]['p05'], 1)} to "
                        f"{number(growth[v]['p95'], 1)})" for v in VARIABLES)])
    note = " ".join([_pair_note(r, "A0M", "main"), _pair_note(r, "A0", "secondary, unadjusted"),
                     *([f"Not available: {listing(gone)}."] if gone else [])]).strip()
    five = ("5th", "25th", "median", "75th", "95th")
    return (
        markdown(["Paths", "Year", *(f"{v}, {q}" for v in ("CPI", "Pay") for q in five)],
                 "ll" + "r" * 10, levels),
        markdown(["Paths", "Year", *(f"Gap, {q}" for q in five), "Pay below 2.5%", "CPI below zero",
                  "Correlation"], "ll" + "r" * 8, gaps),
        markdown(["Paths", "Changes of lead, 2027–2030", "Chance of 0, 1, 2 or 3",
                  "Changes of lead, 2027–2038", "CPI growth over 2027–2030, %",
                  "Pay growth over 2027–2030, %"], "lrlrll", spans),
        note,
    )
