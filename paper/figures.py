"""Draw the paper's four figures from one scoring run (REGISTRATION.md, Outputs).

Usage: python -m paper.figures --scores <folder> --extracts <file> --out <folder>

The four origins in the forecast figure (2010, 2014, 2018 and 2022) were fixed on 23 December 2026,
before anyone had read a score.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from uprating_model import records

from .results import Results
from .tables import ORIGINS

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 9, "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#CBD5E1", "axes.grid": True, "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": "#475569", "ytick.color": "#475569",
    "svg.fonttype": "none", "pdf.fonttype": 42, "legend.frameon": False, "legend.fontsize": 8,
})
WIDTH = 6.3
INK, FREE, COMBINED, BAND, INNER, SHADE = (
    "#101828", "#0369A1", "#C2410C", "#BAE6FD", "#7DD3FC", "#F1F5F9")
HORIZONS = ("#0C4A6E", "#0284C7", "#0D9488", "#A16207")
MARKS = ("o", "s", "^", "D")
EXAMPLES = (2010, 2014, 2018, 2022)
PANELS = {"cpi": "September CPI", "earnings": "May–July pay growth"}


def _legend(fig, axis, columns):
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=columns, bbox_to_anchor=(0.5, 0))


def years(r):
    """The main difference by target year, with the average and its interval beside."""
    rows = r.primary["years"]
    stat = r.primary["subsets"]["test_b"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.7), sharey=True,
                                      gridspec_kw={"width_ratios": [9, 1]}, layout="constrained")
    left.axvspan(2020.5, 2023.5, color=SHADE, zorder=0)
    left.bar([y for y, _, _ in rows], [d for _, _, d in rows], width=0.7, color=FREE)
    left.set(xticks=[y for y, _, _ in rows][::3], xlabel="Target year (2021–23 shaded)",
             ylabel="Score difference, points")
    right.errorbar([0], [stat["statistic"]],
                   yerr=[[stat["statistic"] - stat["low"]], [stat["high"] - stat["statistic"]]],
                   fmt="o", color=INK, capsize=4, markersize=5)
    right.set(xticks=[0], xticklabels=["Average"], xlim=(-1, 1))
    for axis in (left, right):
        axis.axhline(0, color=INK, linewidth=0.8)
        axis.grid(axis="x", visible=False)
    left.set_title("Below zero favours adding the OBR's projection")
    return fig


def weights(r):
    """The learned weight by origin and horizon, with the full-record weight at the right.

    An origin whose fit failed leaves a gap in the line.
    """
    table = r.beta[r.primary_cfg]["measured"]["A2M"]
    full = r.contrasts["encompassing"]["A0M"]["measured"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.92, bottom=0.27, wspace=0.08)
    for axis, (v, title) in zip(axes, PANELS.items()):
        axis.axhline(0.5, color="#64748B", linewidth=0.9, linestyle="--", label="Starting weight")
        for h in range(4):
            found = [(int(o), table[o][v]["mean"][h], 1.645 * table[o][v]["sd"][h]) if o in table
                     else (int(o), np.nan, np.nan) for o in ORIGINS]
            x, m, band = map(np.array, zip(*found))
            x = x + 0.14 * (h - 1.5)
            axis.errorbar(x, m, yerr=band, color=HORIZONS[h], linewidth=1, elinewidth=0.6,
                          marker=MARKS[h], markersize=3, label=f"{h + 1} year{'s' if h else ''} ahead")
            if "reason" not in full:
                e = full[v]["by_horizon"]
                at = 2024 + 0.3 * h
                if e["p05"] is not None:
                    axis.plot([at, at], [e["p05"][h], e["p95"][h]], color=HORIZONS[h], linewidth=1)
                axis.plot([at], [e["mean"][h]], marker=MARKS[h], markersize=4, color=HORIZONS[h])
        axis.set(title=title, xticks=[2010, 2013, 2016, 2019, 2022, 2024.45],
                 xticklabels=["2010", "2013", "2016", "2019", "2022", "Full\nrecord"])
    axes[0].set_ylabel("Weight on the OBR's projection")
    _legend(fig, axes[0], 5)
    return fig


def forward(r):
    """Both inputs to 2038, with the combined median to 2030."""
    base = r.forward["A0M"].get("summary")
    combined = r.forward["A0M-primary"].get("summary")
    if base is None:
        raise ValueError(f"no forward figure: {r.forward['A0M']['reason']}")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.25, wspace=0.08)
    for axis, (v, title) in zip(axes, PANELS.items()):
        x = [int(y) for y in base["years"]]
        q = {p: [row[v][p] for row in base["years"].values()] for p in ("p05", "p25", "p50", "p75", "p95")}
        axis.fill_between(x, q["p05"], q["p95"], color=BAND, label="OBR-free, 90% range")
        axis.fill_between(x, q["p25"], q["p75"], color=INNER, label="50% range")
        axis.plot(x, q["p50"], color=FREE, linewidth=1.8, label="OBR-free median")
        if combined:
            axis.plot([int(y) for y in combined["years"]],
                      [row[v]["p50"] for row in combined["years"].values()], color=COMBINED,
                      linewidth=1.8, linestyle="--", marker="o", markersize=3, label="Combined median")
        axis.set(title=title, xticks=[2027, 2030, 2033, 2036, 2038])
    axes[0].set_ylabel("Per cent")
    _legend(fig, axes[0], 4)
    return fig


def forecasts(r, history):
    """Outcomes with both forecasts from four origins. history maps a year to its two outcomes.

    The line in each panel marks what the forecast knew: outcomes up to the year before its origin.
    """
    table = r.extracts["forecasts"][r.primary_cfg]
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 4.1), sharex="col", sharey="row")
    fig.subplots_adjust(left=0.1, right=0.985, top=0.94, bottom=0.17, wspace=0.08, hspace=0.12)
    for row, (v, title) in enumerate(PANELS.items()):
        for column, origin in enumerate(EXAMPLES):
            axis = axes[row, column]
            shown = [y for y in sorted(history) if origin - 5 <= y <= origin + 4]
            axis.plot(shown, [history[y][row] for y in shown], color=INK, linewidth=1.2, label="Outcome")
            x = np.arange(origin + 1, origin + 5)
            if str(origin) in table["A0M"]:
                free = [table["A0M"][str(origin)][str(h)][v] for h in range(1, 5)]
                axis.fill_between(x, [q["p10"] for q in free], [q["p90"] for q in free], color=BAND,
                                  label="OBR-free, 80% range")
                axis.plot(x, [q["p50"] for q in free], color=FREE, linewidth=1.6, label="OBR-free median")
                joint = [table["A2M"][str(origin)][str(h)][v]["p50"] for h in range(1, 5)]
                axis.plot(x, joint, color=COMBINED, linewidth=1.6, linestyle="--", label="Combined median")
            else:
                axis.text(0.5, 0.9, "no forecast:\nfit failed", transform=axis.transAxes, ha="center",
                          va="top", fontsize=7)
            # A forecast from year o knows outcomes up to o - 1.
            axis.axvline(origin - 0.5, color="#94A3B8", linewidth=0.7)
            axis.set_xticks([origin - 4, origin, origin + 4])
            if row == 0:
                axis.set_title(f"From {origin}")
        axes[row, 0].set_ylabel(f"{title}, %")
    shown = next((a for a in axes[0] if a.collections), axes[0, 0])
    _legend(fig, shown, 4)
    return fig


def outcomes():
    """The two series in the earliest version found: the 2011 origin's history, then every scored outcome.

    An origin's history stops the year before it and its scored outcomes start the year after, so no
    single origin covers its own year. The 2011 history ends in 2010, and the scored outcomes start in 2011.
    """
    from uprating_model import inputs

    data = inputs.arm_data(2011, "as_published")
    found = {int(y): tuple(map(float, s)) for y, s in zip(data["years"], data["s"])}
    for origin in ORIGINS:
        found |= {int(y): tuple(map(float, s))
                  for y, s in inputs.scoring_outturns(int(origin), "as_published").items()}
    return found


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "extracts", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    given = parser.parse_args()
    result = Results.load(given.scores, given.extracts)
    given.out.mkdir(parents=True, exist_ok=True)
    for name, figure in (("years", years(result)), ("weights", weights(result)),
                         ("forward", forward(result)), ("forecasts", forecasts(result, outcomes()))):
        for suffix in ("svg", "pdf"):
            figure.savefig(given.out / f"fig-{name}.{suffix}")
    records.write(given.out / "figures.json", {
        "run": result.scores["run"], "manifest": result.provenance["manifest_sha256"],
        "files": {p.name: records.sha256(p) for p in sorted(given.out.glob("fig-*.*"))}})
