"""Check the paper's numbers against made-up scores (REGISTRATION.md, Outputs)."""

import copy
import re

import numpy as np
import pytest

from paper import figures, tables
from paper.results import (
    CANT_TELL, IMPROVES, PRIMARY, SECONDARY, SIGNALS, WORSE, Results, holds_clause, interval, number,
    percent, places, p_value,
)
from tests.paper import made_up
from uprating_model.inference import CELLS, EX_2021_23, TEST_A

RENDER = (tables.primary, tables.signals, tables.scores, tables.secondary, tables.forward,
          tables.sensitivity, tables.convergence, tables.monte_carlo, tables.two_scorers, tables.beside,
          tables.leave_out, tables.log_scores, tables.point_errors, tables.crps_coverage,
          tables.path_features, tables.weights, tables.bootstrap, tables.reproduction,
          tables.forward_full)
STATES = {
    "plain": {}, "improves": {"shift": -0.3}, "worse": {"shift": 0.3},
    "improves late only": {"shift": 0.0, "late": -0.5}, "surge": {"surge": -1.0, "shift": 0.1},
    "doubled": {"doubled": True, "noise": 0.5}, "doubled, none over": {"doubled": True},
    "fit failed": {"dropped": (("A0M", 2012), ("A2M", 2012), ("A2M_beta1", 2012), ("A2M_betamean", 2012))},
    "signal empty": {"empty": ("S3",)}, "no forward fit": {"no_forward": True},
}


@pytest.fixture(scope="module")
def runs():
    """Build each state once."""
    return {name: made_up.build(i, **options) for i, (name, options) in enumerate(STATES.items())}


def _results(files, doubled=False):
    return Results(copy.deepcopy(files), made_up.extracts(doubled=doubled),
                   made_up.agreement(doubled))


@pytest.mark.parametrize("state", STATES)
def test_every_table_and_sentence_renders(runs, state):
    """No state leaves a null, a bare dash or an empty sentence."""
    r = _results(runs[state], "doubled" in state)
    parts = [r.primary_sentence(), r.signals_summary(), r.signals_count(), r.seed_sets(), r.doubling()]
    parts += [r.signal_sentence(s) for s in SIGNALS]
    parts += [r.secondary_sentence(c, t) for c in SECONDARY for t in ("measured", "suspended")]
    for render in RENDER:
        found = render(r)
        for item in [found] if isinstance(found, str) else found:
            parts += [item] if isinstance(item, str) else list(item)
    for text in parts:
        assert not re.search(r"\bNone\b|\bnan\b|\binf\b|test A|\| – \||\| - \|", text), text[:400]


def test_the_states_reach_every_outcome(runs):
    """The checks below mean little unless each outcome occurs."""
    found = {name: _results(files).verdict for name, files in runs.items() if "doubled" not in name}
    assert set(found.values()) == {IMPROVES, WORSE, CANT_TELL}
    assert (found["improves"], found["worse"]) == (IMPROVES, WORSE)


def test_no_main_verdict_until_the_draws_double():
    """A tripped check with no doubled draws stops everything."""
    with pytest.raises(ValueError, match="awaiting doubled draws"):
        _results(made_up.build(3, noise=0.5))


def test_doubled_pointers(runs):
    """The main row, its log row and the figures follow the checks to the doubled draws."""
    r = _results(runs["doubled"], True)
    assert r.primary_cfg == "k0d" and r.primary is r.contrasts["k0d"]["measured"][PRIMARY]["energy"]
    assert r.log("measured", PRIMARY)["arm"]["draws"] == 5000
    assert r.energy("measured", "S2") is r.contrasts["k0"]["measured"]["S2"]["energy"]
    assert "So we doubled. The main comparison with 2021 pay growth at 8.3%, its two rows" in r.doubling()
    # One quantity, one value: the weights and the bounded-weight row follow the main comparison.
    mean = r.beta["k0d"]["measured"]["A2M"]["2022"]["cpi"]["mean"][0]
    assert f"| OBR, latest readings (A2M) | CPI | 2022 | {number(mean)} (" in tables.weights(r)[0]
    bounded = r.contrasts["k0d-s12"]["measured"][PRIMARY]["energy"]["subsets"]["test_b"]
    row = f"| {number(bounded['statistic'])} | {interval(bounded)} |"
    assert f"| 12 | Weight held between zero and one {row}" in tables.sensitivity(r)
    assert f"| Weight held between 0 and 1 |  |  {row}" in tables.primary(r)


def test_primary_row_by_hand(runs):
    """Rebuild each subset's cells, years and mean from the per-cell scores."""
    r = _results(runs["improves"])
    table = r.scores["k0"]["measured"]
    delta = np.array([table["A2M"]["origins"][str(o)]["cells"][str(h)]["energy"]
                      - table["A0M"]["origins"][str(o)]["cells"][str(h)]["energy"] for o, h in CELLS])
    lines = tables.primary(r).splitlines()[2:]
    for line, keep in zip(lines, (np.ones(52, bool), EX_2021_23, TEST_A)):
        cells = [c.strip() for c in line.strip("|").split("|")]
        target = CELLS[keep].sum(axis=1)
        mean = np.mean([delta[keep][target == t].mean() for t in np.unique(target)])
        assert (int(cells[1]), int(cells[2])) == (keep.sum(), len(np.unique(target)))
        assert float(cells[3].replace("−", "-")) == pytest.approx(mean, abs=0.0051)
    base = np.array([table["A0M"]["origins"][str(o)]["cells"][str(h)]["energy"] for o, h in CELLS])
    target = CELLS.sum(axis=1)
    level = np.mean([base[target == t].mean() for t in np.unique(target)])
    mean = np.mean([delta[target == t].mean() for t in np.unique(target)])
    assert r.primary_share() == pytest.approx(mean / level, abs=1e-12) and mean < 0


def test_holds_clause_covers_every_combination():
    """Each lost subset names the outcome it gave."""
    subsets = {"test_b_ex_2021_23": {"outcome": CANT_TELL}, "test_a": {"outcome": WORSE}}

    def clause(without, late):
        return holds_clause(subsets, {"test_b_ex_2021_23": without, "test_a": late})

    assert clause(True, True) == ("the verdict holds without 2021 to 2023 and on the 2016 to 2022 origins")
    assert clause(True, False) == ("the verdict holds without 2021 to 2023 but not on the 2016 to 2022 "
                                   "origins, where the outcome was “scored worse”")
    assert clause(False, True) == ("the verdict holds on the 2016 to 2022 origins but not without 2021 to "
                                   "2023, where the record can't tell")
    assert clause(False, False) == ("the verdict holds neither without 2021 to 2023, where the record can't "
                                    "tell, nor on the 2016 to 2022 origins, where the outcome was "
                                    "“scored worse”")
    assert clause(None, None) == ("the verdict can't be checked without 2021 to 2023 or on the 2016 to 2022 "
                                  "origins")
    assert clause(None, True).endswith("and can't be checked without 2021 to 2023")
    assert clause(False, None).startswith("the verdict does not hold without 2021 to 2023")


def test_numbers():
    """Signs, zeros and the scorer's extra decimals."""
    assert (number(-0.004), number(-1.236), number(None)) == ("0.00", "−1.24", "not available")
    assert percent(-0.0316, 1) == "−3.2%" and percent(0.021, 1, sign=True) == "+2.1%"
    assert percent(0.0, 1, sign=True) == "0.0%" and places(-0.004, 0.2) == 3
    assert (p_value(0.0002), p_value(0.0123), p_value(None)) == ("<0.001", "0.012", "not available")
    assert interval({"low": -0.004, "high": 0.2, "reason": None}) == "−0.004 to 0.200"


def test_a_changed_sentence_is_refused(runs):
    """The paper's sentence must open exactly as the scorer's does."""
    r = _results(runs["plain"])
    r.primary["sentence"] = r.primary["sentence"].replace("record", "sample")
    with pytest.raises(ValueError, match="differs from the scorer"):
        r.primary_sentence()


def test_signals_follow_holm_and_name_all_five(runs):
    """An untested signal keeps its place and gets no verdict."""
    r = _results(runs["signal empty"])
    assert r.signal_outcomes()["S3"] is None
    assert r.signal_sentence("S3").startswith("We could not test gilt-implied inflation")
    assert "we could not test gilt-implied inflation" in r.signals_summary()
    line = next(x for x in tables.signals(r).splitlines() if "Gilt" in x)
    assert "1.000" not in line and "fit failed the convergence gate" in line
    for name in ("Treasury", "latest ONS", "Bank", "Agents"):
        assert name in r.signals_summary() or "any of" in r.signals_summary()
    for s in SIGNALS:
        r.energy("measured", s)["holm"]["subsets"]["test_b"]["outcome"] = IMPROVES
    assert "none" not in r.signals_count() or "none scored worse" in r.signals_count()


def test_files_from_two_runs_are_refused(tmp_path, runs):
    """One changed run id stops the load."""
    from uprating_model import records

    files = runs["plain"]
    small = {k: {"run": v["run"], "identity": {}, "doubled": False} for k, v in files.items()}
    small["beta"]["run"] = "other"
    for name, row in small.items():
        records.write(tmp_path / f"{name}.json", row)
    with pytest.raises(ValueError, match="different runs"):
        Results.load(tmp_path)


def test_the_second_program_must_cover_every_set_in_use(runs):
    """A check on the original draws can't vouch for a verdict from the doubled ones."""
    files, summary = runs["doubled"], made_up.extracts(doubled=True)
    with pytest.raises(ValueError, match="has not checked k0d"):
        Results(files, summary, made_up.agreement())
    found = made_up.agreement(True)
    found["k0"]["disagreements"] = 1
    with pytest.raises(ValueError, match="disagree on k0"):
        Results(files, summary, found)


def test_weights_stay_blank_where_a_signal_says_nothing(runs):
    """The gilt signal covers three and four years ahead and no pay."""
    lines = [x for x in tables.weights(_results(runs["plain"]))[0].splitlines() if "Gilt" in x]
    assert lines and all("| CPI |" in x and "|  |  |" in x for x in lines)
    assert not any("|  |  |" in x for x in tables.weights(_results(runs["plain"]))[0].splitlines()
                   if "OBR" in x)


def test_failed_fits_are_named(runs):
    """The note counts the cells each comparison lost (REGISTRATION.md, Convergence gate)."""
    assert tables.failed_note(_results(runs["plain"])) == ""
    note = tables.failed_note(_results(runs["fit failed"]))
    assert "drop their cells: A0M at 2012 (main)." in note
    assert "Main: combined against OBR-free, latest readings (A2M − A0M), 4 cells at 2012" in note
    assert "annual history (A2 − A0)," not in note and "A0M over 48" in note


def test_forecasts_differ_in_every_column(runs):
    """The made-up forecasts must differ, or a wrong lookup would pass."""
    lines = tables.scores(_results(runs["plain"])).splitlines()[2:9]
    assert all(len(set(column)) > 1 for column in zip(*(x.split("|")[1:-1] for x in lines)))


def _heights(axis):
    return [bar.get_height() for bar in axis.patches if hasattr(bar, "get_height") and bar.get_width() < 1]


def test_figures_show_the_values(runs):
    """Read the drawn marks back and compare them with the results."""
    r = _results(runs["doubled"], True)
    figure = figures.years(r)
    assert _heights(figure.axes[0]) == pytest.approx([d for _, _, d in r.primary["years"]])
    figures.plt.close(figure)

    figure = figures.weights(r)
    for axis, v in zip(figure.axes, ("cpi", "earnings")):
        for h, drawn in enumerate(axis.containers):
            found = [r.beta["k0d"]["measured"]["A2M"][str(o)][v] for o in range(2010, 2023)]
            assert drawn[0].get_ydata() == pytest.approx([w["mean"][h] for w in found])
            ends = np.array([s[:, 1] for s in drawn[2][0].get_segments()])
            assert ends[:, 1] - ends[:, 0] == pytest.approx([3.29 * w["sd"][h] for w in found])
    figures.plt.close(figure)

    history = {y: (y % 7, y % 5) for y in range(2005, 2027)}
    figure = figures.forecasts(r, history)
    table = r.extracts["forecasts"]["k0d"]
    for i, axis in enumerate(figure.axes):
        origin, v = (2010, 2014, 2018, 2022)[i % 4], ("cpi", "earnings")[i // 4]
        lines = {line.get_label(): line for line in axis.lines}
        for label, arm in (("OBR-free median", "A0M"), ("Combined median", "A2M")):
            assert list(lines[label].get_xdata()) == list(range(origin + 1, origin + 5))
            assert lines[label].get_ydata() == pytest.approx(
                [table[arm][str(origin)][str(h)][v]["p50"] for h in range(1, 5)])
        # The forecast knew nothing from its own year on.
        assert axis.lines[-1].get_xdata()[0] == origin - 0.5
        band = axis.collections[0].get_paths()[0].vertices[:, 1]
        found = [table["A0M"][str(origin)][str(h)][v] for h in range(1, 5)]
        assert (band.min(), band.max()) == pytest.approx(
            (min(q["p10"] for q in found), max(q["p90"] for q in found)))
    figures.plt.close(figure)


def test_figures_draw(runs):
    """Each figure draws, and a failed fit leaves a gap."""
    history = {y: (2.0, 4.0) for y in range(2005, 2027)}
    r = Results(runs["fit failed"], made_up.extracts(missing=(2014,)))
    figure = figures.weights(r)
    drawn = figure.axes[0].containers[0][0].get_ydata()
    assert np.isnan(drawn).tolist() == [o == 2012 for o in range(2010, 2023)]
    figures.plt.close(figure)
    figure = figures.forecasts(r, history)
    assert [len(axis.texts) for axis in figure.axes] == [0, 1, 0, 0, 0, 1, 0, 0]
    figures.plt.close(figure)
    for state in ("plain", "fit failed"):
        r = _results(runs[state])
        for figure in (figures.years(r), figures.weights(r), figures.forward(r),
                       figures.forecasts(r, history)):
            figure.canvas.draw()
            figures.plt.close(figure)


def test_outcomes_leave_no_year_out():
    """The forecast figure needs every year from 2005 to 2026 as first published."""
    found = figures.outcomes()
    assert set(range(2005, 2027)) <= set(found)
    assert np.isfinite([found[y] for y in range(2005, 2027)]).all()
