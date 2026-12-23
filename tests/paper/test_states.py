"""States beyond test_paper.py: single failed fits, doubling for the log score alone, and loading."""

import hashlib

import pytest

from paper import tables
from paper.results import PRIMARY, SIGNALS, Results
from tests.paper import made_up
from uprating_model import records


def _lost(cfg, origin):
    return tuple((cfg, arm, origin) for arm in ("A0M", "A2M"))


@pytest.fixture(scope="module")
def log_only():
    """The log-score checks trip, the main check doesn't, and one doubled fit failed."""
    files = made_up.build(21, doubled=True, log_noise=0.5, only=_lost("k0d", 2015))
    return Results(files, made_up.extracts(doubled=True), made_up.agreement(True)), files


def test_doubling_for_the_log_score_alone(log_only):
    """The main row stays on the original draws while its log row moves to the doubled ones."""
    r, files = log_only
    assert r.primary_cfg == "k0" and r.primary is files["contrasts"]["k0"]["measured"][PRIMARY]["energy"]
    assert r.log("measured", PRIMARY)["arm"]["draws"] == 5000
    assert "Each log-score difference that went over its limit uses the doubled draws" in r.doubling()
    with pytest.raises(ValueError, match="has not checked k0d"):
        Results(files, None, made_up.agreement())


def test_a_failed_doubled_fit_names_only_the_rows_it_touches(log_only):
    """The energy rows keep all their cells; the main log row loses four."""
    note = tables.failed_note(log_only[0])
    assert "A0M at 2015 (doubled draws)" in note
    assert "(A2M − A0M) on the log score, 4 cells at 2015" in note
    assert "(A2M − A0M), 4 cells" not in note and "@tbl-scores" not in note


def test_a_failed_variation_is_named():
    """A sensitivity fit takes cells from its own row only."""
    r = Results(made_up.build(22, only=_lost("k0-s07", 2012)), made_up.extracts())
    assert tables.failed_note(r) == (
        "These fits missed the convergence standards twice, so we drop their cells: A0M at 2012 "
        "(sensitivities). Rows that lose cells: variation 7, 4 cells at 2012.")
    for s in SIGNALS:
        assert r.signal_sentence(s)


class _Loaded(Results):
    """Keep what load passes on, without the checks that need real tables."""

    def __init__(self, *given):
        self.given = given


def test_load_refuses_files_that_do_not_belong_together(tmp_path):
    """Extracts and the second program's files must name these draws and these scores."""
    for name in ("scores", "beta", "contrasts", "forward", "provenance"):
        records.write(tmp_path / f"{name}.json", {"run": "x", "identity": {}, "doubled": False,
                                                  "manifest_sha256": "a" * 64})
    (tmp_path / "manifest.sha256").write_text("made up")
    scores = hashlib.sha256(b"made up").hexdigest()

    def check(name, draws, digest):
        records.write(tmp_path / name, {"manifest": draws,
                                        "identity": {"cfg": "k0", "scores_manifest": digest}})
        return [tmp_path / name]

    files, summary, checked = _Loaded.load(tmp_path, None, check("good.json", "a" * 64, scores)).given
    assert summary is None and list(checked) == ["k0"] and files["scores"]["run"] == "x"
    for name, draws, digest in (("draws.json", "b" * 64, scores), ("scores2.json", "a" * 64, "c" * 64)):
        with pytest.raises(ValueError, match="different draws or scores"):
            _Loaded.load(tmp_path, None, check(name, draws, digest))
    records.write(tmp_path / "extracts.json", {"manifest": "b" * 64})
    with pytest.raises(ValueError, match="extracts and the scores"):
        _Loaded.load(tmp_path, tmp_path / "extracts.json")
