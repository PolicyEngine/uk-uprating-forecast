"""Check paper/extract.py on a small folder laid out by the real run plan."""

import hashlib

import numpy as np
import pytest

from paper import extract
from scripts import fit_arms
from uprating_model import records

LEVELS = {5: "p05", 10: "p10", 25: "p25", 50: "p50", 75: "p75", 90: "p90", 95: "p95"}


def _fit(**changes):
    diagnostics = {"m_c": {"rhat": 1.002, "ess_bulk": 1500.0, "ess_tail": 1200.0}}
    return {"diagnostics": diagnostics, "accept": [0.2, 0.25, 0.22, 0.3], "kept": 100_000, "thin": 40,
            "retained": 10_000, "rerun": False, "passed": True, **changes}


def _seal(arms):
    lines = [f"{records.sha256(p)}  ./{p.relative_to(arms).as_posix()}"
             for p in sorted(arms.rglob("*")) if p.is_file() and p.name != "manifest.sha256"]
    (arms / "manifest.sha256").write_text("\n".join(lines) + "\n")


@pytest.fixture(scope="module")
def planned(tmp_path_factory):
    """Every planned fit, base and doubled, and a different path array for each forecast."""
    arms = tmp_path_factory.mktemp("run") / "arms"
    rng = np.random.default_rng([95, 25])
    count = {}
    for doubled in (False, True):
        fits, _, _ = fit_arms._plan("all", doubled)
        count[doubled] = sum(len(fit.origins) for fit in fits)
        for fit in fits:
            for origin in fit.origins:
                records.write(arms / f"{fit_arms._name('fits', fit, origin)}.json", _fit())
    records.write(arms / "fits/k0/A0M/2011.json", _fit(rerun=True, retained=9_000))
    records.write(arms / "fits/k0/A0M/2012.json", _fit(
        diagnostics={"m_c": {"rhat": 1.004, "ess_bulk": 1100.0, "ess_tail": 1050.0}}))
    arrays = {}
    for cfg in ("k0", "k0d"):
        for arm, folder in (("A0M", f"paths/{cfg}/A0M"), ("A2M", f"combos/{cfg}/measured/A2M")):
            for origin in range(2010, 2023):
                name = f"{folder}/{origin}"
                arrays[cfg, arm, origin] = rng.normal(size=(6, 2, 4, 2))
                records.write(arms / f"{name}.json", {"origin": origin})
                records.write_array(arms / fit_arms._array_files(name)["pairs"], arrays[cfg, arm, origin])
    _seal(arms)
    return arms, count, arrays


def test_extract_reads_the_whole_plan(planned, tmp_path):
    """Every fit lands in one group, and each percentile comes from its own array."""
    arms, count, arrays = planned
    row = extract.run(arms, tmp_path / "extracts.json")
    assert row["manifest"] == hashlib.sha256((arms / "manifest.sha256").read_bytes()).hexdigest()
    totals = {}
    for fit in row["fits"]:
        totals[fit["group"]] = totals.get(fit["group"], 0) + fit["fits"]
    assert totals["doubled"] == count[True] == 260
    assert sum(totals.values()) - totals["doubled"] == count[False]
    assert totals["seeds"] == 4 * totals["main"] and set(totals) == set(extract.ORDER)
    main = next(x for x in row["fits"] if (x["group"], x["arm"]) == ("main", "A0M"))
    assert (main["reruns"], main["rerun_passed"], main["failed"]) == (1, 1, 0)
    assert (main["worst_rhat"], main["smallest_ess_bulk"]) == (1.004, 1100.0)
    assert main["share_discarded"] == pytest.approx(1_000 / 130_000)
    for (cfg, arm, origin), pairs in arrays.items():
        for h in range(4):
            for k, v in enumerate(("cpi", "earnings")):
                found = row["forecasts"][cfg][arm][str(origin)][str(h + 1)][v]
                for q, key in LEVELS.items():
                    assert found[key] == pytest.approx(np.percentile(pairs[:, :, h, k], q))


def test_extract_refuses_what_it_cannot_verify(planned, tmp_path):
    """An existing output, a missing array and an edited array each stop it."""
    arms, _, arrays = planned
    out = tmp_path / "extracts.json"
    out.write_text("{}")
    with pytest.raises(ValueError, match="new file"):
        extract.run(arms, out)
    path = arms / "paths/k0/A0M/2010.pairs.npy"
    raw = path.read_bytes()
    path.unlink()
    with pytest.raises(FileNotFoundError):
        extract.run(arms, tmp_path / "missing.json")
    records.write_array(path, arrays["k0", "A0M", 2010] + 1)
    with pytest.raises(ValueError, match="checksum mismatch"):
        extract.run(arms, tmp_path / "edited.json")
    path.write_bytes(raw)
