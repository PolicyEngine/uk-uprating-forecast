"""Stored-run comparisons on invented data only (REGISTRATION.md, Scores and Outputs)."""

import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

import synthetic_run
from scripts import score_check
from uprating_model import records, score_reference as ref


KAPPAS = {"test_b": 1.15, "test_a": 1.25, "test_b_ex_2021_23": 1.35}


def _invented_inputs(root, monkeypatch):
    """Stand in for the committed identities (REGISTRATION.md, Forecast draws)."""
    fixture = synthetic_run.install(
        monkeypatch, root, origins=(2010, 2011, 2012, 2019), sets=1, draws=4, kept=20
    )
    fixture.run()
    calibration = root / "calibration.json"
    tests = {key: {"kappa": value} for key, value in KAPPAS.items()}
    calibration.write_text(json.dumps({"iid": False, "calibration": tests}))
    manifest = records.sha256(fixture.out / "manifest.sha256")
    digest = records.sha256(calibration)
    tables = {
        "DRAW_HASHES.md": f"| `manifest.sha256` | Original | `{manifest}` |",
        "POWER_HASHES.md": f"| `calibration.json` | Primary | `{digest}` |",
    }
    files = records.load(fixture.out / "arms.json")["code_files"]
    monkeypatch.setattr(score_check, "_committed", tables.__getitem__)
    monkeypatch.setattr(score_check, "_source_files", lambda: files)
    monkeypatch.setattr(score_check, "_input_identity", lambda: (fixture.provenance["inputs"], None))
    monkeypatch.setattr(score_check, "N_DRAWS", fixture.draws)
    return fixture.out, calibration


def _reference_files(arms, scores):
    """Write sealed results from the reference formulas (REGISTRATION.md, Scores)."""
    cells, contrasts = score_check.recompute(score_check.StoredRun(arms), "k0", KAPPAS)
    for key, by_horizon in cells.items():
        records.write(scores / "cells" / f"{key}.json", {"cells": by_horizon})
    records.write(scores / "contrasts.json", contrasts)

    # The scripted failure removes both the fit and its combinations.
    assert "k0/measured/A0/2012" not in cells
    assert "k0/measured/A2/2012" not in cells
    # Independently select the suspended pair column for target year 2021.
    pairs = np.load(arms / "combos/k0/suspended/A2M/2019.npy")
    y = synthetic_run.outturns(2019, "as_published")["2021"]
    energy = ref.energy(pairs[:, :, 1, :1].swapaxes(0, 1), np.array(y[:1]))
    assert cells["k0/suspended/A2M/2019"]["2"]["energy"] == pytest.approx(energy)

    for treatment in ("measured", "suspended"):
        primary = contrasts["k0"][treatment]["A2M-A0M"]
        for key, kappa in KAPPAS.items():
            expected = kappa if treatment == "measured" else KAPPAS["test_b"]
            assert primary["energy"]["subsets"][key]["kappa"] == expected
            assert primary["log"]["subsets"][key]["kappa"] == KAPPAS["test_b"]
    return cells, contrasts


def _perturb(scores):
    """Change each kind of reported number (REGISTRATION.md, Paired differences and inference)."""
    changed = set()
    key = "cells/k0/suspended/A2M/2019"
    path = scores / f"{key}.json"
    cell_record = records.load(path)
    for field in ("energy", "log"):
        cell_record["cells"]["2"][field] += 1e-6
        changed.add(f"{key}/2/{field}")
    del cell_record["cells"]["3"]["log"]
    records.write(path, cell_record)

    path = scores / "contrasts.json"
    contrasts = records.load(path)
    measured = contrasts["k0"]["measured"]
    primary = measured["A2M-A0M"]["energy"]
    prefix = "contrasts/k0/measured/A2M-A0M/energy"
    row = primary["subsets"]["test_b"]
    for field in ("statistic", "se", "kappa", "critical", "nominal_level", "low", "high",
                  "p_improves", "p_worse", "p_two_sided"):
        row[field] += 1e-6
        changed.add(f"{prefix}/subsets/test_b/{field}")
    row["outcome"] = "scored worse" if row["outcome"] == "improves" else "improves"
    for group in ("leave_one_target_year_out", "leave_one_origin_out"):
        year = next(iter(primary[group]))
        primary[group][year]["statistic"] += 1e-6
        changed.add(f"{prefix}/{group}/{year}/statistic")
    for side in ("improves", "worse"):
        for adjustment in ("raw", "adjusted"):
            field = f"{adjustment}_{side}"
            measured["S1"]["energy"]["holm"]["subsets"]["test_b"][field] += 1e-6
            changed.add(f"contrasts/k0/measured/S1/energy/holm/subsets/test_b/{field}")
    posterior = contrasts["encompassing"]["A0M"]["suspended"]["earnings"]
    for field in ("mean", "sd"):
        posterior["pooled"][field] += 1e-6
        posterior["by_horizon"][field][2] += 1e-6
        base = "contrasts/encompassing/A0M/suspended/earnings"
        changed.update((f"{base}/pooled/{field}", f"{base}/by_horizon/{field}/2"))
    records.write(path, contrasts)
    return changed, {f"{key}/3/log", f"{prefix}/subsets/test_b/outcome"}


def test_stored_run(monkeypatch, tmp_path, capsys):
    """Accept exact results and reject every planted fault (REGISTRATION.md, Outputs)."""
    with TemporaryDirectory(dir=tmp_path) as directory:
        root = Path(directory)
        arms, calibration = _invented_inputs(root, monkeypatch)
        scores, out = root / "scores", root / "check"
        reference = _reference_files(arms, scores)
        args = ["--arms", str(arms), "--calibration", str(calibration),
                "--scores", str(scores), "--out", str(out)]
        capsys.readouterr()
        assert score_check.main(args) == 0
        clean = records.load(out / "k0.json")["comparisons"]
        assert clean and all(row["pass"] for row in clean)

        changed, other = _perturb(scores)
        # Keep the same independent results while changing only the sealed reports.
        monkeypatch.setattr(score_check, "recompute", lambda *args, **kwargs: deepcopy(reference))
        assert score_check.main(args) == 1
        rows = records.load(out / "k0.json")["comparisons"]
        failures = {row["name"]: row for row in rows if not row["pass"]}
        assert set(failures) == changed | other
        for name in changed:
            assert abs(failures[name]["difference"]) == pytest.approx(1e-6)
        console = capsys.readouterr()
        assert console.out and not console.err
        for row in failures.values():
            for value in (row["reference"], row["reported"]):
                if isinstance(value, str) or isinstance(value, float) and len(str(value)) > 10:
                    assert str(value) not in console.out.split()
