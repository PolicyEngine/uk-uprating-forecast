"""Stored-run comparisons on invented data only (REGISTRATION.md, Scores and Outputs)."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest

import synthetic_run
import triple_lock
import uprating_model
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


def _manifest(scores):
    """List every published file, including auxiliary outputs (REGISTRATION.md, Outputs)."""
    records.write_text(scores / "manifest.sha256", "".join(
        f"{records.sha256(path)}  {path.relative_to(scores)}\n"
        for path in sorted(scores.rglob("*.json"))
    ))


def _publish(scores, cells, contrasts, cfg="k0"):
    """Publish the registered signal horizons and all internal cells (REGISTRATION.md, Signals)."""
    marker = {"run": "invented", "identity": {"inputs": "invented"}}
    records.write(scores / "RUN.json", marker)
    summary = {**marker, "doubled": cfg == "k0d"}
    exported = {t: {} for t in score_check.TREATMENTS}
    masks = synthetic_run._masks()
    for key, by_horizon in cells.items():
        records.write(scores / "cells" / f"{key}.json", {**marker, "cells": by_horizon})
        _, treatment, arm, origin = key.split("/")
        origins = exported[treatment].setdefault(arm, {"origins": {}})["origins"]
        start = 4 * (int(origin) - 2010)
        origins[origin] = {"cells": {
            h: {**values, "description": "invented"} for h, values in by_horizon.items()
            if (arm, None) not in masks or masks[arm, None][start + int(h) - 1].any()
        }}
    records.write(scores / "scores.json", {**summary, cfg: exported})
    records.write(scores / "contrasts.json", {**summary, **contrasts})
    _manifest(scores)


def _reference_files(arms, scores):
    """Write sealed results from the reference formulas (REGISTRATION.md, Scores)."""
    cells, contrasts = score_check.recompute(score_check.StoredRun(arms), "k0", KAPPAS)
    _publish(scores, cells, contrasts)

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


def _args(root, cfg="k0"):
    """Select one synthetic publication (REGISTRATION.md, Outputs)."""
    return ["--arms", str(root / "run"), "--calibration", str(root / "calibration.json"),
            "--scores", str(root / "scores"), "--out", str(root / "check"),
            *(["--doubled"] if cfg == "k0d" else [])]


def _console(capsys, report):
    """Only the count line may reach the console (REGISTRATION.md, Outputs)."""
    counts = report["counts"]
    fields = [f"{key}={counts.get(key, 0)}" for key in
              ("energy", "log", "contrast", "holm", "encompassing")]
    fields.extend([f"disagreements={report['disagreements']}",
                   f"largest_relative_difference={report['largest_relative_difference']:.6g}"])
    assert capsys.readouterr() == (" ".join(fields) + "\n", "")


@pytest.mark.parametrize("module", [uprating_model, triple_lock])
def test_wrong_checkout(monkeypatch, tmp_path, module):
    """Check both loaded packages before reading any target (Software and seeds)."""
    monkeypatch.setattr(module, "__file__", str(tmp_path / "__init__.py"))
    monkeypatch.setattr(score_check, "_calibration", lambda path: pytest.fail("read a target"))
    assert score_check.main(_args(tmp_path)) == 1


@pytest.mark.parametrize("base", ["A0", "A0M"])
def test_failed_forward(base):
    """A failed forward fit has no parameters to read (REGISTRATION.md, Fitting)."""
    run = SimpleNamespace(passed=set())
    assert score_check._encompassing(run, base, None) == {
        t: {"reason": "forward fit failed the convergence gate"} for t in ("measured", "suspended")
    }


def test_private_error(monkeypatch, tmp_path, capsys):
    """Keep exception locations in the private record only (REGISTRATION.md, Outputs)."""
    def fail(path):
        raise ValueError("private")

    monkeypatch.setattr(score_check, "_calibration", fail)
    assert score_check.main(_args(tmp_path, "k0d")) == 1
    _console(capsys, {"counts": {}, "disagreements": 1, "largest_relative_difference": 0})
    error = records.load(tmp_path / "check/k0d.error.json")
    assert set(error) == {"type", "frames", "sha256"} and error["type"] == "ValueError"
    assert [f["file"] for f in error["frames"]] == ["score_check.py", "score_check.py", Path(__file__).name]
    assert all(set(f) == {"file", "line"} and f["line"] > 0 for f in error["frames"])


CELL = "cells/k0/measured/S4/2010.json"


def _small(monkeypatch, root, cfg="k0"):
    """Isolate publication checks with one invented origin (REGISTRATION.md, Outputs)."""
    run = SimpleNamespace(identity={}, manifest="arms", fits=[], combos=[])
    cells = {f"{cfg}/measured/S4/2010": {
        str(h): {"energy": 1.0, "log": 2.0} for h in range(1, 5)
    }}
    groups = {name: {"example": {"statistic": 1.0}} for name in
              ("subsets", "leave_one_origin_out", "leave_one_target_year_out")}
    contrasts = {cfg: {"measured": {"S4": {"energy": groups}}, "suspended": {}},
                 "encompassing": {}}
    monkeypatch.setattr(score_check, "StoredRun", lambda path: run)
    monkeypatch.setattr(score_check, "_calibration", lambda path: ("calibration", KAPPAS))
    monkeypatch.setattr(score_check, "recompute", lambda *args: (cells, contrasts))
    scores = root / "scores"
    _publish(scores, cells, contrasts, cfg)
    return scores


@pytest.mark.parametrize("fault", [
    "missing scores", "missing manifest", "bad digest", "RUN.json", "scores.json",
    "contrasts.json", CELL,
])
def test_manifest(monkeypatch, tmp_path, fault):
    """Require complete membership and verify even auxiliary files (REGISTRATION.md, Outputs)."""
    scores = _small(monkeypatch, tmp_path)
    manifest = scores / "manifest.sha256"
    if fault == "missing scores":
        (scores / "scores.json").unlink()
    elif fault == "missing manifest":
        manifest.unlink()
    elif fault == "bad digest":
        records.write(scores / "beta.json", {})
        _manifest(scores)
        records.write(scores / "beta.json", {"changed": True})
    else:
        manifest.write_text("".join(line for line in manifest.read_text().splitlines(True)
                                    if not line.endswith(f"  {fault}\n")))
    assert score_check.main(_args(tmp_path)) == 1


@pytest.mark.parametrize("file", ["scores.json", "contrasts.json"])
@pytest.mark.parametrize("field", ["run", "identity", "doubled", "sha256"])
def test_summary_seals(monkeypatch, tmp_path, file, field):
    """Reject mixed runs and incomplete doubled results (REGISTRATION.md, Outputs)."""
    scores = _small(monkeypatch, tmp_path, "k0d")
    path = scores / file
    row = records.load(path)
    if field == "sha256":
        path.write_text(json.dumps({**row, "sha256": "wrong"}))
    else:
        records.write(path, {**row, field: False})
    _manifest(scores)
    assert score_check.main(_args(tmp_path, "k0d")) == 1


def test_cell_identity(monkeypatch, tmp_path):
    """The two summaries must describe the same run as the cells (REGISTRATION.md, Outputs)."""
    scores = _small(monkeypatch, tmp_path)
    path = scores / CELL
    records.write(path, {**records.load(path), "identity": {"inputs": "different"}})
    _manifest(scores)
    assert score_check.main(_args(tmp_path)) == 1


def test_console(monkeypatch, tmp_path, capsys):
    """A failed comparison stays in the sealed report (REGISTRATION.md, Outputs)."""
    scores = _small(monkeypatch, tmp_path)
    path = scores / CELL
    row = records.load(path)
    del row["cells"]["1"]["log"]
    records.write(path, row)
    _manifest(scores)
    assert score_check.main(_args(tmp_path)) == 1
    report = records.load(tmp_path / "check/k0.json")
    _console(capsys, report)
    assert report["disagreements"] == 1


def test_exported_scores(monkeypatch, tmp_path, capsys):
    """Check CPI-only rows even after a valid reseal (REGISTRATION.md, Signals)."""
    scores = _small(monkeypatch, tmp_path)
    path = scores / "scores.json"
    row = records.load(path)
    cells = row["k0"]["measured"]["S4"]["origins"]["2010"]["cells"]
    cells["1"]["energy"] += 1e-6
    cells["2"]["log"] += 1e-6
    records.write(path, row)
    _manifest(scores)
    assert score_check.main(_args(tmp_path)) == 1
    report = records.load(tmp_path / "check/k0.json")
    _console(capsys, report)
    assert report["identity"]["scores_manifest"] == records.sha256(scores / "manifest.sha256")
    prefix = "scores/k0/measured/S4/origins/2010/cells"
    assert {r["name"] for r in report["comparisons"] if not r["pass"]} == {
        f"{prefix}/1/energy", f"{prefix}/2/log"}


def test_extra_keys(monkeypatch, tmp_path):
    """Reject extra results while allowing descriptive fields (REGISTRATION.md, Outputs)."""
    scores = _small(monkeypatch, tmp_path)
    cell = records.load(scores / CELL)
    cell["cells"]["5"] = cell["cells"]["1"]
    records.write(scores / CELL, cell)
    summary = records.load(scores / "scores.json")
    arms = summary["k0"]["measured"]
    arms["extra"] = {}
    origins = arms["S4"]["origins"]
    origins["2011"] = {}
    origins["2010"]["cells"]["3"] = cell["cells"]["3"]
    records.write(scores / "scores.json", summary)
    contrasts = records.load(scores / "contrasts.json")
    table = contrasts["k0"]["measured"]
    table["extra"] = {}
    groups = table["S4"]["energy"]
    for group in groups.values():
        group["extra"] = {"statistic": 1.0}
        group["example"]["description"] = "allowed"
    records.write(scores / "contrasts.json", contrasts)
    _manifest(scores)
    assert score_check.main(_args(tmp_path)) == 1
    report = records.load(tmp_path / "check/k0.json")
    assert {r["name"] for r in report["comparisons"] if not r["pass"]} == {
        "cells/k0/measured/S4/2010/5", "scores/k0/measured/extra",
        "scores/k0/measured/S4/origins/2011", "scores/k0/measured/S4/origins/2010/cells/3",
        "contrasts/k0/measured/extra", *(f"contrasts/k0/measured/S4/energy/{g}/extra" for g in groups)}


def test_exports_keep_unscored_arms_and_origins():
    """An arm whose fits all failed, and an origin a signal leaves uncovered, stay listed (Signals)."""
    masks = {"S4": {(2010, 1)}}
    cells = {"k0/measured/S4/2010": {"1": {"energy": 1.0}}, "k0/measured/S4/2011": {"1": {"energy": 2.0}}}
    exported = score_check._exports(cells, masks, {"S4", "S5"})
    assert exported["measured"] == {"S5": {"origins": {}}, "S4": {"origins": {
        "2010": {"cells": {"1": {"energy": 1.0}}}, "2011": {"cells": {}}}}}
    assert exported["suspended"] == {"S4": {"origins": {}}, "S5": {"origins": {}}}


@pytest.mark.parametrize("inside", ["run", "scores"])
def test_out_outside_both_folders(monkeypatch, tmp_path, capsys, inside):
    """Never write a record where the fitter or the scorer would find it (Outputs)."""
    _small(monkeypatch, tmp_path)
    args = _args(tmp_path)
    args[args.index("--out") + 1] = str(tmp_path / inside / "check")
    before = sorted(tmp_path.rglob("*"))
    assert score_check.main(args) == 1
    assert sorted(tmp_path.rglob("*")) == before
    assert capsys.readouterr().out.count("\n") == 1


def test_stored_run(monkeypatch, tmp_path, capsys):
    """Accept exact results and reject every planted fault (REGISTRATION.md, Outputs)."""
    with TemporaryDirectory(dir=tmp_path) as directory:
        root = Path(directory)
        arms, _ = _invented_inputs(root, monkeypatch)
        scores, out = root / "scores", root / "check"
        reference = _reference_files(arms, scores)
        args = _args(root)
        capsys.readouterr()
        assert score_check.main(args) == 0
        report = records.load(out / "k0.json")
        _console(capsys, report)
        clean = report["comparisons"]
        assert clean and all(row["pass"] for row in clean)

        changed, other = _perturb(scores)
        _manifest(scores)
        args[-1] = str(root / "perturbed")
        # Keep the same independent results while changing only the sealed reports.
        monkeypatch.setattr(score_check, "recompute", lambda *args, **kwargs: reference)
        assert score_check.main(args) == 1
        report = records.load(root / "perturbed/k0.json")
        _console(capsys, report)
        rows = report["comparisons"]
        failures = {row["name"]: row for row in rows if not row["pass"]}
        assert set(failures) == changed | other
        for name in changed:
            assert abs(failures[name]["difference"]) == pytest.approx(1e-6)
