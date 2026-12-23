"""Score a stored synthetic run twice, through doubling, and compare (REGISTRATION.md, Outputs)."""

import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from scripts import fit_arms, score, score_check
from tests.model import synthetic_run
from uprating_model import configs, records, runs

ORIGINS = (2017, 2019)  # Overlap in 2020 and 2021.


def _check_difference(out, row, treatment, metric, left, right, signal=False):
    """Rebuild the two levels of averaging (REGISTRATION.md, Paired differences and inference)."""
    by_year = defaultdict(list)
    for side, source in (("arm", left), ("comparator", right)):
        assert (row[side]["cfg"], row[side]["arm"]) == source
    for origin in ORIGINS:
        a, b = [records.load(out / f"cells/{cfg}/{treatment}/{arm}/{origin}.json")["cells"]
                for cfg, arm in (left, right)]
        # S3 covers just these horizons at the two origins in data/signal_family.csv.
        horizons = {2017: (3, 4), 2019: (4,)}[origin] if signal else range(1, 5)
        for h in horizons:
            by_year[origin + h].append(a[str(h)][metric] - b[str(h)][metric])
    means = [sum(values) / len(values) for values in by_year.values()]
    actual = row["subsets"]["test_b"]
    assert actual["n"] == len(means)
    assert actual["statistic"] == pytest.approx(sum(means) / len(means), rel=0, abs=1e-12)


def _check_contrasts(out, results, cfg):
    """Check both metrics, including the truncated shift's fallback (REGISTRATION.md, Scores)."""
    for treatment in ("measured", "suspended"):
        table = results[cfg][treatment]
        truncated = cfg + "-s12"
        for metric in ("energy", "log"):
            for name, arm, base in (("A2M-A0M", "A2M", "A0M"), ("A2-A0", "A2", "A0"),
                                    ("S3", "S3", "A0M")):
                _check_difference(out, table[name][metric], treatment, metric,
                                  (cfg, arm), (cfg, base), signal=name == "S3")
            row = results[truncated][treatment]["A2M-A0M"][metric]
            _check_difference(out, row, treatment, metric, (truncated, "A2M"), (cfg, "A0M"))


def _check_forward_beta(arms, results, failed_forward):
    """Compare encompassing estimates with both stored mappings (Forward distributions)."""
    for base in ("A0", "A0M"):
        if failed_forward and base == "A0":
            assert not (arms / "forward/A0-primary.json").exists()
            assert results["encompassing"][base] == {
                treatment: {"reason": "forward fit failed the convergence gate"}
                for treatment in ("measured", "suspended")
            }
            continue
        estimates = results["encompassing"][base]["measured"]
        for mapping in ("primary", "by_target_year"):
            stored = records.load(arms / f"forward/{base}-{mapping}.json")
            for k, variable in enumerate(("cpi", "earnings")):
                posterior = estimates[variable]["by_horizon"]
                chol = np.array(stored["beta_chol"][k])
                np.testing.assert_allclose(posterior["mean"], stored["beta_mean"][k],
                                           rtol=0, atol=1e-10)
                np.testing.assert_allclose(posterior["sd"], np.sqrt(np.diag(chol @ chol.T)),
                                           rtol=0, atol=1e-10)


def _snapshot(out):
    """Require strict JSON for every record and hash the entire publication (Outputs)."""
    digests = {}
    for path in out.rglob("*"):
        if path.is_file():
            if path.name not in (score.MANIFEST, runs.LOCK):
                assert path.suffix == ".json"
                json.loads(path.read_bytes(), parse_constant=pytest.fail)
            digests[path.relative_to(out).as_posix()] = records.sha256(path)
    assert set(score.OUTPUTS) | {score.MANIFEST, runs.MARKER} <= digests.keys()
    return digests


@pytest.mark.parametrize("case", ["complete", "failed-A0", "failed-S5"])
def test_score_and_double(monkeypatch, tmp_path, triple_lock, case):
    """Run all five sets, then extend and resume, with both scorers (REGISTRATION.md, Monte Carlo check).

    failed-A0 fails the forward A0 fit; failed-S5 fails S5 at every origin of seed set 0 (Fitting).
    """
    failed_forward = case == "failed-A0"
    with TemporaryDirectory(dir=tmp_path) as directory:
        root = Path(directory)
        if failed_forward:
            monkeypatch.setattr(synthetic_run, "FAILED", ("fwd", "A0", 2026))
        if case == "failed-S5":
            monkeypatch.setattr(synthetic_run, "FAIL_EVERY", ("S5",))
        job = synthetic_run.install(monkeypatch, root, origins=ORIGINS, sets=5, draws=4, kept=8)
        # Keep the full seed sets, truncated shifts, the latest vintage and the CPI-only fits.
        fits = tuple(f for f in job.fits if f.s in (None, 14, 24))
        shifts = tuple(c for c in job.shifts if c.cfg in fit_arms.SETS or (
            c.cfg in ("k0-s12", "k0-s14", "k0-s24") and c.arm in ("A2M", "A2")))
        monkeypatch.setattr(configs, "fits", lambda: fits)
        monkeypatch.setattr(configs, "combinations", lambda: shifts)
        out = root / "scores"
        calibration = root / "calibration.json"
        records.write(calibration, {"iid": False, "calibration": {
            "test_b": {"kappa": 1.1}, "test_a": {"kappa": 1.2}, "test_b_ex_2021_23": {"kappa": 1.3}}})
        # Keep the fixture's invented inputs in process. Supply only synthetic registrations
        # and omit the external A1 reference. The entire scoring pipeline runs unchanged.
        tables = {"POWER_HASHES.md": f"| `calibration.json` | {records.sha256(calibration)} |"}
        monkeypatch.setattr(score, "_table", tables.__getitem__)
        monkeypatch.setattr(score_check, "_committed", tables.__getitem__)
        monkeypatch.setattr(score_check, "_input_identity", lambda: (job.provenance["inputs"], None))
        monkeypatch.setattr(score_check, "N_DRAWS", job.draws)
        monkeypatch.setattr(score, "_published", lambda: [])
        monkeypatch.setattr(score, "ProcessPoolExecutor", fit_arms.ProcessPoolExecutor)
        cases = [([], "k0")]
        if not failed_forward:
            cases.append((["--doubled"], "k0d"))
        failures = []
        for extra, cfg in cases:
            job.run(*extra)
            tables["DRAW_HASHES.md"] = records.sha256(job.out / "manifest.sha256")
            common = ["--arms", str(job.out), "--calibration", str(calibration), *extra]
            args = [*common, "--out", str(out), "--workers", "1"]
            assert score.main(args) == 0
            check = [*common, "--scores", str(out), "--out", str(root / "check")]
            results = records.load(out / "contrasts.json")
            assert results["doubled"] is bool(extra)
            _check_contrasts(out, results, cfg)
            _check_forward_beta(job.out, results, failed_forward)
            if case == "failed-S5":
                assert not any(records.load(job.out / f"fits/k0/S5/{o}.json")["passed"] for o in ORIGINS)
                for treatment in ("measured", "suspended"):
                    for metric in ("energy", "log"):
                        row = results[cfg][treatment]["S5"][metric]
                        assert row["cells"] == [] and row["arm"]["mean"] is None
            if not failed_forward:
                # Force reconstruction on the base run. Also resume the complete doubled run.
                expected = _snapshot(out)
                if not extra:
                    (out / score.MANIFEST).unlink()
                    (out / f"cells/{cfg}/measured/A2M/2017.json").unlink()
                assert score.main(args) == 0
                assert _snapshot(out) == expected
            status = score_check.main(check)
            rows = records.load(root / f"check/{cfg}.json")["comparisons"]
            assert len(rows) > 10_000
            if failed_forward:
                reasons = [r for r in rows if r["name"].startswith("contrasts/encompassing/A0/")]
                assert len(reasons) == 2 and all(r["pass"] for r in reasons)
                assert not any(r["name"].startswith("forward/A0/") for r in rows)
            failed = [row["name"] for row in rows if not row["pass"]]
            assert status == int(bool(failed))
            failures.extend(failed)
        assert not failures, "\n".join(failures)
