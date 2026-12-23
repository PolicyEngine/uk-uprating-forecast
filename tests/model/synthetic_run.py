"""A complete arm run on disk, built from invented series (REGISTRATION.md, Outputs).

Every observation, outturn and forecast is random. Only the signals' coverage
comes from committed files, the two tables that list covered cells and hold no
forecast. Chains are short, the gate's decisions are
scripted and every seed is unregistered, so nothing here says anything about
the paper's series. Tests of later steps read the files this writes.
"""

import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import fit_arms as runner
from uprating_model import (
    arms, configs, diagnostics, efo_readings, env, forecasts, generator, inputs, params, records,
    runs, seeds,
)
from uprating_model.inference import CELLS

ORIGINS = (2010, 2011, 2012, 2017, 2020, 2022)
FAILED = ("k0", "A0", 2012)  # Misses the gate twice.
RERUN = ("k0", "A0M", 2011)  # Passes only on its rerun.
FAIL_EVERY = ()  # Arms that miss the gate twice at every origin of seed set 0.
DRAWS = 8
_ARMS = {"A0": 0, "A0M": 1, "A1": 2, "A1prime": 3, "A1′": 3, "S5": 4}
_SIGNALS = {"S2": 2, "S3": 3, "S4": 4}
_VARIANTS = {None: 0, "wedge_2011": 1, "eight_month": 2, "september": 3}
_MEAN = np.array([2.0, 4.0])
_fit = arms.fit


def _series(*key, rows=45):
    """One persistent bivariate history from 1985 for each label."""
    rng = np.random.default_rng([95, *key])
    x, out = np.zeros(2), np.empty((rows, 2))
    for t in range(rows):
        x = 0.5 * x + rng.normal(size=2)
        out[t] = _MEAN + x
    return out


def _short_fit(model, data, seed, **kwargs):
    """Run the real sampler briefly and script the gate (REGISTRATION.md, Fitting)."""
    here = [(cfg, arm, o) for cfg, arm, o in (FAILED, RERUN)
            if list(seed) == [95, o, _ARMS[arm], 0, 0]]
    if any(list(seed)[2:] == [_ARMS[arm], 0, 0] for arm in FAIL_EVERY):
        here = [FAILED]
    passes = [not here, here != [FAILED]]
    if not kwargs["reruns"]:
        passes = passes[1:]
    with patch.object(diagnostics, "convergence_gate", side_effect=passes):
        return _fit(model, data, seed, **kwargs)


def _arm_data(origin, vintage, start=1993, forward=False, with_survey=False):
    """Match the layout of inputs.arm_data (REGISTRATION.md, Data)."""
    v = int(vintage == "latest")
    last = origin if forward else origin - 1
    years = np.arange(start, last + 1)
    z = _series(1, v)[years[1:] - 1985]
    z[years[1:] < 2002, 1] = np.nan
    data = {"origin": origin, "start": start, "vintage": vintage, "years": years,
            "s": _series(0, v)[years - 1985], "z": z,
            "z_o": None if forward else _series(1, v)[origin - 1985],
            "sources": {"input_sha256": {"invented.csv": vintage}, "observations": []}}
    if with_survey:
        survey = _series(2, v)[:, 0]
        data.update(zS=np.where(years[1:] < 2007, np.nan, survey[years[1:] - 1985]),
                    zS_o=float(survey[origin - 1985]))
    return data


def _efo_data(origin, vintage, with_survey=False):
    """Move the 2020 and 2021 readings, as efo_readings does (REGISTRATION.md, Sensitivities)."""
    data = _arm_data(origin, vintage, with_survey=with_survey)
    if origin in (2020, 2021):
        z = _series(8)[data["years"][1:] - 1985]
        data.update(z=np.where(np.isnan(data["z"]), np.nan, z), z_o=_series(8)[origin - 1985])
    return data


def _b1_data(origin, *_, **__):
    """Match the layout of B1's two likelihood blocks (REGISTRATION.md, A1 and A1′)."""
    rng = np.random.default_rng([95, 3, origin])
    n = 2 * (origin - 2010)
    return {"a": rng.normal(size=(n, 2)), "a_lag": rng.normal(size=(n, 2)), "w_f": np.ones(n),
            "s": _series(4)[:20], "s_lag": _series(5)[:20], "w_o": np.ones(20),
            "sources": {"input_sha256": {"invented.csv": "b1"}}}


def outturns(origin, vintage):
    """Return invented targets in the layout of inputs.scoring_outturns."""
    y = _series(6, int(vintage == "latest"))
    return {str(t): y[t - 1985].tolist() for t in range(origin + 1, origin + 5)}


def _masks():
    """Read which cells each signal covers, without loading a forecast (REGISTRATION.md, Signals)."""
    index = {cell: i for i, cell in enumerate(map(tuple, CELLS))}
    masks = {(s, v): np.zeros((len(CELLS), 2), bool)
             for s, v in [("S2", None), ("S4", None), *(("S3", v) for v in _VARIANTS)]}

    def rows(name):
        with (inputs.DATA / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    for row in rows("signal_family.csv"):
        for (signal, variant), mask in masks.items():
            if signal == row["signal"] and variant in (None, "wedge_2011"):
                mask[index[int(row["origin"]), int(row["h"])]] = row["cpi"] == "1", row["earnings"] == "1"
    for row in rows("dates/s3_coverage.csv"):
        for variant in ("eight_month", "september"):
            if row["variant"] == forecasts._S3_FORWARD[variant] and row["covered"] == "True":
                masks["S3", variant][index[int(row["origin"]), int(row["h"])], 0] = True
    return masks


def _forecast(mask, *key):
    values = _MEAN + np.random.default_rng([95, 7, *key]).normal(size=mask.shape)
    return np.where(mask, values, np.nan)


def schedule(origins=ORIGINS, sets=2):
    """Cut the registered schedule to the configurations that differ in kind."""
    keep = {"a1", "fwd", "k0-s04", "k0-s14", "k0-s16", "k0-s23", "k0-s24",
            *(f"k{k}" for k in range(sets))}
    fits = tuple(f if f.forward else replace(f, origins=tuple(origins))
                 for f in configs.fits() if f.cfg in keep)
    shifts = tuple(c for c in configs.combinations() if c.base_cfg in keep)
    return fits, shifts


def install(monkeypatch, tmp_path, *, origins=ORIGINS, sets=2, draws=DRAWS, kept=40):
    """Patch every input and seed, and return the command for the arm runner.

    Call run() for a complete base run under out, and run("--doubled") after
    it. The patches stay in place for the rest of the test, so a reader of the
    stored files sees the same invented inputs. A base run of two seed sets at
    the default sizes takes about 15 MB, so remove out when done with it.
    """
    masks = _masks()
    fits, shifts = schedule(origins, sets)

    def arm_fit(origin, arm, k=0, s=None):
        return [95, int(origin), _ARMS[arm], int(k), s or 0]

    def signal_matrix(name, variant=None):
        return _forecast(masks[name, variant], _SIGNALS[name], _VARIANTS[variant])

    def streams(origin, k):
        root = np.random.SeedSequence([96, origin, k])
        return tuple(np.random.default_rng(s) for s in root.spawn(4))

    pool = params.prior_draw("A0M", np.random.default_rng(97), 4 * kept).reshape(4, kept, 17)
    path = tmp_path / "forward" / "forward-A0M.npy"
    digest = records.write_array(path, pool)
    names = params.names("A0M")
    runs.write(path.with_suffix(".json"), {
        "passed": True, "usable": True, "draws_sha256": digest, "seed": arm_fit(2026, "A0M"),
        "retained": len(diagnostics.retained(pool, "A0M")[0]), "parameters": names,
        "diagnostics": {n: {"rhat": 1.0, "ess_bulk": 2000, "ess_tail": 1500} for n in names},
        "accept": [0.25] * 4, "provenance": {"code": {"commit": "earlier"}}, "run": "earlier",
        "chains": 4, "kept": kept, "thin": 1})
    provenance = {
        "code": {"digest": env.code_digest(runner.ROOT)},
        "inputs": {"digest": "invented", "forward_sha256": digest, "signal_family_sha256": "family",
                   "signals": {f: f for files in runner.SIGNAL_FILES.values() for f in files},
                   "obr_forecast_errors_sha256": "spring", "obr_central_forecast_sha256": "autumn"}}
    for module, name, value in (
        (configs, "fits", lambda: fits), (configs, "combinations", lambda: shifts),
        (inputs, "arm_data", _arm_data), (inputs, "a1prime_data", _b1_data),
        (inputs, "b1_data_latest", lambda *, origin: _b1_data(origin)),
        (inputs, "scoring_outturns", outturns), (efo_readings, "arm_data", _efo_data),
        (forecasts, "obr_matrix", lambda: _forecast(np.ones((52, 2), bool), 0)),
        (forecasts, "signal_matrix", signal_matrix),
        (forecasts, "obr_forward", lambda: _forecast(np.ones((4, 2), bool), 9)),
        (seeds, "arm_fit", arm_fit), (seeds, "forecast_paths", lambda o, k=0: [96, o, k]),
        (seeds, "all_registered", lambda: [[95], [96]]), (generator, "_streams", streams),
        (arms, "fit", _short_fit), (arms, "ADAPT", 60), (arms, "KEPT", kept), (arms, "THIN", 1),
        (runner, "N_DRAWS", draws), (runner, "FORWARD_SHA256", digest),
        (runner, "FORWARD_RECORD_SHA256", records.sha256(path.with_suffix(".json"))),
        (runner, "_provenance", lambda: provenance),
        (runner, "ProcessPoolExecutor", lambda **_: ThreadPoolExecutor(1)),
    ):
        monkeypatch.setattr(module, name, value)
    out = tmp_path / "run"

    def run(*extra):
        args = ["--out", str(out), "--a0m-forward", str(path.parent), "--workers", "1"]
        assert runner.main([*args, *extra]) == 0

    return SimpleNamespace(out=out, run=run, draws=draws, fits=fits, shifts=shifts,
                           provenance=provenance)
