"""Recompute a stored run in plain loops (REGISTRATION.md, A2 and A2M, Forward distributions).

This file uses none of beta, combos or the runner's own arithmetic. It shares
only the parameter transform, the loaders' values and the stored files.
"""

import hashlib
import shutil

import numpy as np
import pytest

from tests.model import synthetic_run
from uprating_model import configs, forecasts, generator, inputs, one_reading, params, records

CELLS = [(o, h) for o in range(2010, 2023) for h in range(1, 5)]


def _selected(out, fit, name, origin, n=None):
    """Discard, pick and transform the stored chains."""
    x = np.load(out / f"fits/{name}/{fit.arm}/{origin}.npy").reshape(-1, len(params.names(
        fit.model, nu_fixed=fit.nu_fixed)))
    x = x[np.abs(np.linalg.eigvals(x[:, :4].reshape(-1, 2, 2))).max(axis=1) < 0.98]
    rows = range(len(x)) if n is None else [i * len(x) // n for i in range(n)]
    return params.unpack(fit.model, x[rows], nu_fixed=fit.nu_fixed), len(x)


def _covariance(p, base, data, last, cells, var_mu, k):
    """Average, over draws, each pair of cells' sum over the years they share.

    Without the earnings reading an origin has seen only its CPI surprise. The part of the
    earnings surprise that CPI does not explain is still unknown there.
    """
    cpi_only = base == "A0M" and np.isnan(data["z"][:, 1]).all()
    C = np.diag(np.asarray(var_mu, dtype=float))
    for d in range(len(p["nu"])):
        nu, m = p["nu"][d], p["m"][d]
        power = [np.linalg.matrix_power(p["Phi"][d], i) for i in range(5)]
        scale = {}
        for t in range(2010, last + 1):
            if base == "A0":
                scale[t] = nu / (nu - 2)
            else:
                i = t - data["start"]
                v = data["z"][i - 1] - m - p["Psi"][d] * (data["s"][i - 1] - m)
                if cpi_only:
                    scale[t] = (nu + v[0] ** 2 / p["Sigma_v"][d][0, 0]) / (nu - 1)
                else:
                    scale[t] = (nu + v @ np.linalg.inv(p["Sigma_v"][d]) @ v) / nu
        reading = 0 if base == "A0" else np.diag(p["G"][d]) @ p["Sigma_v"][d] @ np.diag(p["G"][d])
        unseen = np.zeros((2, 2))
        if cpi_only:
            S = p["Sigma_v"][d]
            unseen[1, 1] = p["G"][d][1] ** 2 * (S[1, 1] - S[0, 1] ** 2 / S[0, 0])
        for i, (oi, hi) in enumerate(cells):
            for j, (oj, hj) in enumerate(cells):
                for t in range(max(oi, oj), min(oi + hi, oj + hj) + 1):
                    # Each origin has seen its own year's readings.
                    V = p["Sigma"][d] + (reading if t > max(oi, oj) else unseen)
                    C[i, j] += scale[t] * (power[oi + hi - t] @ V @ power[oj + hj - t].T)[k, k] / len(p["nu"])
    return C


def _posterior(r, delta, h, C, b=0.5):
    """Solve the normal equations for four horizons with a shared component."""
    prior = np.linalg.inv(0.25 + 0.0625 * np.eye(4))
    X = np.zeros((len(r), 4))
    X[np.arange(len(r)), np.array(h, dtype=int) - 1] = delta
    weight = np.linalg.inv(C) if len(r) else np.zeros((0, 0))
    V = np.linalg.inv(prior + X.T @ weight @ X)
    return V @ (prior @ np.full(4, b) + X.T @ weight @ r), V


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """Build one base run and its doubled run, keeping the invented inputs in place."""
    with pytest.MonkeyPatch.context() as patches:
        job = synthetic_run.install(patches, tmp_path_factory.mktemp("joint"))
        job.run()
        job.run("--doubled")
        yield job
        shutil.rmtree(job.out)


def _moments(out, name, base):
    """Read each passed origin's plug-in mean and the variance of its means."""
    mu, var_mu = {}, {}
    for path in (out / f"paths/{name}/{base}").glob("*.pairs.npy"):
        origin = int(path.name[:4])
        mu[origin] = np.load(path).mean(axis=(0, 1))
        var_mu[origin] = np.load(path.with_name(f"{origin}.means.npy")).var(axis=0)
    return mu, var_mu


def _learn(p, base, data, last, mu, var_mu, f, k, vintage, b=0.5, suspended=False, independent=False):
    """Select the earlier cells and learn one variable's four weights."""
    rows = [i for i, (o, h) in enumerate(CELLS) if o in mu and o + h <= last and np.isfinite(f[i, k])
            and not (suspended and k == 1 and o + h == 2021)]
    cells = [CELLS[i] for i in rows]
    y = np.array([inputs.scoring_outturns(o, vintage)[str(o + h)][k] for o, h in cells])
    m = np.array([mu[o][h - 1, k] for o, h in cells])
    C = _covariance(p, base, data, last, cells, [var_mu[o][h - 1, k] for o, h in cells], k)
    if independent:
        targets = [o + h for o, h in cells]
        C = np.diag([C[i, i] * targets.count(t) for i, t in enumerate(targets)])
    return rows, *_posterior(y - m, f[rows, k] - m, [h for _, h in cells], C, b)


def _is_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)


def test_combinations(stored):
    """Rebuild every weight, shift and uncovered marginal (A2 and A2M, Signals, Sensitivities)."""
    fits = {(f.cfg, f.arm): f for f in stored.fits if not f.forward}
    kinds = set()
    for path in sorted((stored.out / "combos").rglob("*.json")):
        row = records.load(path)
        name, base, origin = row["base_cfg"], row["base"], row["origin"]
        fit = fits[name.removesuffix("d"), base]
        n = stored.draws * (2 if name.endswith("d") else 1)
        p, count = _selected(stored.out, fit, name, origin, n)
        assert (row["R"], row["pick"]) == (count, n)
        f = (forecasts.obr_matrix() if row["source"] == "OBR"
             else forecasts.signal_matrix(row["source"], variant=row["variant"]))
        mu, var_mu = _moments(stored.out, name, base)
        pairs = np.load(stored.out / f"paths/{name}/{base}/{origin}.pairs.npy")
        actual = np.load(path.with_suffix(".npy"))
        z = generator.crn(origin, fit.k, n_draws=n)[2]
        cells = slice(4 * (origin - 2010), 4 * (origin - 2010) + 4)
        for k in range(2):
            rows, mean, V = _learn(
                p, base, configs.data(fit, origin), origin - 1, mu, var_mu, f, k, fit.vintage,
                b={"k0-s10": 0.0, "k0-s11": 1.0}.get(row["cfg"], 0.5),
                suspended=row["treatment"] == "suspended", independent=row["cfg"] == "k0-s13")
            draws = mean + z[:, k] @ np.linalg.cholesky(V).T
            if row["kind"] == "truncated":
                _is_close(row["proposal_mean"][k], mean)
                weights = np.load(path.with_suffix(".beta.npy"))[:, k]
                assert ((weights >= 0) & (weights <= 1)).all()
                inside = ((draws > 0) & (draws < 1)).all(axis=1)
                if row["method"][k] == "rejection":
                    _is_close(weights[inside], draws[inside])
            else:
                weights = {"draw": draws, "mean": np.tile(mean, (n, 1)),
                           "one": np.ones((n, 4))}[row["kind"]]
                _is_close(row["beta_mean"][k], np.ones(4) if row["kind"] == "one" else mean)
                chol = np.array(row["beta_chol"][k])
                _is_close(chol @ chol.T, V if row["kind"] == "draw" else np.zeros((4, 4)))
            assert row["used"][k] == ([] if row["kind"] == "one" else rows)
            for h in range(4):
                before, after = pairs[:, :, h, k], actual[:, :, h, k]
                if np.isnan(f[cells][h, k]):
                    assert before.tobytes() == after.tobytes()
                else:
                    move = weights[:, h] * (f[cells][h, k] - mu[origin][h, k])
                    _is_close(after, before + move[:, None])
        kinds.add((row["kind"], row["source"], row["variant"], row["treatment"], base))
    assert kinds == {(c.kind, c.source, c.variant, c.treatment, c.base) for c in stored.shifts}
    assert not (stored.out / "combos/k0/measured/A2/2012.json").exists()


def test_fit_settings(stored):
    """Each record names its model, data vintage, history, prior and nu (Sensitivities)."""
    fits = {(f.cfg, f.arm): f for f in stored.fits if not f.forward}
    changed = 0
    for path in (stored.out / "fits").rglob("20[12][0-9].json"):
        row = records.load(path)
        if row["origin"] == 2026:
            continue
        fit = fits[row["cfg"].removesuffix("d"), row["arm"]]
        for field in ("model", "vintage", "start", "priors", "nu_fixed"):
            assert row[field] == getattr(fit, field)
        changed += row["priors"] is not None
    assert changed == 4 * len(synthetic_run.ORIGINS)


def test_forward(stored):
    """Rebuild both mappings from all retained draws (Forward distributions)."""
    f, target = forecasts.obr_matrix(), forecasts.obr_forward()
    for base in ("A0", "A0M"):
        fit = configs.Fit("fwd", base, base, origins=(2026,))
        p, count = _selected(stored.out, fit, "fwd", 2026)
        mu, var_mu = _moments(stored.out, "k0", base)
        paths = np.load(stored.out / f"forward/{base}.npy")[:, :, :, :4]
        z = generator.forward(base, p, configs.data(fit, 2026), 0, return_z_beta=True)[1]
        for mapping, horizons in (("primary", (0, 0, 1, 2)), ("by_target_year", (0, 1, 2, 3))):
            path = stored.out / f"forward/{base}-{mapping}"
            row, actual = records.load(path.with_suffix(".json")), np.load(f"{path}.npy")
            assert row["R"] == count == len(actual)
            for k in range(2):
                _, mean, V = _learn(p, base, configs.data(fit, 2026), 2026, mu, var_mu, f, k,
                                    "as_published")
                _is_close(row["beta_mean"][k], mean)
                weights = mean + z[:, :, k] @ np.linalg.cholesky(V).T
                for j, h in enumerate(horizons):
                    move = weights[:, :, h] * (target[j, k] - paths[..., j, k].mean())
                    _is_close(actual[:, :, :, j, k], paths[:, :, :, j, k] + move[:, None])


def test_scales_and_doubling(stored):
    """The stored uniforms give every fit's scales, and doubling extends the same streams."""
    fits = {(f.cfg, f.arm): f for f in stored.fits if not f.forward}
    for path in sorted((stored.out / "paths").rglob("*.json")):
        row = records.load(path)
        fit = fits[row["cfg"].removesuffix("d"), row["arm"]]
        uniforms = np.load(stored.out / (row["uniforms"] + ".npy"))
        p, _ = _selected(stored.out, fit, row["cfg"], row["origin"], row["pick"])
        route = one_reading if fit.s == 24 else generator
        w = route.forecast_weights(fit.model, p, configs.data(fit, row["origin"]), uniforms)
        assert row["w_sha256"] == hashlib.sha256(w.tobytes()).hexdigest()
        if row["cfg"].endswith("d"):
            first = np.load(stored.out / (row["uniforms"].replace("d/", "/") + ".npy"))
            np.testing.assert_array_equal(uniforms[:len(first)], first)
    cfg, arm, origin = synthetic_run.RERUN
    base = records.load(stored.out / f"fits/{cfg}/{arm}/{origin}.json")
    doubled = records.load(stored.out / f"fits/{cfg}d/{arm}/{origin}.json")
    assert base["rerun"] and base["kept"] == 160
    assert not doubled["rerun"] and doubled["kept"] == 320
    cfg, arm, origin = synthetic_run.FAILED
    assert not records.load(stored.out / f"fits/{cfg}/{arm}/{origin}.json")["passed"]
    assert not (stored.out / f"fits/{cfg}d/{arm}/{origin}.json").exists()
