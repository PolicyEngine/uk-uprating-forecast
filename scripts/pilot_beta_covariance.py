#!/usr/bin/env python3
"""Pilot for docs/power_choices.md item 8: which plug-in C for beta tracks the MCMC pipeline?

Synthetic data only, on the unregistered stream 95. Each replication draws a true
parameter row from a prior-drawn pool (spectral radius below 0.98), builds a
power.Replication and compares beta and the test-B mean difference under several
treatments of beta's error covariance C with the registered MCMC pipeline on the
same synthetic history:

- single: C_d at the mode with no var mu, the reading item 8 first took. It is
  singular from 2015, so it is tried with a diagonal ridge of sqrt(eps), 1e3 sqrt(eps)
  and 1e6 sqrt(eps) times its largest variance, and with its null space projected out;
- delta: C_d at the mode plus a delta-method var mu from the Laplace covariance;
- laplace: the amended item 8, as power.Replication now builds C.

Usage: pilot_beta_covariance.py N_REPLICATIONS OUT.json [WORKERS]
       pilot_beta_covariance.py --summary OUT.json
"""

import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from uprating_model import arms, diagnostics, generator, inference, params, power, scores

ORIGINS = power._ORIGINS
TARGETS = power._TARGETS
RIDGE = np.sqrt(np.finfo(np.float64).eps)
VARIANTS = ("ridge", "ridge_1e3", "ridge_1e6", "project", "delta", "laplace")
S1993 = np.array([3.0, 3.308])
REPORTED = (2015, 2018, 2022)


def make_pool(n=60):
    rng = np.random.default_rng(np.random.SeedSequence([95, 9]))
    rows = []
    while len(rows) < n:
        theta = params.prior_draw("A0M", rng, 1)[0]
        if diagnostics.spectral_radius(params.unpack("A0M", theta[None])["Phi"])[0] < 0.98:
            rows.append(theta)
    return np.array(rows)


def small_eigs(C, k=4):
    lam = np.linalg.eigvalsh(C)
    return (lam[:k] / lam[-1]).tolist()


def single_C(rep, i, var_mu):
    o = ORIGINS[i]
    p = params.unpack("A0M", rep.modes[i:i + 1])
    return power._covariance(p, rep.data[o], TARGETS < o, var_mu)


def delta_var_mu(rep):
    """Delta-method var mu at each origin's mode from the Laplace covariance."""
    out = np.zeros_like(rep.y)
    for i, o in enumerate(ORIGINS):
        x = rep.modes[i]
        w, Q = np.linalg.eigh(-power._hessian(rep.data[o], x))
        S = (Q / np.maximum(w, power.EIGEN_FLOOR * w[-1])) @ Q.T
        step = 1e-5 * np.maximum(1, np.abs(x))
        eye = np.eye(len(x))
        mu = lambda t: power.moments(params.unpack("A0M", t[None]), rep.data[o])[0]
        J = np.stack([(mu(x + step[j] * eye[j]) - mu(x - step[j] * eye[j])) / (2 * step[j])
                      for j in range(len(x))], axis=-1)
        out[4 * i:4 * i + 4] = np.einsum("hkd,de,hke->hk", J, S, J)
    return out


def weights(r, delta, h, C, project=False):
    """beta.posterior's algebra, optionally on C's column space only."""
    eye = np.eye(4)
    mean = np.full(4, 0.5)
    cov = 0.5**2 + 0.25**2 * eye
    if len(r):
        design = delta[:, None] * eye[h - 1]
        rhs = np.column_stack((design, r - design @ mean))
        if project:
            lam, Q = np.linalg.eigh(C)
            keep = lam > 1e-9 * lam[-1]
            white = (Q[:, keep] / np.sqrt(lam[keep])).T @ rhs
        else:
            white = np.linalg.solve(np.linalg.cholesky(C), rhs)
        X, y = white[:, :4], white[:, 4]
        precision = np.linalg.solve(cov, eye) + X.T @ X
        cov = np.linalg.solve(precision, eye)
        cov = (cov + cov.T) / 2
        mean = mean + cov @ (X.T @ y)
    return mean, np.linalg.cholesky(cov)


def betas(rep, variant, f, var_delta):
    out = {}
    residual, gap = rep.y - rep.mu_B, f - rep.mu_B
    zero = np.zeros_like(rep.y)
    for i, o in enumerate(ORIGINS):
        earlier = TARGETS < o
        h = inference.CELLS[earlier, 1]
        if variant == "laplace":
            C = rep.C[o]
        else:
            C = single_C(rep, i, var_delta if variant == "delta" else zero)
        mean, chol = np.empty((2, 4)), np.empty((2, 4, 4))
        for k in range(2):
            c = C[k]
            if variant.startswith("ridge") and len(c):
                scale = {"ridge": 1.0, "ridge_1e3": 1e3, "ridge_1e6": 1e6}[variant]
                c = c + scale * RIDGE * c.diagonal().max() * np.eye(len(c))
            mean[k], chol[k] = weights(residual[earlier, k], gap[earlier, k], h, c, variant == "project")
        out[o] = (mean, chol)
    return out


def score(rep, b, f):
    combined = np.empty_like(rep.base_draws)
    for i, o in enumerate(ORIGINS):
        g = slice(4 * i, 4 * i + 4)
        base = rep.base_draws[g].transpose(1, 0, 2)[:, None]
        shifted = generator.combine(base, rep.mu_B[g], f[g], *b[o], rep.Z_beta[i])
        combined[g] = shifted[:, 0].transpose(1, 0, 2)
    return scores.energy_score(combined, rep.y, rep.perms) - rep.base_score


def mcmc_fits(rep):
    """The registered fits and paths at each origin, as power.mcmc_check runs them."""
    stream = np.random.SeedSequence(rep.mcmc.entropy, spawn_key=rep.mcmc.spawn_key)
    n = power.MCMC_DRAWS
    mu = np.full_like(rep.y, np.nan)
    var_mu = np.full_like(rep.y, np.nan)
    state, gates = {}, {}
    for i, child in enumerate(stream.spawn(len(ORIGINS))):
        o = ORIGINS[i]
        fit_seed, paths_seed = child.spawn(2)
        fit = arms.fit("A0M", rep.data[o], fit_seed)
        gates[o] = bool(fit["passed"])
        if not fit["passed"]:
            continue
        kept = power.pool(fit["draws"])
        p = params.unpack("A0M", kept[diagnostics.pick(len(kept), n)])
        u, z, b, _ = paths_seed.spawn(4)
        U = np.random.default_rng(u).random((n, 5))
        Z = np.random.default_rng(z).standard_normal((n, 5, 5))
        Z_beta = np.random.default_rng(b).standard_normal((n, 2, 4))
        pairs, means = generator.paths("A0M", p, rep.data[o], U, Z)
        g = slice(4 * i, 4 * i + 4)
        mu[g], var_mu[g] = pairs.mean(axis=(0, 1)), means.var(axis=0)
        state[o] = (p, pairs, Z_beta)
    return state, mu, var_mu, gates


def mcmc(rep, f, fits):
    state, mu, var_mu, gates = fits
    delta = np.full(len(rep.y), np.nan)
    out = {}
    perms = scores.permutations(2 * power.MCMC_DRAWS)
    for i, o in enumerate(ORIGINS):
        if o not in state:
            continue
        p, pairs, Z_beta = state[o]
        g = slice(4 * i, 4 * i + 4)
        earlier = (TARGETS < o) & np.isfinite(mu[:, 0])
        C = power._covariance(p, rep.data[o], earlier, var_mu)
        mean, chol = power._weights(earlier, C, rep.y - mu, f - mu)
        out[o] = (mean, chol, [small_eigs(c) if len(c) else None for c in C])
        shifted = generator.combine(pairs, mu[g], f[g], mean, chol, Z_beta)
        base, comb = [x.reshape(-1, 4, 2).transpose(1, 0, 2) for x in (pairs, shifted)]
        delta[g] = scores.energy_score(comb, rep.y[g], perms) - scores.energy_score(base, rep.y[g], perms)
    return out, delta, gates


def describe(b):
    return {str(o): [b[o][0].tolist(), np.diagonal(b[o][1] @ b[o][1].swapaxes(-1, -2), axis1=-2, axis2=-1).tolist()]
            for o in REPORTED if o in b}


def one(r):
    t0 = time.perf_counter()
    rep = power.Replication([95, 7, r], make_pool(), S1993)
    out = {"r": r, "build_s": time.perf_counter() - t0, "lam": {},
           "laplace_kept": [rep.mode_info[o]["laplace_kept"] for o in ORIGINS],
           "hessian_floored": [rep.mode_info[o]["hessian_floored"] for o in ORIGINS],
           "mode_radius": [rep.mode_info[o]["spectral_radius"] for o in ORIGINS],
           "optimiser_success": [rep.mode_info[o]["success"] for o in ORIGINS],
           "eigs2022": {"single": [small_eigs(c) for c in single_C(rep, 12, np.zeros_like(rep.y))],
                        "laplace": [small_eigs(c) for c in rep.C[2022]]}}
    var_delta = delta_var_mu(rep)
    t1 = time.perf_counter()
    fits = mcmc_fits(rep)
    out["mcmc_s"] = time.perf_counter() - t1
    for lam in (0.25, 0.0):
        f = rep.forecast("oracle", lam)
        res = {}
        for v in VARIANTS:
            b = betas(rep, v, f, var_delta)
            res[v] = {"delta_bar": float(inference.summary(score(rep, b, f))["statistic"]), "beta": describe(b)}
        b, d, gates = mcmc(rep, f, fits)
        ok = np.isfinite(d)
        res["mcmc"] = {"delta_bar": float(inference.summary(np.where(ok, d, 0), subset=ok)["statistic"]),
                       "gates": {str(o): g for o, g in gates.items()}, "beta": describe(b),
                       "eigs2022": b[2022][2] if 2022 in b else None}
        out["lam"][f"oracle_{lam}"] = res
    out["total_s"] = time.perf_counter() - t0
    return out


def summary(results):
    print(f"replications: {len(results)}")
    print("build s max %.2f median %.2f; mcmc s median %.0f" % (
        max(r["build_s"] for r in results), np.median([r["build_s"] for r in results]),
        np.median([r["mcmc_s"] for r in results])))
    print("Laplace kept min", min(min(r["laplace_kept"]) for r in results),
          "| floored curvatures", sum(sum(r["hessian_floored"]) for r in results),
          "| mode radius max %.3f" % max(max(r["mode_radius"]) for r in results),
          "| optimiser misses", sum(not s for r in results for s in r["optimiser_success"]))
    gates = [g for r in results for g in r["lam"]["oracle_0.25"]["mcmc"]["gates"].values()]
    print("MCMC origin fits passing the gate:", sum(gates), "of", len(gates))
    for key in results[0]["lam"]:
        print(f"\n{key}: test-B mean difference, each variant against the MCMC pipeline")
        m = np.array([r["lam"][key]["mcmc"]["delta_bar"] for r in results])
        print(f"  {'mcmc':10s} mean {m.mean():+.4f}")
        for v in VARIANTS:
            d = np.array([r["lam"][key][v]["delta_bar"] for r in results])
            print(f"  {v:10s} mean {d.mean():+.4f}  corr {np.corrcoef(d, m)[0, 1]:.3f}  "
                  f"mean |diff| {np.abs(d - m).mean():.4f}  same sign {np.sum(np.sign(d) == np.sign(m))}/{len(d)}")
        for o in map(str, REPORTED):
            rows = [r for r in results if o in r["lam"][key]["mcmc"]["beta"]]
            msd = np.array([np.sqrt(r["lam"][key]["mcmc"]["beta"][o][1]) for r in rows])
            mmu = np.array([r["lam"][key]["mcmc"]["beta"][o][0] for r in rows])
            print(f"  beta at {o}: median sd ratio to MCMC (CPI h1-4 | earnings h1-4), mean |mean diff|")
            for v in VARIANTS:
                sd = np.array([np.sqrt(r["lam"][key][v]["beta"][o][1]) for r in rows])
                mu = np.array([r["lam"][key][v]["beta"][o][0] for r in rows])
                ratio = np.median(sd / msd, axis=0)
                print(f"    {v:10s} {np.round(ratio[0], 2)} | {np.round(ratio[1], 2)}  {np.abs(mu - mmu).mean():.3f}")
    print("\nsmallest eigenvalues over the largest, 2022, CPI (median over replications)")
    for name in ("single", "laplace"):
        print(f"  {name:10s}", np.median([r["eigs2022"][name][0] for r in results], axis=0))
    e = [r["lam"]["oracle_0.25"]["mcmc"]["eigs2022"][0] for r in results if r["lam"]["oracle_0.25"]["mcmc"]["eigs2022"]]
    print(f"  {'mcmc':10s}", np.median(e, axis=0))


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        summary(json.load(open(sys.argv[2])))
        raise SystemExit(0)
    n, path = int(sys.argv[1]), sys.argv[2]
    workers = min(int(sys.argv[3]) if len(sys.argv) > 3 else 4, 4)
    results = []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for res in pool.map(one, range(n)):
            results.append(res)
            print(f"replication {res['r']} done in {res['total_s']:.0f} s", flush=True)
            with open(path, "w") as fh:
                json.dump(results, fh)
    summary(results)
