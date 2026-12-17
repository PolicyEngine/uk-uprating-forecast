"""Synthetic A2M minus A0M experiments (REGISTRATION.md, Power simulation).

Plug-in estimation scores each origin from its posterior mode. Beta's error
covariance C needs parameter spread: at a single draw it is singular from 2015
(power_choices.md item 8, amended), so C takes the registered form over draws
from the Laplace approximation about the mode.
"""

import numpy as np
from scipy.optimize import minimize

from . import arms, beta, diagnostics, generator, inference, params, posterior, sbc, scores

ARM = "A0M"
N_DRAWS = 2_000
MCMC_DRAWS = 2_500
LAPLACE_DRAWS = 500
LAPLACE_MIN = 50
LAPLACE_BLOCKS = 20
EIGEN_FLOOR = 1e-8
FORMS = ("base", "oracle")
SCENARIOS = {
    0: ("base", None), 1: ("base", 0.0), 2: ("oracle", 0.0),
    3: ("oracle", 0.25), 4: ("oracle", 0.5), 5: ("base", None),
    6: ("base", None), 7: ("base", None), 8: ("base", None),
}
GAINS = {1: 1.0, 2: 2.5, 3: 5.0, 4: 10.0}

_ORIGINS = tuple(map(int, inference.ORIGINS))
_TARGETS = inference.CELLS.sum(axis=1)
_VARIABLES = np.array([[1.0, 0.5], [0.5, 1.0]])
_LAGS = np.abs(np.subtract.outer(np.arange(4), np.arange(4)))
_A_CHOL = np.linalg.cholesky(_VARIABLES)
_EPS_CHOL = np.linalg.cholesky(np.kron(_VARIABLES, 0.7**_LAGS))


def pool(draws):
    """Retain stable forward rows (REGISTRATION.md, Models and Power simulation)."""
    return diagnostics.retained(draws, ARM)[0]


def _q(p, lag, z):
    """Reading quadratic forms by draw and year (REGISTRATION.md, A0M)."""
    m = p["m"][:, None]
    v = z - m - p["Psi"][:, None] * (lag - m)
    white = np.linalg.solve(p["Lv"], v.swapaxes(1, 2))
    return (white**2).sum(axis=1)


def moments(p, data):
    """Four predictive means and covariances for one draw (REGISTRATION.md, A0M)."""
    # The path means are fixed and each covariance is linear in the five
    # annual scales. Evaluate the Gaussian recursion at their expectations.
    nu, = p["nu"]
    q = _q(p, data["s"][-1], data["z_o"])[0, 0]
    w = np.full((1, 1, 5), nu / (nu - 2))
    w[0, 0, 0] = (nu + q) / nu
    means, cov = generator.gaussian_components(ARM, p, data, w)
    return means[0, 0], cov[0, 0]


def _at_origin(full, origin):
    """Cut the synthetic history at spring o (REGISTRATION.md, Information set)."""
    n = origin - full["start"]
    return {
        **full, "origin": origin, "years": full["years"][:n], "s": full["s"][:n],
        "z": full["z"][:n - 1], "z_o": full["z"][n - 1],
    }


def _errors(rng, tau):
    """Correlated and iid e on the same normals (REGISTRATION.md, The synthetic forecaster)."""
    raw = rng.standard_normal((len(tau) // 4, 10))
    a = raw[:, :2] @ _A_CHOL.T
    eps = raw[:, 2:] @ _EPS_CHOL.T
    noise = np.sqrt(0.3) * a[:, :, None] + np.sqrt(0.7) * eps.reshape(-1, 2, 4)
    iid = raw[:, 2:].reshape(-1, 2, 4)
    return (0.5 * tau * noise.transpose(0, 2, 1).reshape(-1, 2),
            0.5 * tau * iid.transpose(0, 2, 1).reshape(-1, 2))


def _mode(data, starts):
    """Highest sampled-scale optimum over all starts (REGISTRATION.md, Power simulation)."""
    d = starts.shape[1]
    step = np.cbrt(np.finfo(np.float64).eps)

    def objective(x):
        # Batch the point and both sides of every central difference.
        h = step * np.maximum(1.0, np.abs(x))
        offsets = np.diag(h)
        rows = np.vstack((x, x + offsets, x - offsets))
        loss = -posterior.logpost(ARM, rows, data)
        gradient = (loss[1:d + 1] - loss[d + 1:]) / (2 * h)
        return loss[0], gradient

    results = [minimize(objective, start, jac=True, method="L-BFGS-B") for start in starts]
    # Re-evaluate the returned points, including any unsuccessful optimisations.
    values = posterior.logpost(ARM, np.stack([r.x for r in results]), data)
    best = results[int(values.argmax())]
    return best.x, bool(best.success)


def _covariance(p, data, earlier, var_mu):
    """Current-draw error covariance of earlier cells (REGISTRATION.md, A2 and A2M)."""
    years = np.arange(_ORIGINS[0], data["origin"])
    i = years - data["start"] - 1
    info = {
        "years": years, "q": _q(p, data["s"][i], data["z"][i]),
        "var_mu": var_mu[earlier],
    }
    return beta.error_covariance(ARM, p, inference.CELLS[earlier], info)


def _hessian(data, x):
    """Second differences of the log posterior at x (power_choices.md amendment A2).

    Every entry, the diagonal included, takes the mixed stencil at x +- h_i e_i
    +- h_j e_j, so a diagonal entry is the central second difference at 2 h_i.
    """
    d = len(x)
    h = np.finfo(np.float64).eps ** 0.25 * np.maximum(1.0, np.abs(x))
    E = np.diag(h)
    signs = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    rows = np.array([x + si * E[i] + sj * E[j] for i in range(d) for j in range(d) for si, sj in signs])
    f = posterior.logpost(ARM, rows, data).reshape(d, d, 4)
    H = (f[..., 0] - f[..., 1] - f[..., 2] + f[..., 3]) / (4 * np.outer(h, h))
    return (H + H.T) / 2


def _laplace(data, mode, seed):
    """Laplace draws about the mode for beta's C (power_choices.md item 8).

    For adjacent origins j, j + 1 with the same target, the error differences
    at h = 2, 3, 4 are rows of Phi**(h - 1) applied to the same two shocks,
    and Cayley-Hamilton makes them dependent at any single Phi. Draws from
    N(mode, (-H)^-1) on the sampled scale, kept as the retained rule keeps
    draws (spectral radius below 0.98), give C its registered mean over draws
    and each cell's var mu. If fewer than LAPLACE_MIN are kept, further blocks
    of LAPLACE_DRAWS continue the same stream until LAPLACE_MIN are kept or
    LAPLACE_BLOCKS blocks are drawn; if fewer than two are then kept, C uses
    the first block without the cut (amendment A6). Returns the kept
    parameters, var mu (4, 2) and a record of the draws below the cut, the
    draws used, the blocks drawn, any uncut fallback and floored curvatures.
    """
    w, Q = np.linalg.eigh(-_hessian(data, mode))
    if not w[-1] > 0:
        raise ValueError("the log posterior has no negative curvature at the mode")
    floor = EIGEN_FLOOR * w[-1]
    rng = np.random.default_rng(seed)
    blocks, first = [], None
    while len(blocks) < LAPLACE_BLOCKS and sum(map(len, blocks)) < LAPLACE_MIN:
        z = rng.standard_normal((LAPLACE_DRAWS, len(mode)))
        theta = mode + (z / np.sqrt(np.maximum(w, floor))) @ Q.T
        first = theta if first is None else first
        blocks.append(pool(theta[None]))
    rows = np.concatenate(blocks)
    stable = len(rows)
    uncut = stable < 2
    if uncut:
        rows = first
    kept = params.unpack(ARM, rows)
    info = {"laplace_kept": stable, "laplace_used": len(rows), "laplace_blocks": len(blocks),
            "laplace_uncut": uncut, "hessian_floored": int(np.count_nonzero(w < floor))}
    return kept, _means(kept, data).var(axis=0), info


def _means(p, data):
    """Every draw's four predictive means (D, 4, 2) at once (REGISTRATION.md, A0M)."""
    # The means do not depend on the scales; pass moments' scales for each draw.
    nu = p["nu"]
    q = _q(p, data["s"][-1], data["z_o"])[:, 0]
    w = np.repeat((nu / (nu - 2))[:, None, None], 5, axis=2)
    w[:, 0, 0] = (nu + q) / nu
    return generator.gaussian_components(ARM, p, data, w)[0][:, 0]


def _weights(earlier, C, residual, gap):
    """Update each variable's four weights (REGISTRATION.md, A2 and A2M)."""
    h = inference.CELLS[earlier, 1]
    mean, chol = np.empty((2, 4)), np.empty((2, 4, 4))
    for k in range(2):
        mean[k], _, chol[k] = beta.posterior(residual[earlier, k], gap[earlier, k], h, C[k])
    return mean, chol


class Replication:
    """One reusable synthetic experiment (REGISTRATION.md, Power simulation)."""

    def __init__(self, seed_ints, pool, s1993, modes=None):
        """Split streams once in registered order (REGISTRATION.md, Software and seeds)."""
        self.seed = list(map(int, seed_ints))
        if not len(pool):
            raise ValueError("the forward pool has no retained draws")
        truth, history, errors, plugin, self.mcmc = np.random.SeedSequence(self.seed).spawn(5)
        starts, draws, weights, laplace = plugin.spawn(4)
        self.index = int(np.random.default_rng(truth).integers(len(pool)))
        self.theta = np.array(pool[self.index], dtype=np.float64)
        self.full = sbc.simulate(ARM, self.theta, 2027, s1993, np.random.default_rng(history))
        self.data = {o: _at_origin(self.full, o) for o in _ORIGINS}
        self.y = self.full["s"][_TARGETS - self.full["start"]]

        true = params.unpack(ARM, self.theta[None])
        predictive = [moments(true, self.data[o]) for o in _ORIGINS]
        self.mu_star = np.concatenate([mu for mu, _ in predictive])
        cov = np.concatenate([V for _, V in predictive])
        self.tau = np.sqrt(cov.diagonal(axis1=1, axis2=2))
        self.e, self.e_iid = _errors(np.random.default_rng(errors), self.tau)

        self._modes(starts, modes)
        self.mu_B = np.empty_like(self.y)
        self.C = {}
        self.var_mu = np.zeros_like(self.y)
        for i, (o, child) in enumerate(zip(_ORIGINS, laplace.spawn(len(_ORIGINS)))):
            p = params.unpack(ARM, self.modes[i:i + 1])
            group = slice(4 * i, 4 * i + 4)
            self.mu_B[group], cov[group] = moments(p, self.data[o])
            draws_o, self.var_mu[group], info = _laplace(self.data[o], self.modes[i], child)
            self.mode_info[o].update(info)
            self.C[o] = _covariance(draws_o, self.data[o], _TARGETS < o, self.var_mu)

        z = np.random.default_rng(draws).standard_normal((len(_ORIGINS), 4, N_DRAWS, 2))
        L = np.linalg.cholesky(cov)
        self.base_draws = self.mu_B[:, None] + z.reshape(-1, N_DRAWS, 2) @ L.swapaxes(1, 2)
        self.Z_beta = np.random.default_rng(weights).standard_normal((len(_ORIGINS), N_DRAWS, 2, 4))
        self.perms = scores.permutations(N_DRAWS)
        self.base_score = scores.energy_score(self.base_draws, self.y, self.perms)

    def _modes(self, seed, modes):
        """Fit from shared starts or replay stored rows (REGISTRATION.md, Power simulation)."""
        shape = (len(_ORIGINS), len(params.names(ARM)))
        if modes is None:
            starts = params.prior_draw(ARM, np.random.default_rng(seed), 4)
            self.modes = np.empty(shape)
        else:
            self.modes = np.array(modes, dtype=np.float64)
            if self.modes.shape != shape or not np.isfinite(self.modes).all():
                raise ValueError(f"expected finite modes of shape {shape}")
        self.mode_info = {}
        for i, o in enumerate(_ORIGINS):
            # Optimiser success cannot be inferred from a saved parameter row.
            success = None
            if modes is None:
                self.modes[i], success = _mode(self.data[o], starts)
            self.mode_info[o] = {
                "success": success,
                "spectral_radius": float(diagnostics.spectral_radius(self.modes[i, :4].reshape(2, 2))),
                "logpost": float(posterior.logpost(ARM, self.modes[i:i + 1], self.data[o])[0]),
            }

    def forecast(self, form, lam, iid=False):
        """Build f at a given lambda (REGISTRATION.md, The synthetic forecaster)."""
        if form not in FORMS:
            raise ValueError(f"unknown forecast form {form!r}")
        mu = self.mu_B if form == "base" else self.mu_star
        centre = self.y if lam == 1 else mu + lam * (self.y - mu)
        return centre + (self.e_iid if iid else self.e)

    def evaluate(self, form, lam, iid=False):
        """Rescore with the same fits and random draws (REGISTRATION.md, Power simulation)."""
        f = self.forecast(form, lam, iid)
        residual, gap = self.y - self.mu_B, f - self.mu_B
        combined = np.empty_like(self.base_draws)
        for i, o in enumerate(_ORIGINS):
            group = slice(4 * i, 4 * i + 4)
            mean, chol = _weights(_TARGETS < o, self.C[o], residual, gap)
            # Each plug-in draw is a group of one, with its own beta.
            base = self.base_draws[group].transpose(1, 0, 2)[:, None]
            shifted = generator.combine(base, self.mu_B[group], f[group], mean, chol, self.Z_beta[i])
            combined[group] = shifted[:, 0].transpose(1, 0, 2)
        score = scores.energy_score(combined, self.y, self.perms)
        return {"delta": score - self.base_score, "base": self.base_score}

    def record(self):
        """Store the rows needed for replay (REGISTRATION.md, Power simulation)."""
        return {"seed": self.seed, "index": self.index, "modes": self.modes.tolist(),
                "mode_info": self.mode_info}


def mcmc_check(rep, form, lam):
    """Check the same synthetic forecaster with full fits (REGISTRATION.md, Plug-in check)."""
    stream = np.random.SeedSequence(rep.mcmc.entropy, spawn_key=rep.mcmc.spawn_key)
    # The base form centres f on the arm being scored, so here on the MCMC
    # arm's own mean (power_choices.md item 15); the oracle form is unchanged.
    f = rep.forecast(form, lam) if form == "oracle" else np.full_like(rep.y, np.nan)
    if form not in FORMS:
        raise ValueError(f"unknown forecast form {form!r}")
    n = MCMC_DRAWS
    perms = scores.permutations(2 * n)
    mu = np.full_like(rep.y, np.nan)
    var_mu = np.full_like(rep.y, np.nan)
    delta = np.full(len(rep.y), np.nan)
    fits = {}
    for i, child in enumerate(stream.spawn(len(_ORIGINS))):
        o = _ORIGINS[i]
        fit_seed, paths_seed = child.spawn(2)
        fit = arms.fit(ARM, rep.data[o], fit_seed)
        fits[o] = {key: fit[key] for key in ("passed", "rerun", "accept")}
        if not fit["passed"]:
            continue

        retained = pool(fit["draws"])
        p = params.unpack(ARM, retained[diagnostics.pick(len(retained), n)])
        u, z, b, _ = paths_seed.spawn(4)
        U = np.random.default_rng(u).random((n, 5))
        Z = np.random.default_rng(z).standard_normal((n, 5, 5))
        Z_beta = np.random.default_rng(b).standard_normal((n, 2, 4))
        pairs, means = generator.paths(ARM, p, rep.data[o], U, Z)
        group = slice(4 * i, 4 * i + 4)
        mu[group] = pairs.mean(axis=(0, 1))
        var_mu[group] = means.var(axis=0)
        if form == "base":
            y = rep.y[group]
            centre = y if lam == 1 else mu[group] + lam * (y - mu[group])
            f[group] = centre + rep.e[group]

        # A failed origin has no base forecast to use in later beta fits.
        earlier = (_TARGETS < o) & np.isfinite(mu[:, 0])
        C = _covariance(p, rep.data[o], earlier, var_mu)
        mean, chol = _weights(earlier, C, rep.y - mu, f - mu)
        shifted = generator.combine(pairs, mu[group], f[group], mean, chol, Z_beta)
        base, combined = [paths.reshape(2 * n, 4, 2).transpose(1, 0, 2) for paths in (pairs, shifted)]
        delta[group] = (scores.energy_score(combined, rep.y[group], perms)
                        - scores.energy_score(base, rep.y[group], perms))
    return {"delta": delta, "fits": fits}
