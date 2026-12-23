"""Unit gates 1, 3 and 4: the scipy reference side (REGISTRATION.md, Checks before any fit).

Written apart from `likelihood.py`, which another author built: this module reads parameter columns by
name and evaluates every density with scipy.stats, so a misreading of the registration would have to occur
twice, independently, to pass. Each gate draws 100 prior draws with the library's own `prior_draw` from
SeedSequence([20261207, gate, data set]) and compares the library's value with this reference to
|a - b| <= max(1e-8, 1e-9 |b|).
"""
import numpy as np
from scipy import stats

TOL_ABS, TOL_REL = 1e-8, 1e-9
A0 = ["phi_cc", "phi_ce", "phi_ec", "phi_ee", "log_sigma_c", "log_sigma_e", "z_rho", "log_nu_m2", "m_c", "m_e"]
A0M = A0 + ["psi_c", "psi_e", "g_c", "g_e", "log_sigma_vc", "log_sigma_ve", "z_rho_v"]
S5 = A0M + ["delta_S", "psi_S", "g_S", "log_sigma_vS"]
B1 = ["phi_cc", "phi_ce", "phi_ec", "phi_ee", "log_sigma_c", "log_sigma_e", "z_rho", "zeta", "log_kappa_c",
      "log_kappa_e", "log_nu_m2", "m_c", "m_e"]
NAMES = {"A0": A0, "A0M": A0M, "S5": S5, "B1": B1}


def _row(arm, theta):
    return dict(zip(NAMES[arm], np.asarray(theta, dtype=float)))


def _scale(s1, s2, rho):
    return np.array([[s1 * s1, rho * s1 * s2], [rho * s1 * s2, s2 * s2]])


def _common(p):
    Phi = np.array([[p["phi_cc"], p["phi_ce"]], [p["phi_ec"], p["phi_ee"]]])
    m = np.array([p["m_c"], p["m_e"]])
    nu = 2.0 + np.exp(p["log_nu_m2"])
    return Phi, m, nu


def _mvt(x, loc, shape, df, keep):
    keep = np.asarray(keep, dtype=bool)
    if not keep.any():
        return 0.0
    return float(stats.multivariate_t(loc=loc[keep], shape=shape[np.ix_(keep, keep)], df=df).logpdf(x[keep]))


# ── Likelihoods ──────────────────────────────────────────────────────────────


def loglik_a0(theta, data):
    """B1's outturn-block factor with log kappa = 0 and zeta = 0, under A0's parameters."""
    p = _row("A0", theta)
    Phi, m, nu = _common(p)
    S = _scale(np.exp(p["log_sigma_c"]), np.exp(p["log_sigma_e"]), np.tanh(p["z_rho"]))
    s = np.asarray(data["s"], dtype=float)
    total = 0.0
    for t in range(1, len(s)):
        r = (s[t] - m) - Phi @ (s[t - 1] - m)
        total += float(stats.multivariate_t(loc=np.zeros(2), shape=S, df=nu).logpdf(r))
    return total


def _bridge(arm, p):
    Phi, m, nu = _common(p)
    S = _scale(np.exp(p["log_sigma_c"]), np.exp(p["log_sigma_e"]), np.tanh(p["z_rho"]))
    Sv = _scale(np.exp(p["log_sigma_vc"]), np.exp(p["log_sigma_ve"]), np.tanh(p["z_rho_v"]))
    psi = np.array([p["psi_c"], p["psi_e"]])
    if arm == "A0M":
        V, Gt = Sv, np.diag([p["g_c"], p["g_e"]])
    else:
        V = np.zeros((3, 3))
        V[:2, :2], V[2, 2] = Sv, np.exp(p["log_sigma_vS"]) ** 2
        Gt = np.array([[p["g_c"], 0.0, 0.0], [0.0, p["g_e"], p["g_S"]]])
    k = V.shape[0]
    J = np.zeros((k + 2, k + 2))
    J[:k, :k], J[:k, k:], J[k:, :k], J[k:, k:] = V, V @ Gt.T, Gt @ V, Gt @ V @ Gt.T + S
    return Phi, m, nu, psi, V, J


def loglik_bridge(arm, theta, data):
    """A0M (arm "A0M") or S5's bridge model: the joint t of (z(t), [z_S(t),] s(t)) given s(t - 1), missing
    reading components deleted, plus the origin's reading term."""
    p = _row(arm, theta)
    Phi, m, nu, psi, V, J = _bridge(arm, p)
    s, z = np.asarray(data["s"], dtype=float), np.asarray(data["z"], dtype=float)
    k = V.shape[0]
    total = 0.0
    for t in range(1, len(s)):
        x = s[t - 1] - m
        zloc = m + psi * x
        obs, loc = list(z[t - 1]), list(zloc)
        if arm == "S5":
            obs.append(float(data["zS"][t - 1]))
            loc.append(m[1] + p["delta_S"] + p["psi_S"] * x[1])
        obs, loc = np.array(obs + list(s[t])), np.array(loc + list(m + Phi @ x))
        total += _mvt(obs, loc, J, nu, ~np.isnan(obs))
    if data.get("z_o") is not None:
        x = s[-1] - m
        v = list(np.asarray(data["z_o"], dtype=float) - m - psi * x)
        if arm == "S5":
            zs = data.get("zS_o")
            v.append(np.nan if zs is None else float(zs) - m[1] - p["delta_S"] - p["psi_S"] * x[1])
        v = np.array(v)
        total += _mvt(v, np.zeros(k), V, nu, ~np.isnan(v))
    return total


def loglik_b1(theta, data):
    """B1's two weighted factors (PolicyEngine/uk-triple-lock at 87bb389, src/triple_lock/b1_bayes.py, _model)."""
    p = _row("B1", theta)
    Phi, m, nu = _common(p)
    SF = _scale(np.exp(p["log_sigma_c"]), np.exp(p["log_sigma_e"]), np.tanh(p["z_rho"]))
    SO = _scale(np.exp(p["log_sigma_c"] + p["log_kappa_c"]), np.exp(p["log_sigma_e"] + p["log_kappa_e"]),
                np.tanh(p["z_rho"] + p["zeta"]))
    total = 0.0
    for a, al, w in zip(data["a"], data["a_lag"], data["w_f"]):
        if w:
            total += w * float(stats.multivariate_t(loc=np.zeros(2), shape=SF, df=nu).logpdf(a - Phi @ al))
    for s, sl, w in zip(data["s"], data["s_lag"], data["w_o"]):
        if w:
            total += w * float(stats.multivariate_t(loc=np.zeros(2), shape=SO, df=nu).logpdf((s - m) - Phi @ (sl - m)))
    return total


def loglik(arm, theta, data):
    if arm == "A0":
        return loglik_a0(theta, data)
    if arm in ("A0M", "S5"):
        return loglik_bridge(arm, theta, data)
    return loglik_b1(theta, data)


# ── Priors on their stated scales, plus log-Jacobians ────────────────────────


def logprior(arm, theta):
    p = _row(arm, theta)
    n = stats.norm.logpdf
    phi = [p["phi_cc"], p["phi_ce"], p["phi_ec"], p["phi_ee"]]
    out = sum(n(x, mu, sd) for x, mu, sd in zip(phi, (0.5, 0.1, 0.2, 0.5), (0.25, 0.2, 0.2, 0.25)))
    out += n(p["m_c"], 2.0, 0.5) + n(p["m_e"], 4.0, 1.0)
    nu_m2 = np.exp(p["log_nu_m2"])
    out += stats.gamma.logpdf(nu_m2, a=2.0, scale=10.0) + p["log_nu_m2"]
    if arm == "B1":
        out += n(p["log_sigma_c"], np.log(1.5), 0.5) + n(p["log_sigma_e"], np.log(1.5), 0.5)
        out += n(p["z_rho"], 0.4, 0.5) + n(p["zeta"], 0.0, 0.5)
        out += n(p["log_kappa_c"], 0.0, 0.5) + n(p["log_kappa_e"], 0.0, 0.5)
        return float(out)
    for name in ("log_sigma_c", "log_sigma_e"):
        out += stats.lognorm.logpdf(np.exp(p[name]), s=1.0, scale=1.5) + p[name]
    out += n(p["z_rho"], 0.0, 0.5)
    if arm in ("A0M", "S5"):
        out += n(p["psi_c"], 0.7, 0.2) + n(p["psi_e"], 0.7, 0.2) + n(p["g_c"], 0.5, 0.3) + n(p["g_e"], 0.5, 0.3)
        for name in ("log_sigma_vc", "log_sigma_ve"):
            out += stats.lognorm.logpdf(np.exp(p[name]), s=1.0, scale=1.0) + p[name]
        out += n(p["z_rho_v"], 0.0, 0.5)
    if arm == "S5":
        out += n(p["delta_S"], 0.0, 1.5) + n(p["psi_S"], 0.5, 0.3) + n(p["g_S"], 0.5, 0.3)
        out += stats.lognorm.logpdf(np.exp(p["log_sigma_vS"]), s=1.0, scale=1.0) + p["log_sigma_vS"]
    return float(out)


# ── Gates ────────────────────────────────────────────────────────────────────


def _compare(lib_values, ref_values):
    a, b = np.asarray(lib_values, dtype=float), np.asarray(ref_values, dtype=float)
    err = np.abs(a - b)
    allowed = np.maximum(TOL_ABS, TOL_REL * np.abs(b))
    bad = ~(err <= allowed)
    i = int(np.argmax(err / allowed))
    return {"passed": bool(not bad.any()), "n": int(len(a)), "failures": int(bad.sum()),
            "worst": {"draw": i, "library": float(a[i]), "reference": float(b[i]), "abs_error": float(err[i])},
            "tolerance": f"|a - b| <= max({TOL_ABS}, {TOL_REL} |b|)"}


def _draws(lib, arm, gate, data_set, n=100):
    rng = np.random.default_rng(np.random.SeedSequence([20261207, gate, data_set]))
    return lib["params"].prior_draw(arm, rng, n)


def gate1(lib, data, data_set):
    th = _draws(lib, "A0", 1, data_set)
    return {"gate": 1, "data_set": data_set, **_compare(lib["likelihood"].loglik("A0", th, data),
                                                       [loglik_a0(t, data) for t in th])}


def gate3(lib, data, data_set):
    """A0M against scipy on the joint, three cases: the data set as given (3-component years to 2001,
    4-component from 2002, and the z(o) term); every earnings reading removed, z(o)'s included
    (3-component throughout, a one-component z(o) term); and the data set as given without z(o)."""
    th = _draws(lib, "A0M", 3, data_set)
    out = {"gate": 3, "data_set": data_set, "cases": {}}
    variants = {"as_given": data,
                "earnings_readings_removed": {**data, "z": np.column_stack([data["z"][:, 0], np.full(len(data["z"]), np.nan)]),
                                              "z_o": None if data.get("z_o") is None else np.array([data["z_o"][0], np.nan])},
                "no_z_o": {**data, "z_o": None}}
    for name, d in variants.items():
        out["cases"][name] = _compare(lib["likelihood"].loglik("A0M", th, d), [loglik_bridge("A0M", t, d) for t in th])
    out["passed"] = all(c["passed"] for c in out["cases"].values())
    out["tolerance"] = f"|a - b| <= max({TOL_ABS}, {TOL_REL} |b|)"
    return out


def gate4(lib, data, data_s5, b1_data, data_set):
    """Each arm's log posterior on the sampled scale against scipy's prior log densities on the stated
    scales, the log-Jacobians and the reference likelihood. One stream serves the arms in the order A0,
    A0M, S5, B1. `data_s5` is the data set with S5's survey readings; `b1_data` is A1' at the origin."""
    rng = np.random.default_rng(np.random.SeedSequence([20261207, 4, data_set]))
    cases = {"A0": [("data", data)], "A0M": [("data", data)],
             "S5": [("data_with_survey", data_s5)],
             "B1": [("a1prime_as_published", b1_data)]}
    out = {"gate": 4, "data_set": data_set, "arms": {}}
    for arm in ("A0", "A0M", "S5", "B1"):
        th = lib["params"].prior_draw(arm, rng, 100)
        for name, d in cases[arm]:
            ref = [logprior(arm, t) + loglik(arm, t, d) for t in th]
            out["arms"][f"{arm}/{name}"] = _compare(lib["posterior"].logpost(arm, th, d), ref)
    out["passed"] = all(c["passed"] for c in out["arms"].values())
    out["tolerance"] = f"|a - b| <= max({TOL_ABS}, {TOL_REL} |b|)"
    return out
