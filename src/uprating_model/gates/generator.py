"""Origin simulations for REGISTRATION.md, Checks before any fit, unit gate 6."""

import numpy as np
from scipy.linalg import block_diag
from scipy.stats import invgamma, kstest, t

from ..generator import _origin_draw


# Fixed parameters on the model scale. Sigma and Sigma_v are t scale matrices.
# S5 adds a survey with m_S = m_e + 0.3 and a synthetic origin reading of 5.25.
_THETA = {
    "Phi": [[0.55, 0.1], [0.2, 0.45]],
    "m": [2.0, 4.0],
    "nu": 8.0,
    "Sigma": [[1.44, 0.36], [0.36, 2.34]],
    "Psi": [0.65, 0.75],
    "G": [0.45, 0.6],
    "Sigma_v": [[1.0, -0.3], [-0.3, 0.73]],
    "m_S": 4.3,
    "psi_S": 0.55,
    "g_S": 0.4,
    "sigma_vS": 0.75,
}
_SURVEY = 5.25
_DRAWS = 100_000
_MIN_P = 0.001


def _reference(arm, data):
    """Evaluate the closed form independently (REGISTRATION.md, Forecast at origin o)."""
    p = {key: np.asarray(value) for key, value in _THETA.items()}
    lag = data["s"][-1] - p["m"]
    surprise = data["z_o"] - (p["m"] + p["Psi"] * lag)
    scale_v = p["Sigma_v"]
    gain = np.diag(p["G"])
    if arm == "S5":
        survey = data["zS_o"] - (p["m_S"] + p["psi_S"] * lag[1])
        surprise = np.append(surprise, survey)
        scale_v = block_diag(scale_v, p["sigma_vS"] ** 2)
        gain = np.column_stack((gain, [0.0, p["g_S"]]))

    k = len(surprise)
    q = float(surprise @ np.linalg.solve(scale_v, surprise))
    loc = p["m"] + p["Phi"] @ lag + gain @ surprise
    df = float(p["nu"] + k)
    scale = (p["nu"] + q) / df * p["Sigma"]
    return k, q, loc, df, scale


def _ks(sample, distribution):
    """Two-sided one-sample test (REGISTRATION.md, Checks before any fit, gate 6)."""
    result = kstest(sample, distribution.cdf)
    return {"statistic": float(result.statistic), "pvalue": float(result.pvalue)}


def gate6(data):
    """Check w(o), CPI and earnings (REGISTRATION.md, Checks before any fit, gate 6).

    Pass the data dict for one origin. With S5's survey readings in it, the
    S5 check uses that origin's survey value zS_o; without them it uses the
    fixed synthetic reading 5.25, and the result says which. The origin seeds
    a single stream consumed in arm order A0M, S5, uniforms then independent
    normals per arm. The smallest of the six p-values is reported as worst.
    """
    seed = [20261207, 6, int(data["origin"])]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    params = {key: np.asarray(value)[None] for key, value in _THETA.items()}
    params["L"] = np.linalg.cholesky(params["Sigma"])
    params["Lv"] = np.linalg.cholesky(params["Sigma_v"])
    from_data = data.get("zS_o") is not None
    data = {**data, "zS_o": float(data["zS_o"]) if from_data else _SURVEY}

    arms = {}
    pvalues = []
    for arm in ("A0M", "S5"):
        U = rng.random((1, _DRAWS))
        Z = rng.standard_normal((1, _DRAWS, 2))
        x, w, dev = _origin_draw(arm, params, data, U, Z)
        s = params["m"][0] + x[0] + dev[0]

        k, q, loc, df, scale = _reference(arm, data)
        ig = invgamma(a=df / 2, scale=(_THETA["nu"] + q) / 2)
        tests = {"w": _ks(w[0], ig)}
        for j, name in enumerate(("cpi", "earnings")):
            margin = t(df=df, loc=loc[j], scale=np.sqrt(scale[j, j]))
            tests[name] = _ks(s[:, j], margin)
        pvalues.extend(test["pvalue"] for test in tests.values())
        arms[arm] = {
            "k": k,
            "q": q,
            "df": df,
            "location": loc.tolist(),
            "scale": scale.tolist(),
            "ks": tests,
        }

    return {
        "gate": 6,
        "passed": all(p >= _MIN_P for p in pvalues),
        "tolerance": _MIN_P,
        "worst": min(pvalues),
        "seed": seed,
        "draws_per_arm": _DRAWS,
        "theta": _THETA,
        "zS_o": data["zS_o"],
        "zS_o_source": "data" if from_data else "synthetic",
        "arms": arms,
    }
