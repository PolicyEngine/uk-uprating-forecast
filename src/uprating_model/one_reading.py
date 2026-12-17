"""A0M conditional on CPI alone (REGISTRATION.md, A0M and Sensitivities)."""

import numpy as np

from . import beta, generator


def _cpi(model, p, data):
    """Return the observed surprise and its quadratic form (REGISTRATION.md, A0M)."""
    if model != "A0M":
        raise ValueError("The CPI-only sensitivity requires A0M")
    m = p["m"][:, 0]
    v = data["z_o"][0] - m - p["Psi"][:, 0] * (data["s"][-1, 0] - m)
    return v, v**2 / p["Sigma_v"][:, 0, 0]


def _earnings(p, v):
    """Regress the earnings surprise on the observed CPI surprise (REGISTRATION.md, A0M)."""
    return p["Lv"][:, 1, 0] * (v / p["Lv"][:, 0, 0])


def _scales(p):
    """Separate the innovation explained by CPI from the rest (REGISTRATION.md, A0M)."""
    # Only the first column of Lv is explained by CPI. Absorb the second
    # column into u for every year, including each cell's own origin.
    lv = p["Lv"] if "Lv" in p else np.linalg.cholesky(p["Sigma_v"])
    sigma = p["Sigma"].copy()
    sigma[:, 1, 1] += (p["G"][:, 1] * lv[:, 1, 1]) ** 2
    first = lv[:, :, 0]
    return sigma, first[:, :, None] * first[:, None, :]


def _weights(nu, q, U):
    """Share the same scale transform across both streams (REGISTRATION.md, Forecast draws)."""
    first = generator.w_conditional(nu, q, 1, U[..., 0])
    later = generator.w_from_u(nu, U[..., 1:])
    return np.concatenate((first[..., None], later), axis=-1)


def forecast_weights(model, p, data, U):
    """Condition year o on one reading for (draw, ..., 5) U (REGISTRATION.md, Forecast draws)."""
    _, q = _cpi(model, p, data)
    return _weights(p["nu"], q, U)


def paths(model, p, data, U, Z, f=None):
    """Return antithetic pairs and draw means (REGISTRATION.md, Forecast draws)."""
    v, q = _cpi(model, p, data)
    x, _, _ = generator._origin("A0", p, data)
    x += p["G"] * np.column_stack((v, _earnings(p, v)))
    means = generator._means(p, x, 4)
    w = _weights(p["nu"], q, U)
    innovation = generator._apply(p["L"], Z[:, 0, :2])
    # The unobserved earnings remainder uses its own normal in both mirrors.
    innovation[:, 1] += p["G"][:, 1] * p["Lv"][:, 1, 1] * Z[:, 0, 3]
    dev = np.sqrt(w[:, :1]) * innovation
    pairs = generator._pairs(model, p, means, dev[:, None], w[:, None, 1:], Z[:, None, 1:])
    return pairs[:, :, 0], means


def gaussian_components(
    model, p, data, w, f=None, *, mu_B=None, beta_mean=None, beta_chol=None
):
    """Integrate the missing shock and any combination weights (REGISTRATION.md, Scores)."""
    v, _ = _cpi(model, p, data)
    sigma, explained = _scales(p)
    # Supply the linear bridge with E[v_e | v_c] for its location only.
    # The missing reading's persistence drops out, so centre it at m_e.
    psi = p["Psi"].copy()
    psi[:, 1] = 0
    z = np.broadcast_to(data["z_o"], psi.shape).copy()
    z[:, 1] = p["m"][:, 1] + _earnings(p, v)
    # The frozen recursion starts with Sigma and adds G Sigma_v G only
    # in later years. With this split their sum is the full innovation.
    return generator.gaussian_components(
        model, dict(p, Psi=psi, Sigma=sigma, Sigma_v=explained), dict(data, z_o=z), w,
        f, mu_B=mu_B, beta_mean=beta_mean, beta_chol=beta_chol,
    )


def error_covariance(base, p, cells, z_info):
    """Average shared calendar-year shocks for each variable (REGISTRATION.md, A2 and A2M)."""
    if base != "A0M":
        raise ValueError("The CPI-only sensitivity requires A0M")
    if not len(cells):
        return beta.error_covariance(base, p, cells, z_info)
    sigma, explained = _scales(p)
    # The frozen routine multiplies both scales by (nu + q) / nu. One
    # reading makes the denominator nu - 1. Leave q and var_mu untouched.
    nu = p["nu"][:, None, None]
    factor = nu / (nu - 1)
    adjusted = dict(p, Sigma=sigma * factor, Sigma_v=explained * factor)
    return beta.error_covariance(base, adjusted, cells, z_info)
