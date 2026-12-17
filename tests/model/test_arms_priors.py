"""Synthetic prior and sampler checks (REGISTRATION.md, Fitting and Sensitivities)."""

import json

import numpy as np

from uprating_model import arms, diagnostics, params, posterior, sampler, sbc, seeds


def _data():
    """A synthetic annual history (REGISTRATION.md, Models)."""
    rng = np.random.default_rng(95)
    return sbc.simulate("A0", params.prior_draw("A0", rng, 1)[0], 2010, [2., 4.], rng)


def test_unchanged_default_fit():
    """Replay the original calls, including the short chains' rerun (REGISTRATION.md, Fitting)."""
    data, seed = _data(), [95, 1]
    actual = arms.fit("A0", data, seed, adapt=50, kept=100, thin=2)
    expected = dict(seed=seed, adapt=50, kept=400, thin=2, passed=False, rerun=True)
    for prefix, kept in (("first_", 100), ("", 400)):
        rng, *chains = sampler.fit_streams(seed)
        result = sampler.run(lambda x: posterior.logpost("A0", x, data),
                             params.prior_draw("A0", rng, 4), chains,
                             adapt=50, kept=kept, thin=2)
        expected[prefix + "diagnostics"] = diagnostics.diagnostics(result.draws, params.names("A0"))
        expected[prefix + "accept"] = result.accept.tolist()
    assert actual.pop("draws").tobytes() == result.draws.tobytes()
    assert json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def test_single_attempt_after_rerun(monkeypatch):
    """Keep a failed doubled rerun at its given length (REGISTRATION.md, Monte Carlo check)."""
    attempts = []

    def miss(diag, accept):
        attempts.append(diag)
        return False

    monkeypatch.setattr(diagnostics, "convergence_gate", miss)
    result = arms.fit("A0", _data(), [95, 2], adapt=50, kept=100, thin=2, reruns=False)
    assert attempts == [result["diagnostics"]]
    assert not result["passed"] and not result["rerun"]
    assert "first_diagnostics" not in result and "first_accept" not in result
    assert result["kept"] == 100 and result["draws"].shape == (4, 50, 10)


def test_sensitivity_starts_posterior_and_names(monkeypatch):
    """Fit the same prior that generated each start (REGISTRATION.md, Sensitivities)."""
    seed, data = [95, 2010, 0, 0, 23], _data()
    priors = {"m_e_mu": 4.5, "sigma_median": 0.75}
    rng = sampler.fit_streams(seed)[0]
    expected = params.prior_draw("A0", rng, 4, priors=priors, nu_fixed=30)
    original = sampler.run
    lengths = []

    def check(logpost, starts, chains, **kwargs):
        np.testing.assert_array_equal(starts, expected)
        np.testing.assert_array_equal(logpost(starts), posterior.logpost(
            "A0", expected, data, priors=priors, nu_fixed=30))
        lengths.append(kwargs["kept"])
        return original(logpost, starts, chains, **kwargs)

    def root(origin, arm, k, s):
        assert (origin, arm, k, s) == (2010, "A0", 0, 23)
        return seed

    monkeypatch.setattr(seeds, "arm_fit", root)
    monkeypatch.setattr(sampler, "run", check)
    monkeypatch.setattr(arms, "ADAPT", 50)
    monkeypatch.setattr(arms, "KEPT", 100)
    monkeypatch.setattr(arms, "THIN", 2)
    fit = arms.fit_registered("A0", data, 2010, s=23, priors=priors, nu_fixed=30)
    assert fit["seed"] == seed and lengths == [100, 400]
    for key in ("diagnostics", "first_diagnostics"):
        assert tuple(fit[key]) == params.names("A0", nu_fixed=30)
