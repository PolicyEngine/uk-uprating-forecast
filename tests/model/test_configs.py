"""Enabled refits and shifts (REGISTRATION.md, Models and Sensitivities)."""

from collections import Counter
from math import log
from types import SimpleNamespace

import numpy as np

import uprating_model
from uprating_model import configs, inputs, seeds


def test_fit_plan_and_roots():
    """Count origins and check roots without drawing (REGISTRATION.md, Software and seeds)."""
    primary = ("A0", "A0M", "A1prime", "S5")
    arms = {
        **{f"k{k}": primary for k in range(5)},
        "a1": ("A1",),
        **{f"k0-s{s:02}": ("A0", "A0M") for s in (1, 2, 3)},
        **{f"k0-s{s:02}": primary for s in (4, 5, 7, 8, 9, 14, 23)},
        "k0-s06": ("A0", "A0M", "S5"),
        "k0-s16": ("A0M", "S5"),
        "k0-s24": ("A0M",),
    }
    jobs = [(row, o) for row in configs.fits() for o in row.origins]
    assert Counter((row.cfg, row.arm) for row, o in jobs if o != 2026) == {
        (cfg, arm): 13 for cfg, names in arms.items() for arm in names
    }
    assert {(row.cfg, row.arm) for row, o in jobs if o == 2026} == {
        ("fwd", "A0"), ("k0-s14", "A0"), ("k0-s14", "A0M"),
    }
    roots = []
    for row, origin in jobs:
        assert row.forward == (origin == 2026)
        assert row.origins == ((2026,) if row.forward else tuple(range(2010, 2023)))
        k = int(row.cfg[1]) if row.cfg.startswith("k") else 0
        s = int(row.cfg[-2:]) if "-s" in row.cfg else None
        assert (row.k, row.s) == (k, s)
        assert row.seed(origin) == seeds.arm_fit(origin, row.arm, k, s)
        roots.append(tuple(row.seed(origin)))
    assert len(roots) == len(set(roots)) == 796
    assert set(roots) <= set(map(tuple, seeds.all_registered()))
    assert set(configs.NOT_TESTED) == {"17"}
    assert "June 2010" in configs.NOT_TESTED["17"]


def test_prior_and_model_choices():
    """Match prior overrides on each model's own scale (REGISTRATION.md, Sensitivities)."""
    ordinary = {
        4: {"sigma_median": 0.75}, 5: {"sigma_median": 3.0}, 6: {"z_rho_mu": 0.4},
        7: {"m_e_sd": 1.5}, 8: {"m_e_mu": 3.5}, 9: {"m_e_mu": 4.5},
    }
    b1 = {
        4: {"log_sigma_mu": log(0.75)}, 5: {"log_sigma_mu": log(3.0)},
        7: {"m_sd": (0.5, 1.5)}, 8: {"m_mu": (2, 3.5)}, 9: {"m_mu": (2, 4.5)},
    }
    for row in configs.fits():
        shared = row.arm in ("A1", "A1prime")
        assert row.model == ("B1" if shared else row.arm)
        assert row.priors == (b1 if shared else ordinary).get(row.s)
        assert row.nu_fixed == (30 if row.s == 23 else None)


def test_data_routing(monkeypatch):
    """Check each vintage, start and survey with fake loaders (REGISTRATION.md, Data)."""
    def arm(origin, vintage, start=1993, forward=False, with_survey=False):
        return origin, vintage, start, forward, with_survey

    def latest(*, origin):
        return "latest", origin

    def efo(origin, vintage, *, with_survey):
        return "publication", origin, vintage, with_survey

    monkeypatch.setattr(inputs, "arm_data", arm)
    monkeypatch.setattr(inputs, "a1prime_data", lambda o, v: ("prime", o, v))
    monkeypatch.setattr(inputs, "b1_data_latest", latest)
    monkeypatch.setattr(uprating_model, "efo_readings", SimpleNamespace(arm_data=efo), raising=False)
    for row in configs.fits():
        origin = row.origins[-1]
        vintage = "latest" if row.s == 14 or row.arm == "A1" else "as_published"
        assert row.vintage == vintage
        if row.s == 16:
            for o in row.origins:
                assert configs.data(row, o) == ("publication", o, vintage, row.arm == "S5")
            continue
        if row.s == 24:
            continue  # Checked with array inputs below.
        result = configs.data(row, origin)
        if row.arm == "A1":
            assert row.start == 1989 and result == ("latest", origin)
        elif row.arm == "A1prime":
            assert row.start == 1989 and result == ("prime", origin, vintage)
        else:
            start = {1: 1989, 2: 1997, 3: 2001}.get(row.s, 1993)
            assert row.start == start
            assert result == (origin, vintage, start, origin == 2026, row.arm == "S5")


def test_deferred_reading_transform_only(monkeypatch):
    """Drop only the earnings readings, including the origin (REGISTRATION.md, Sensitivities)."""
    raw = {"s": np.ones((4, 2)), "z": np.arange(6.0).reshape(3, 2),
           "z_o": np.array([1.5, 2.0]), "start": 1993}

    def arm(origin, vintage):
        assert (origin, vintage) == (2010, "as_published")
        return raw

    monkeypatch.setattr(inputs, "arm_data", arm)
    fit, = (row for row in configs.fits() if row.s == 24)
    result = configs.data(fit, 2010)
    assert result.keys() == raw.keys()
    assert result["s"] is raw["s"] and result["start"] == raw["start"]
    for key in ("z", "z_o"):
        np.testing.assert_array_equal(result[key][..., 0], raw[key][..., 0])
        assert np.isnan(result[key][..., 1]).all()
        assert np.isfinite(raw[key]).all()


def test_combination_plan():
    """Check both treatments, every output key and its source (REGISTRATION.md, Sensitivities)."""
    rows = configs.combinations()
    actual = {
        (r.cfg, r.treatment, r.arm): (r.base, r.base_cfg, r.source, r.kind, r.b_mu,
                                     r.independent, r.variant)
        for r in rows
    }
    assert len(rows) == len(actual) == 358
    expected = {}
    for fit in configs.fits():
        if fit.arm not in ("A0", "A0M") or fit.forward:
            continue
        name = {"A0": "A2", "A0M": "A2M"}[fit.arm]
        for treatment in ("measured", "suspended"):
            for suffix, kind in (("", "draw"), ("_beta1", "one"), ("_betamean", "mean")):
                expected[fit.cfg, treatment, name + suffix] = (
                    fit.arm, fit.cfg, "OBR", kind, 0.5, False, None)
            if fit.arm == "A0M":
                for signal in ("S2", "S3", "S4"):
                    expected[fit.cfg, treatment, signal] = (
                        "A0M", fit.cfg, signal, "draw", 0.5, False, None)
            if fit.cfg == "k0":
                arms = (name, "S2", "S3", "S4") if fit.arm == "A0M" else (name,)
                for arm in arms:
                    for s in (10, 11, 12, 13):
                        expected[f"k0-s{s}", treatment, arm] = (
                            fit.arm, "k0", "OBR" if arm == name else arm,
                            "truncated" if s == 12 else "draw",
                            {10: 0, 11: 1}.get(s, 0.5), s == 13, None)
                if fit.arm == "A0M":
                    for s, variant in ((18, "wedge_2011"), (19, "eight_month"), (20, "september")):
                        expected[f"k0-s{s}", treatment, "S3"] = (
                            "A0M", "k0", "S3", "draw", 0.5, False, variant)
    assert actual == expected
