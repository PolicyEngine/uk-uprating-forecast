"""Stream coverage and collisions (REGISTRATION.md, Software and seeds)."""

from collections import Counter

import pytest

from uprating_model import seeds


def test_seed_families():
    """Verify each integer order and arm code (REGISTRATION.md, Software and seeds)."""
    for i, arm in enumerate(("A0", "A0M", "A1", "A1′", "S5")):
        assert seeds.arm_fit(2017, arm, 3) == seeds.arm_fit(2017, i, 3) == [20261201, 2017, i, 3]
    assert seeds.arm_fit(2026, "A0M") == [20261201, 2026, 1, 0]
    assert seeds.arm_fit(2010, "A0", 4, 2) == [20261201, 2010, 0, 4, 2]
    assert seeds.validation_fit(2) == [20261201, 9, 2, 0, 0]
    assert seeds.validation_fit(3, 2013, 1) == [20261201, 9, 3, 2013, 1]
    assert seeds.sbc("A0M", 2022, 199, 1) == [20261204, 1, 2022, 199, 1]
    assert seeds.forecast_paths(2022, 4) == [20261205, 2022, 4]
    assert seeds.power(8, 499) == [20261202, 8, 499]
    assert seeds.lambda_search(4, 999) == [20261203, 4, 999]
    assert seeds.encompassing_bootstrap() == [20261206]
    assert seeds.unit_gate(2, 2010) == [20261207, 2, 2010]
    assert seeds.numpyro(2021) == [20261208 + 2021]
    assert seeds.permutation(9) == [20261130, 9]
    assert seeds.block_bootstrap() == [20261129]
    with pytest.raises(ValueError):
        seeds.arm_fit(2014, "B1")  # Must distinguish the two fit arms.
    with pytest.raises(ValueError):
        seeds.arm_fit(2014, 1, 0, 0)


def test_registered_roots():
    """Check coverage including possible retries (REGISTRATION.md, Software and seeds)."""
    roots = seeds.all_registered()
    assert all(isinstance(root, list) and all(type(x) is int for x in root) for root in roots)
    seeds.assert_unique(roots)
    counts = Counter(s[0] for s in roots)
    assert counts[20261204] == 2 * 2 * 200 * 2
    assert counts[20261205] == 13 * 5 + 1
    assert counts[20261202] == 9 * 500
    assert counts[20261203] == 5 * 1000
    assert counts[20261207] == 16 and counts[20261130] == 10
    assert sum(s[:2] == [20261201, 9] for s in roots) == 30
    assert sum(s[0] == 20261201 and len(s) == 4 for s in roots) == 13 * 5 * 5 + 2
    assert set(seeds.SENSITIVITIES) == set(range(1, 27))
    for seed in ([20261201, 2026, 1, 0], [20261201, 2010, 0, 4, 1], [20261201, 2022, 3, 0, 14],
                 [20261201, 2022, 1, 0, 24], [20261201, 9, 3, 2022, 1], [20261205, 2026, 0],
                 [20261204, 0, 2010, 0, 0], [20261207, 8, 2022], [20261208 + 2010],
                 [20261206], [20261129]):
        assert seed in roots
    assert [20261201, 2026, 2, 0] not in roots
    assert [20261201, 2010, 0, 0, 15] not in roots


@pytest.mark.parametrize("other", [[43], [43, 0], [43, 0, 0, 0]])
def test_duplicate_state(other):
    """Padded lists can be distinct with identical states (REGISTRATION.md, Software and seeds)."""
    with pytest.raises(AssertionError, match="collision"):
        seeds.assert_unique([[43], other])
    seeds.assert_unique([[43], [43, 1], [43, 0, 0, 0, 0]])
