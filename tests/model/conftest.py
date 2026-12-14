"""Guard tests that need the pinned sources (REGISTRATION.md, Software and seeds)."""

import os

import pytest

from uprating_model import env


@pytest.fixture(scope="session")
def triple_lock():
    """Verify the import once for dependent tests (REGISTRATION.md, Software and seeds)."""
    if not os.environ.get("UPRATING_TRIPLE_LOCK_SRC"):
        pytest.skip("UPRATING_TRIPLE_LOCK_SRC is unset")
    return env.check_triple_lock()
