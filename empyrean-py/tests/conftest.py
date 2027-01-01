"""Shared fixtures for empyrean tests."""

import empyrean
import pytest


@pytest.fixture(scope="session", autouse=True)
def initialize_empyrean():
    """Initialize empyrean context for the test session.

    Uses EMPYREAN_DATA_DIR or ~/.empyrean/data/ for SPICE kernels. A context
    that cannot be built fails the session: tests never pass on nothing.
    """
    try:
        empyrean.initialize()
    except Exception as e:  # noqa: BLE001
        pytest.fail(f"empyrean initialization failed: {e}", pytrace=False)
