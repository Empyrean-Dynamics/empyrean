"""A failed orbit is never read as "no impact risk".

An orbit the engine refuses or cannot fly has no events, so its missing rows
would read as no encounter. ``compute_impact_probabilities`` and
``compute_b_planes`` read every orbit's outcome before any row and raise,
naming every failed orbit by the caller's ``orbit_id``, never the positional
id the batch reached the engine under.

The failed orbit is 7 Iris at MJD 61200 TDB, 61.8 km from SB441's own Iris,
declaring a covariance: under the default ``SubstituteSPK`` policy the engine
refuses it per orbit before anything propagates.
"""

from __future__ import annotations

import empyrean
import numpy as np
import pytest
from empyrean import Epochs, UncertaintyMethod, compute_b_planes, compute_impact_probabilities
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.coordinates.covariance import CartesianCovariance
from empyrean.orbits.orbits import CartesianOrbits

# 7 Iris, ICRF barycentric, MJD 61200.0 TDB.
_IRIS = [
    -2.697910721214458,
    0.05264595002583251,
    -0.2552675151382049,
    -0.001661172111518197,
    -0.0087881941251227,
    -0.00379894945463465,
]


def _orbits(rows: list[tuple[str, float]]) -> CartesianOrbits:
    """Iris' state moved ``dx`` au per row, each with a state covariance."""
    n = len(rows)
    cov = np.zeros((n, 6, 6))
    for i in range(n):
        for k in range(3):
            cov[i, k, k] = 1e-12
            cov[i, k + 3, k + 3] = 1e-16
    return CartesianOrbits.from_kwargs(
        orbit_id=[r[0] for r in rows],
        object_id=[r[0] for r in rows],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_kwargs(mjd=np.full(n, 61200.0), scale="tdb"),
            x=[_IRIS[0] + r[1] for r in rows],
            y=[_IRIS[1]] * n,
            z=[_IRIS[2]] * n,
            vx=[_IRIS[3]] * n,
            vy=[_IRIS[4]] * n,
            vz=[_IRIS[5]] * n,
            frame="icrf",
            origin=["SSB"] * n,
            covariance=CartesianCovariance.from_matrix(cov),
        ),
    )


def _call(entry, orbits: CartesianOrbits):
    empyrean.initialize()
    return entry(
        orbits,
        end_epoch=Epochs.from_mjd(np.array([61230.0]), scale="tdb"),
        methods=[UncertaintyMethod.FIRST_ORDER],
    )


ENTRIES = [compute_impact_probabilities, compute_b_planes]


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda f: f.__name__)
def test_a_failed_orbit_raises_naming_the_callers_id(entry) -> None:
    with pytest.raises(RuntimeError) as info:
        _call(entry, _orbits([("7 Iris", 0.0)]))
    text = str(info.value)
    assert '"7 Iris"' in text, text
    assert "EphemerisOverlapCovarianceUntransportable" in text, text
    assert "orbit_0" not in text, f"no positional id: {text}"
    assert info.value.orbit_index == 0
    assert info.value.orbit_id == "7 Iris"


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda f: f.__name__)
def test_a_batch_of_a_good_and_a_failed_orbit_names_only_the_failed_one(entry) -> None:
    with pytest.raises(RuntimeError) as info:
        _call(entry, _orbits([("near Iris", 0.05), ("7 Iris", 0.0)]))
    text = str(info.value)
    assert "did not deliver 1 of 2 orbits" in text, text
    assert '"7 Iris"' in text, text
    assert "near Iris" not in text, text
    assert "orbit_1" not in text, f"no positional id: {text}"
    assert info.value.orbit_index == 1
    assert info.value.orbit_id == "7 Iris"


def test_a_good_orbit_with_no_encounter_returns_no_row() -> None:
    good = _orbits([("near Iris", 0.05)])
    assert len(_call(compute_impact_probabilities, good).probabilities) == 0
    assert len(_call(compute_b_planes, good).b_planes) == 0
