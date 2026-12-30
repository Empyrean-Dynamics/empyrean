"""An orbit's ``orbit_id`` and ``object_id`` come back from every call that returns it.

``test_id_propagation.py`` covers propagation, ephemerides, impact, B-planes and
the orbit files; ``test_transform_ids_and_origins.py`` the transforms. This file
covers the rest: the visibility survey, a refined orbit and a seeded fit. Each
returns the ids that went in, and none invents an id the input did not have.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from empyrean import (
    CartesianCoordinates,
    CartesianOrbits,
    Epochs,
    ObservatoryConfig,
    Origin,
    PlanningConfig,
    compute_visibility,
    determine,
    read_ades,
    refine,
)

_ARC = Path(__file__).parent / "fixtures" / "99942_apophis_multiapp.psv"

# Apophis and Bennu at MJD 61000 TDB, heliocentric ecliptic J2000 (au, au/day).
_STATES = [
    (
        -7.85264914906904643e-02,
        -8.19748051902064567e-01,
        4.18939515323390882e-02,
        1.98751024968884596e-02,
        1.32208844536140196e-03,
        3.99496044422352188e-04,
    ),
    (-1.06185, 0.36085, 0.04553, -0.00578, -0.01413, -0.00103),
]


def _orbits(orbit_ids: list[str], object_ids: list[str | None]) -> CartesianOrbits:
    n = len(orbit_ids)
    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[61000.0] * n, scale="tdb"),
        x=[s[0] for s in _STATES[:n]],
        y=[s[1] for s in _STATES[:n]],
        z=[s[2] for s in _STATES[:n]],
        vx=[s[3] for s in _STATES[:n]],
        vy=[s[4] for s in _STATES[:n]],
        vz=[s[5] for s in _STATES[:n]],
        frame="ecliptic_j2000",
        origin=[str(Origin.SUN)] * n,
    )
    return CartesianOrbits.from_kwargs(orbit_id=orbit_ids, object_id=object_ids, coordinates=coords)


def test_visibility_rows_carry_the_orbit_id_of_the_orbit_they_survey() -> None:
    cfg = PlanningConfig(
        observatories=[
            ObservatoryConfig(
                obs_code="500",
                sigma_arcsec=(0.2, 0.2),
                max_apparent_mag=30.0,
                min_elongation_deg=10.0,
            )
        ]
    )
    result = compute_visibility(
        _orbits(["VIS_A", "VIS_B"], ["a", "b"]),
        Epochs.from_mjd(61000.0, scale="tdb"),
        Epochs.from_mjd(61002.0, scale="tdb"),
        0.5,
        cfg,
    )
    ids = result.points.orbit_id.to_pylist()
    assert set(ids) == {"VIS_A", "VIS_B"}, ids
    assert ids.count("VIS_A") == ids.count("VIS_B") > 0


def test_visibility_names_unnamed_orbits_by_their_row() -> None:
    cfg = PlanningConfig(
        observatories=[
            ObservatoryConfig(
                obs_code="500",
                sigma_arcsec=(0.2, 0.2),
                max_apparent_mag=30.0,
                min_elongation_deg=10.0,
            )
        ]
    )
    result = compute_visibility(
        _orbits(["", "NAMED"], ["a", "b"]),
        Epochs.from_mjd(61000.0, scale="tdb"),
        Epochs.from_mjd(61002.0, scale="tdb"),
        0.5,
        cfg,
    )
    assert set(result.points.orbit_id.to_pylist()) == {"orbit_0", "NAMED"}


@pytest.fixture(scope="module")
def arc():
    if not _ARC.exists():
        pytest.fail(f"missing fixture: {_ARC}", pytrace=False)
    optical, _radar = read_ades(_ARC)
    return optical[:120]


@pytest.fixture(scope="module")
def fitted(arc):
    fit = determine(arc).single()
    assert fit.converged
    return fit.orbit


def _seed(fitted, orbit_id: str, object_id: str | None) -> CartesianOrbits:
    return CartesianOrbits.from_kwargs(
        orbit_id=[orbit_id],
        object_id=[object_id],
        coordinates=fitted.coordinates,
        covariance=fitted.covariance,
    )


def test_a_refined_orbit_keeps_the_ids_of_the_orbit_it_refines(arc, fitted) -> None:
    out = refine(_seed(fitted, "PRIOR-1", "99942 Apophis"), arc).orbit
    assert out.orbit_id.to_pylist() == ["PRIOR-1"]
    assert out.object_id.to_pylist() == ["99942 Apophis"]


def test_a_refined_orbit_does_not_invent_an_object_id(arc, fitted) -> None:
    out = refine(_seed(fitted, "PRIOR-2", None), arc).orbit
    assert out.orbit_id.to_pylist() == ["PRIOR-2"]
    assert out.object_id.to_pylist() == [None]


def test_a_seeded_fit_keeps_its_seeds_orbit_id_and_is_named_by_its_key(arc, fitted) -> None:
    key = str(fitted.object_id[0].as_py())
    seeded = determine(arc, initial_orbits={key: _seed(fitted, "SEED-1", "seed object")}).single()
    assert seeded.orbit.orbit_id.to_pylist() == ["SEED-1"]
    assert seeded.orbit.object_id.to_pylist() == [key]


def test_a_seeded_fit_names_what_its_seed_does_not(arc, fitted) -> None:
    """A seed with no ids is delivered under the key it was supplied under."""
    key = str(fitted.object_id[0].as_py())
    seeded = determine(arc, initial_orbits={key: _seed(fitted, "", None)}).single()
    assert seeded.orbit.orbit_id.to_pylist() == [key]
    assert seeded.orbit.object_id.to_pylist() == [key]


def test_a_fit_without_a_seed_is_named_by_its_observations(fitted) -> None:
    assert fitted.orbit_id.to_pylist() == fitted.object_id.to_pylist() == ["99942"]
