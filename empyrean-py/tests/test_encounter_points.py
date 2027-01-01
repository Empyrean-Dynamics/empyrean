"""The dense points of an encounter.

``EventConfig.dense_output`` makes the engine keep the states it integrated
through every close approach; ``result.encounters`` returns them, one row per
point: orbit id, object id, body, encounter index, the state with its frame
and origin, the covariance when the orbit has one, and the distance to the
body in km. Empty unless dense output is asked for.
"""

from __future__ import annotations

import math

import empyrean
import numpy as np
import pytest
from empyrean import (
    CartesianOrbits,
    Epochs,
    EventConfig,
    Origin,
    PropagationConfig,
    propagate,
)
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.coordinates.covariance import CartesianCovariance

_KM_PER_AU = 149_597_870.7


def _apophis(with_covariance: bool) -> CartesianOrbits:
    covariance = {}
    if with_covariance:
        matrix = np.zeros((1, 6, 6))
        for k, variance in enumerate([1e-10] * 3 + [1e-16] * 3):
            matrix[0, k, k] = variance
        covariance["covariance"] = CartesianCovariance.from_matrix(matrix)
    return CartesianOrbits.from_kwargs(
        orbit_id=["apophis"],
        object_id=["99942"],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_mjd([61000.0], scale="tdb"),
            x=[-0.07852649149069046],
            y=[-0.8197480519020646],
            z=[0.04189395153233909],
            vx=[0.01987510249688846],
            vy=[0.001322088445361402],
            vz=[0.0003994960444223522],
            frame="eclipticj2000",
            origin=[str(Origin.SUN)],
            **covariance,
        ),
    )


def _flown(dense: bool, origin: str, with_covariance: bool = True):
    config = PropagationConfig(
        events=EventConfig(
            dense_output=dense, dense_output_cadence_days=1.0 / 24.0, dense_origin=origin
        )
    )
    empyrean.initialize()
    return propagate(
        _apophis(with_covariance), Epochs.from_mjd([62300.0], scale="tdb"), config=config
    )


def test_no_dense_output_is_no_encounter_points() -> None:
    assert len(_flown(False, "bodycentric").encounters) == 0


def test_every_dense_point_is_a_row_with_its_state_and_distance() -> None:
    points = _flown(True, "bodycentric").encounters
    assert len(points) > 0
    assert set(points.orbit_id.to_pylist()) == {"apophis"}
    assert set(points.object_id.to_pylist()) == {"99942"}
    assert "Earth" in set(points.body.to_pylist())
    coords = points.coordinates
    assert coords.frame == "eclipticj2000"
    # A bodycentric point is about its own body, and its distance is the
    # length of its own position vector.
    assert coords.origin.to_pylist() == points.body.to_pylist()
    position = np.column_stack([coords.x, coords.y, coords.z])
    expected = np.linalg.norm(position, axis=1) * _KM_PER_AU
    np.testing.assert_allclose(
        points.distance_km.to_numpy(zero_copy_only=False), expected, rtol=1e-9
    )
    # The state carries the orbit's covariance, a real variance on each axis.
    sigma = np.sqrt(np.diagonal(np.asarray(coords.covariance.to_matrix()), axis1=1, axis2=2))
    assert np.all(np.isfinite(sigma)) and np.all(sigma > 0)


def test_the_closest_earth_point_is_the_2029_approach() -> None:
    points = _flown(True, "bodycentric").encounters
    earth = [
        d
        for b, d in zip(points.body.to_pylist(), points.distance_km.to_pylist(), strict=True)
        if b == "Earth"
    ]
    assert 3.7e4 < min(earth) < 3.9e4, min(earth)


def test_encounter_index_groups_points_in_time_order() -> None:
    points = _flown(True, "bodycentric").encounters
    index = points.encounter.to_pylist()
    mjd = points.coordinates.epochs.mjd_tdb()
    assert index == sorted(index) and len(set(index)) >= 2
    for k in set(index):
        rows = [i for i, v in enumerate(index) if v == k]
        assert list(mjd[rows]) == sorted(mjd[rows])


def test_a_barycentric_point_has_the_same_distance_as_a_bodycentric_one() -> None:
    body = _flown(True, "bodycentric", with_covariance=False).encounters
    bary = _flown(True, "barycentric", with_covariance=False).encounters
    assert len(body) == len(bary) > 0
    assert set(bary.coordinates.origin.to_pylist()) == {"SSB"}
    np.testing.assert_allclose(
        bary.distance_km.to_numpy(zero_copy_only=False),
        body.distance_km.to_numpy(zero_copy_only=False),
        rtol=1e-6,
    )
    # An orbit that declared no covariance has none on its points: null, not zero.
    assert all(math.isnan(v) for v in np.asarray(bary.coordinates.covariance.to_matrix()).ravel())


def test_the_points_are_written_with_the_result(tmp_path) -> None:
    result = _flown(True, "bodycentric")
    result.to_dir(str(tmp_path))
    assert (tmp_path / "encounters.parquet").exists()
    back = type(result).from_dir(str(tmp_path))
    assert len(back.encounters) == len(result.encounters)
    assert back.encounters.distance_km.to_pylist() == result.encounters.distance_km.to_pylist()


@pytest.mark.parametrize("dense", [False])
def test_a_result_with_no_dense_output_writes_an_empty_table(tmp_path, dense: bool) -> None:
    result = _flown(dense, "bodycentric")
    result.to_dir(str(tmp_path))
    assert (tmp_path / "encounters.parquet").exists()
    assert len(type(result).from_dir(str(tmp_path)).encounters) == 0
