"""``transform_orbits`` keeps each orbit's ids; ``origin=None`` keeps each row's origin.

Two promises the transforms make that a one-row, one-origin table cannot test:

* An orbit comes back with the ``orbit_id`` and ``object_id`` it went in with,
  whatever the target representation, frame and origin, and the ids still
  reach the end of the documented pipeline (orbits, ``transform_orbits``,
  ``propagate``). An orbit that went in without an ``orbit_id`` is named by its
  row (``orbit_<row>``), as it always was, and one without an ``object_id``
  stays without one.
* With no target origin, every row keeps the origin it has: a table whose rows
  sit about different origins comes back with each row about its own origin,
  in input order, each equal to the same row transformed alone.

Every state is written out here (au and au/day, ecliptic J2000).
"""

from __future__ import annotations

import empyrean
import numpy as np
import pytest
from empyrean import (
    CartesianCoordinates,
    CartesianOrbits,
    Epochs,
    Frame,
    KeplerianCoordinates,
    KeplerianOrbits,
    Origin,
    transform_coordinates,
    transform_orbits,
)
from empyrean.orbits.joint import (
    CovarianceKind,
    JointFunctional,
    JointProvenance,
    JointQuality,
    PackedJoint,
    PackedJoints,
)

# Three bound heliocentric states: a main-belt asteroid, a near-Earth asteroid
# and a Halley-like orbit.
_STATES = [
    (
        -1.9684606851029676,
        -1.786104343353446,
        0.306300427800626,
        0.0064249754241983,
        -0.0084203238562022,
        -0.0014500264139451,
    ),
    (
        -1.0461003948425,
        0.5002686373274212,
        -0.1113894364571532,
        -0.0086931481467713,
        -0.0148561735141832,
        -0.0029753792142988,
    ),
    (
        -4.670916833986862,
        1.2610208264130025,
        -1.4842492106661132,
        -0.0075694002751035,
        0.0058139566701224,
        -0.0030369543548688,
    ),
]
_EPOCH = 60000.0

# The ids a batch of three carries: both ids; an object id and no orbit id;
# neither.
_ORBIT_IDS = ["2004 MN4#1", "", ""]
_OBJECT_IDS = ["99942", "433", None]
# What each row comes back as: the positional name stands in for an orbit id
# the row never had.
_EXPECTED_ORBIT_IDS = ["2004 MN4#1", "orbit_1", "orbit_2"]

_REPRESENTATIONS = ["cartesian", "keplerian", "cometary", "spherical"]


def _joint(scale: float) -> PackedJoint:
    """A width-6 state joint, diagonal, distinct per row."""
    diag = np.array([1e-12, 1e-12, 1e-12, 1e-16, 1e-16, 1e-16]) * scale
    tri = [diag[i] if i == j else 0.0 for i in range(6) for j in range(i + 1)]
    return PackedJoint(
        layout_present=0,
        layout_considered=0,
        layout_marginalized=0,
        width=6,
        tri=np.asarray(tri, dtype=np.float64),
        kind=CovarianceKind.LINEAR,
        quality=JointQuality.POSITIVE_DEFINITE,
        cov_rank=0,
        cov_null_axes=0,
        cov_min_eig_corr=float("nan"),
        functional=JointFunctional.STATE,
        provenance=JointProvenance.DERIVED,
        asserted_source=None,
    )


def _orbits(origins: list[str] | None = None) -> CartesianOrbits:
    origins = origins or [str(Origin.SUN)] * 3
    states = np.array(_STATES)
    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=np.full(3, _EPOCH), scale="tdb"),
        x=states[:, 0],
        y=states[:, 1],
        z=states[:, 2],
        vx=states[:, 3],
        vy=states[:, 4],
        vz=states[:, 5],
        frame=Frame.ECLIPTICJ2000.value,
        origin=origins,
    )
    return CartesianOrbits.from_kwargs(
        orbit_id=_ORBIT_IDS,
        object_id=_OBJECT_IDS,
        coordinates=coords,
        covariance=PackedJoints.from_joints([_joint(float(k + 1)) for k in range(3)]),
    )


# ── ids ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("representation", _REPRESENTATIONS)
@pytest.mark.parametrize("frame", [Frame.ICRF, Frame.ECLIPTICJ2000])
@pytest.mark.parametrize("origin", [Origin.SUN, Origin.SSB, Origin.EARTH])
def test_transform_orbits_keeps_each_orbits_ids(representation, frame, origin) -> None:
    out = transform_orbits(_orbits(), representation, frame=frame, origin=origin).orbits
    assert out.orbit_id.to_pylist() == _EXPECTED_ORBIT_IDS
    assert out.object_id.to_pylist() == _OBJECT_IDS


def test_transform_orbits_with_no_target_basis_keeps_each_orbits_ids() -> None:
    out = transform_orbits(_orbits(), "keplerian").orbits
    assert out.orbit_id.to_pylist() == _EXPECTED_ORBIT_IDS
    assert out.object_id.to_pylist() == _OBJECT_IDS


def test_the_documented_pipeline_keeps_the_ids_to_the_end() -> None:
    """orbits -> transform_orbits -> propagate: the ids that went in are the
    ids on every propagated state."""
    transformed = transform_orbits(_orbits(), KeplerianOrbits, frame=Frame.ICRF).orbits
    states = empyrean.propagate(
        transformed, Epochs.from_mjd(np.array([_EPOCH + 30.0, _EPOCH + 60.0]), scale="tdb")
    ).states
    pairs = set(zip(states.orbit_id.to_pylist(), states.object_id.to_pylist(), strict=True))
    assert pairs == {
        ("2004 MN4#1", "99942"),
        ("orbit_1", "433"),
        ("orbit_2", None),
    }


# ── origins ──────────────────────────────────────────────────────────

_MIXED = [str(Origin.SUN), str(Origin.EARTH), str(Origin.SSB)]


def test_transform_orbits_with_no_origin_keeps_each_rows_own_origin() -> None:
    orbits = _orbits(_MIXED)
    out = transform_orbits(orbits, "keplerian", frame=Frame.ICRF).orbits
    assert out.coordinates.origin.to_pylist() == _MIXED
    assert out.orbit_id.to_pylist() == _EXPECTED_ORBIT_IDS
    assert out.object_id.to_pylist() == _OBJECT_IDS
    # Each row is what the same row gives on its own: the batch neither takes
    # row 0's origin for every row nor reorders the rows.
    for i in range(3):
        alone = transform_orbits(orbits[i : i + 1], "keplerian", frame=Frame.ICRF).orbits
        for name in ("a", "e", "i", "raan", "ap", "ma"):
            assert (
                getattr(out.coordinates, name)[i].as_py()
                == getattr(alone.coordinates, name)[0].as_py()
            ), f"row {i} {name}"
        np.testing.assert_array_equal(out.covariance.joint(i).tri, alone.covariance.joint(0).tri)


def test_transform_orbits_with_no_origin_and_one_origin_is_unchanged() -> None:
    orbits = _orbits([str(Origin.EARTH)] * 3)
    out = transform_orbits(orbits, "cartesian", frame=Frame.ICRF).orbits
    assert out.coordinates.origin.to_pylist() == [str(Origin.EARTH)] * 3


def test_transform_coordinates_with_no_origin_keeps_each_rows_own_origin() -> None:
    coords = _orbits(_MIXED).coordinates
    out = transform_coordinates(coords, KeplerianCoordinates, frame=Frame.ICRF)
    assert out.coordinates.origin.to_pylist() == _MIXED
    assert len(out.warnings) == 0
    for i in range(3):
        alone = transform_coordinates(
            coords[i : i + 1], KeplerianCoordinates, frame=Frame.ICRF
        ).coordinates
        for name in ("a", "e", "i", "raan", "ap", "ma"):
            assert getattr(out.coordinates, name)[i].as_py() == getattr(alone, name)[0].as_py(), (
                f"row {i} {name}"
            )


def test_an_explicit_origin_moves_every_row() -> None:
    out = transform_coordinates(
        _orbits(_MIXED).coordinates, CartesianCoordinates, origin=Origin.SUN
    ).coordinates
    assert out.origin.to_pylist() == [str(Origin.SUN)] * 3
