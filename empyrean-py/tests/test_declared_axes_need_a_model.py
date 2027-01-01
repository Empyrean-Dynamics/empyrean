"""An axis in the covariance needs a force that moves it.

An orbit whose joint declares an A1, A2, A3 or delay axis and states no
non-gravitational model used to be flown with no force at all, while its
covariance claimed one. It is refused, by name, in every call that takes
orbits; the model, zeros if zero is meant, is what ends the refusal.
"""

from __future__ import annotations

import math

import empyrean
import numpy as np
import pytest
from empyrean import (
    CartesianCoordinates,
    CartesianOrbits,
    CovarianceKind,
    Epochs,
    JointFunctional,
    JointProvenance,
    JointQuality,
    PackedJoint,
    PackedJoints,
    propagate,
)
from empyrean.orbits.nongrav import NonGravParams


def _joint_with_axes(bits: int) -> PackedJoint:
    width = 6 + bits.bit_count()
    full = np.diag([1e-14] * 3 + [1e-18] * 3 + [1e-20] * (width - 6))
    tri = [full[i, j] for i in range(width) for j in range(i + 1)]
    return PackedJoint(
        layout_present=bits,
        layout_considered=0,
        layout_marginalized=0,
        width=width,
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


def _with_axes(orbit, bits: int):
    return orbit.set_column("covariance", PackedJoints.from_joints([_joint_with_axes(bits)]))


def _gravity_only() -> CartesianOrbits:
    """A made-up near-circular orbit at 1.6 au, no forces."""
    v = 0.01720209895 / math.sqrt(1.6)
    return CartesianOrbits.from_kwargs(
        orbit_id=["gravity"],
        object_id=["gravity"],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_mjd([60000.0], scale="tdb"),
            x=[1.6],
            y=[0.0],
            z=[0.0],
            vx=[0.0],
            vy=[v * math.cos(0.1)],
            vz=[v * math.sin(0.1)],
            frame="ecliptic_j2000",
            origin=["Sun"],
        ),
    )


_TARGET = Epochs.from_mjd([60300.0], scale="tdb")


@pytest.mark.parametrize(
    ("bits", "named"),
    [(0b111, "A1, A2, A3 axes"), (0b001, "A1 axis"), (0b1000, "DT axis")],
)
def test_declared_axes_without_a_model_are_refused_by_name(bits, named) -> None:
    empyrean.initialize()
    orbit = _with_axes(_gravity_only(), bits)
    with pytest.raises(RuntimeError) as err:
        propagate(orbit, _TARGET)
    message = str(err.value)
    assert named in message, message
    assert "states no non-gravitational model" in message, message
    assert "orbit 0" in message, message
    assert "zeros if zero is meant" in message, message


def test_a_stated_zero_model_is_flown_as_zero_force() -> None:
    empyrean.initialize()
    stated = _with_axes(_gravity_only(), 0b111).set_column(
        "non_grav",
        NonGravParams.from_kwargs(a1=[0.0], a2=[0.0], a3=[0.0], model=["inverse_square"]),
    )
    flown = propagate(stated, _TARGET)
    plain = propagate(_gravity_only(), _TARGET)
    assert flown.status.outcome.to_pylist() == ["delivered"]
    got = np.array([flown.states.coordinates.x[0].as_py(), flown.states.coordinates.y[0].as_py()])
    want = np.array([plain.states.coordinates.x[0].as_py(), plain.states.coordinates.y[0].as_py()])
    assert np.abs(got - want).max() < 1e-12
