"""A sigma-point impact row states the sigma-point method's own probability.

The engine forms an impact probability under the sigma-point moment on the
b-plane; the row used to carry only the linear one. ``ip_sigma_point`` holds it
on a sigma-point row and is null on every other method's row, and ``ip_linear``
stays the linear probability.

The orbit is 2008 TC3 on its last day with a small diagonal covariance of this
test's own; the checks do not depend on its size.
"""

from __future__ import annotations

import empyrean
import numpy as np
from empyrean import CartesianOrbits, Epochs, Origin, UncertaintyMethod
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.coordinates.covariance import CartesianCovariance
from empyrean.impact import compute_impact_probabilities
from empyrean.propagation.config import SigmaPoint

_STATE = [
    0.9703740077176525,
    0.24140202303297825,
    0.00010161047612020427,
    -0.008415158408739472,
    0.01715090747796052,
    -0.0008295684050048718,
]
_END = 54747.0


def _tc3() -> CartesianOrbits:
    cov = np.diag([1e-12, 1e-12, 1e-12, 1e-16, 1e-16, 1e-16])[None, :, :]
    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[54746.0], scale="tdb"),
        x=[_STATE[0]],
        y=[_STATE[1]],
        z=[_STATE[2]],
        vx=[_STATE[3]],
        vy=[_STATE[4]],
        vz=[_STATE[5]],
        frame="ecliptic_j2000",
        origin=[str(Origin.SUN)],
        covariance=CartesianCovariance.from_matrix(cov),
    )
    return CartesianOrbits.from_kwargs(orbit_id=["TC3"], object_id=["2008 TC3"], coordinates=coords)


def _rows(method):
    result = compute_impact_probabilities(
        _tc3(),
        end_epoch=Epochs.from_mjd([_END], scale="tdb"),
        methods=[method],
        body_filter=[Origin.EARTH],
    )
    return result.probabilities.table.to_pylist()


def test_a_sigma_point_row_states_its_own_probability_and_no_other_row_does() -> None:
    empyrean.initialize()
    (sp,) = _rows(SigmaPoint())
    (first,) = _rows(UncertaintyMethod.FIRST_ORDER)
    assert sp["ip_sigma_point"] is not None
    assert 0.0 <= sp["ip_sigma_point"] <= 1.0
    assert sp["ip_linear"] == first["ip_linear"], "ip_linear stays the linear probability"
    assert sp["ip_sigma_point"] != sp["ip_linear"], "the sigma-point probability is its own number"
    assert first["ip_sigma_point"] is None
