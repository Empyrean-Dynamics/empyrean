"""``b_mag_km`` is the impact parameter of the incoming asymptote, not the
closest-approach distance (which 0.11.0 published there: 38,011 km for Apophis
in 2029). The closest-approach distance is the impact row's
``miss_distance_km``; ``b = r_p * sqrt(1 + 2 mu / (r_p v_inf^2))``.
"""

from __future__ import annotations

import empyrean
import numpy as np
from empyrean import CartesianOrbits, Epochs, Origin, UncertaintyMethod
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.coordinates.covariance import CartesianCovariance
from empyrean.impact import compute_b_planes, compute_impact_probabilities

_MU_EARTH_KM3_S2 = 398_600.435_507
_STATE = [
    -0.07852649149069046,
    -0.8197480519020646,
    0.04189395153233909,
    0.01987510249688846,
    0.001322088445361402,
    0.0003994960444223522,
]


def _apophis() -> CartesianOrbits:
    cov = np.diag([1e-10, 1e-10, 1e-10, 1e-16, 1e-16, 1e-16])[None, :, :]
    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[61000.0], scale="tdb"),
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
    return CartesianOrbits.from_kwargs(
        orbit_id=["APOPHIS"], object_id=["99942"], coordinates=coords
    )


def test_b_mag_is_the_impact_parameter_not_the_periapsis_distance() -> None:
    empyrean.initialize()
    end = Epochs.from_mjd([62300.0], scale="tdb")
    kwargs = {
        "end_epoch": end,
        "methods": [UncertaintyMethod.FIRST_ORDER],
        "body_filter": [Origin.EARTH],
    }
    (b,) = compute_b_planes(_apophis(), **kwargs).b_planes.table.to_pylist()
    (i,) = compute_impact_probabilities(_apophis(), **kwargs).probabilities.table.to_pylist()
    r_p = i["miss_distance_km"]
    v = b["v_inf_km_s"]
    want = r_p * np.sqrt(1.0 + 2.0 * _MU_EARTH_KM3_S2 / (r_p * v * v))
    assert abs(b["b_mag_km"] - want) / want < 1e-5
    assert b["b_mag_km"] > 1.2 * r_p, "b_mag_km is not the closest-approach distance"
    assert abs(np.hypot(b["b_dot_t_km"], b["b_dot_r_km"]) - b["b_mag_km"]) < 1e-6 * b["b_mag_km"]
    assert v < 6.5, "v_inf_km_s is the hyperbolic excess speed, not the periapsis speed"
