"""A fit transported past a real possible destruction (an encounter that may
have destroyed the object), through Python: a captured object (a geocentre
ellipse, perigee 100 km above the surface, apogee 100,000 km) observed six times
over 2.4 hours about its apogee from three stations in turn, fitted state only
at first order and asked for 2.5 days on, past two perigees (one capture, one
encounter). The delivery lists the capture once, named at its first perigee,
with the best estimate below the bound. The C ABI test
``possible_destruction_fit_parity`` proves the record equal to core's to the bit
and the Rust and command-line tests pin the same numbers."""

from __future__ import annotations

import math

import numpy as np
import pytest
from empyrean import Auto, Epochs, OutputEpoch, OutputEpochMode, determine, read_ades
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.coordinates.covariance import CartesianCovariance
from empyrean.od.result import ODConfig
from empyrean.orbits.orbits import CartesianOrbits

pytestmark = pytest.mark.validation

T_CA = 61000.0
KM_PER_AU = 149_597_870.7
S_PER_DAY = 86_400.0
EARTH_AT_CA = [
    0.5119093340356751,
    0.7683264521306622,
    0.3332051931452285,
    -0.014957728442476571,
    0.008175290807707482,
    0.0035438714321431065,
]
# The six observations, read off the truth orbit's own ephemeris.
ARC = (
    "# version=2022\n"
    "permID|mode|stn|obsTime|ra|dec|rmsRA|rmsDec\n"
    "captured|CCD|F51|2025-11-20T22:46:50.817134078Z|175.041846597|-1.322432365|0.3|0.3\n"
    "captured|CCD|G96|2025-11-20T23:15:38.817133801Z|176.335297183|-1.897498394|0.3|0.3\n"
    "captured|CCD|I41|2025-11-20T23:44:26.817133524Z|177.067446486|-1.942468774|0.3|0.3\n"
    "captured|CCD|F51|2025-11-21T00:13:14.817133248Z|176.923426341|-1.288625664|0.3|0.3\n"
    "captured|CCD|G96|2025-11-21T00:42:02.817132343Z|179.074672904|-1.870111263|0.3|0.3\n"
    "captured|CCD|I41|2025-11-21T01:10:50.817132695Z|179.801044610|-1.920810640|0.3|0.3\n"
)
# The first perigee's epoch (MJD TDB), the best estimate and the bound.
PINNED = (61000.707502322206, 0.1186232411208149, 0.1219261150721459)


def _seed() -> CartesianOrbits:
    e = EARTH_AT_CA
    mu = 398_600.441_8
    r_p, r_a = 6378.137 + 100.0, 100_000.0
    a = 0.5 * (r_p + r_a)
    v_a = math.sqrt(mu * (2.0 / r_a - 1.0 / a)) * S_PER_DAY / KM_PER_AU
    s = [e[0] - r_a / KM_PER_AU, e[1], e[2], e[3], e[4] - v_a, e[5]]
    cov = np.zeros((1, 6, 6))
    for i in range(3):
        cov[0, i, i] = (1000.0 / KM_PER_AU) ** 2
        cov[0, i + 3, i + 3] = (1.0e-3 * S_PER_DAY / KM_PER_AU) ** 2
    return CartesianOrbits.from_kwargs(
        orbit_id=["captured"],
        object_id=["captured"],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_kwargs(mjd=np.array([T_CA]), scale="tdb"),
            x=[s[0]],
            y=[s[1]],
            z=[s[2]],
            vx=[s[3]],
            vy=[s[4]],
            vz=[s[5]],
            frame="icrf",
            origin=["SSB"],
            covariance=CartesianCovariance.from_matrix(cov),
        ),
    )


def test_a_fit_past_a_captured_objects_perigees_states_both_probabilities():
    optical, _radar = read_ades(ARC)
    cfg = ODConfig(
        solve_for="state_only",
        output_epoch=OutputEpoch(
            mode=OutputEpochMode.EXPLICIT,
            epoch=Epochs.from_mjd(np.array([T_CA + 2.5]), scale="tdb"),
        ),
    )
    fit = determine(optical, {"captured": _seed()}, config=cfg).single()
    assert fit.delivery.transported
    assert len(fit.delivery.possible_destructions) == 1, fit.delivery.possible_destructions
    destruction = fit.delivery.possible_destructions[0]
    assert destruction.body == "Earth"
    assert (
        destruction.destruction_probability > 0.0176
        and destruction.destruction_probability < destruction.destruction_probability_upper
    )
    for got, want in zip(
        (
            destruction.encounter_epoch_mjd_tdb,
            destruction.destruction_probability,
            destruction.destruction_probability_upper,
        ),
        PINNED,
        strict=True,
    ):
        assert abs(got - want) <= 1e-9 * max(abs(want), 1.0), (got, want)


def test_an_auto_fit_past_a_capture_climbs_with_the_estimate_below_the_bound():
    optical, _radar = read_ades(ARC)
    cfg = ODConfig(
        solve_for="state_only",
        uncertainty_method=Auto(),
        output_epoch=OutputEpoch(
            mode=OutputEpochMode.EXPLICIT,
            epoch=Epochs.from_mjd(np.array([T_CA + 2.5]), scale="tdb"),
        ),
    )
    fit = determine(optical, {"captured": _seed()}, config=cfg).single()
    basis = fit.delivery.auto_basis
    assert basis is not None and basis.climb == "rows_past_possible_destruction"
    assert basis.climb_destruction_probability < basis.climb_destruction_probability_upper
    assert abs(basis.climb_destruction_probability - PINNED[1]) <= 1e-9
    assert abs(basis.climb_destruction_probability_upper - PINNED[2]) <= 1e-9
