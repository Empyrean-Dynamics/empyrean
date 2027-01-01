"""The destruction-probability names on a propagation of a captured orbit, through Python.

Prior E (a bound geocentre ellipse, perigee 120 km above the surface) flown
past several perigees at first order, at sigma point and under ``Auto``. The
rows-past warning carries the best estimate, the bound, the onset, the rows
and the perigees; an ``Auto`` row's climb carries both numbers. The C ABI test
``captured_propagation_parity`` proves each equal to core's value for value,
and the Rust test pins the same numbers.
"""

from __future__ import annotations

import math

import empyrean
import numpy as np
import pytest
from empyrean import Auto, Epochs, PropagationResult, SigmaPoint, UncertaintyMethod
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.coordinates.covariance import CartesianCovariance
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
PINNED: dict[str, list[float]] = {
    "first_order": [
        61000.707701802974,
        0.09920664231127396,
        0.14493860231072753,
        61000.707701802974,
        3.0,
        2.0,
    ],
    "sigma_point": [],
    "not_measured": [61000.707701802974, 1.0],
    "auto_four_days": [0.09920664200872875, 0.18932312383157834],
    "auto": [
        0.09920664231127396,
        0.09920664231127396,
        0.09920664231127396,
        0.09920664231127396,
        0.09920664231127396,
        0.14493860231072753,
    ],
}


def prior_e(k: float = 1.0) -> CartesianOrbits:
    """A bound geocentric ellipse, perigee 120 km above the equatorial radius,
    apogee 100,000 km, its state at apogee at the epoch, isotropic 5 km,
    1 m/s."""
    e = EARTH_AT_CA
    mu = 398_600.441_8
    r_p, r_a = 6378.137 + 120.0, 100_000.0
    a = 0.5 * (r_p + r_a)
    v_a = math.sqrt(mu * (2.0 / r_a - 1.0 / a))
    vel = v_a * S_PER_DAY / KM_PER_AU
    s = [e[0] - r_a / KM_PER_AU, e[1], e[2], e[3], e[4] - vel, e[5]]
    cov = np.zeros((1, 6, 6))
    for i in range(3):
        cov[0, i, i] = (k * 5.0 / KM_PER_AU) ** 2
        cov[0, i + 3, i + 3] = (k * 1e-3 * S_PER_DAY / KM_PER_AU) ** 2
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


def run(method, k: float = 1.0, days=(0.5, 1.0, 2.0, 3.0)) -> PropagationResult:
    empyrean.initialize()
    times = Epochs.from_mjd(np.array([T_CA + d for d in days]), scale="tdb")
    return empyrean.propagate(prior_e(k), times, uncertainty_method=method)


def facts(r: PropagationResult) -> list[float]:
    """The numbers a run states, flat (the list the Rust test pins)."""
    out: list[float] = []
    w = r.warnings
    for i in range(len(w)):
        kind = w.kind[i].as_py()
        if kind == "rows_past_possible_destruction":
            out += [
                w.encounter_epoch_mjd_tdb[i].as_py(),
                w.destruction_probability[i].as_py(),
                w.destruction_probability_upper[i].as_py(),
                w.onset_epoch_mjd_tdb[i].as_py(),
                float(w.n_rows[i].as_py()),
                float(w.n_perigees[i].as_py()),
            ]
        elif kind == "destruction_probability_not_measured":
            out += [w.encounter_epoch_mjd_tdb[i].as_py(), float(w.n_rows[i].as_py())]
    b = r.auto_row_bases
    for i in range(len(b)):
        if b.climb[i].as_py() == "rows_past_possible_destruction":
            out += [
                b.climb_destruction_probability[i].as_py(),
                b.climb_destruction_probability_upper[i].as_py(),
            ]
    return out


def close(a: list[float], b: list[float]) -> None:
    assert len(a) == len(b), f"{a} against {b}"
    for x, y in zip(a, b, strict=True):
        assert abs(x - y) <= 1e-9 * max(abs(y), 1.0), (a, b)


def test_a_captured_orbit_at_first_order_names_its_rows_past():
    r = run(UncertaintyMethod.FIRST_ORDER)
    kinds = r.warnings.kind.to_pylist()
    assert "rows_past_possible_destruction" in kinds, kinds
    for i, kind in enumerate(kinds):
        if kind == "rows_past_possible_destruction":
            assert (
                r.warnings.destruction_probability_upper[i].as_py()
                >= r.warnings.destruction_probability[i].as_py()
            )
            # Inside a capture the onset can come before or after the encounter.
            assert r.warnings.onset_epoch_mjd_tdb[i].as_py() is not None
            assert r.warnings.n_perigees[i].as_py() >= 1
    close(facts(r), PINNED["first_order"])


def test_a_captured_orbit_at_sigma_point_states_what_core_states():
    r = run(SigmaPoint())
    kinds = r.warnings.kind.to_pylist()
    assert "sigma_point_cloud_incomplete" in kinds, kinds
    assert "rows_past_possible_destruction" not in kinds
    close(facts(r), PINNED["sigma_point"])


def test_a_captured_orbit_under_auto_climbs_its_rows():
    r = run(Auto())
    climbs = r.auto_row_bases.climb.to_pylist()
    assert any(
        c in ("rows_past_possible_destruction", "destruction_probability_not_measured")
        for c in climbs
    ), climbs
    for i, c in enumerate(climbs):
        if c == "rows_past_possible_destruction":
            p = r.auto_row_bases.climb_destruction_probability[i].as_py()
            assert r.auto_row_bases.climb_destruction_probability_upper[i].as_py() >= p
        if c == "destruction_probability_not_measured":
            assert r.auto_row_bases.climb_destruction_probability[i].as_py() is None
            assert r.auto_row_bases.climb_destruction_probability_upper[i].as_py() is None
    close(facts(r), PINNED["auto"])


def test_an_explicit_sigma_point_request_names_the_perigee_it_could_not_measure():
    """Prior E at 0.4 of its sigmas, one day on: the warning names the perigee
    and the method and carries no mass (code 48 on C)."""
    r = run(SigmaPoint(), k=0.4, days=(1.0,))
    w = r.warnings
    kinds = w.kind.to_pylist()
    assert kinds.count("destruction_probability_not_measured") == 1, kinds
    assert "rows_past_possible_destruction" not in kinds
    i = kinds.index("destruction_probability_not_measured")
    assert w.orbit_id[i].as_py() == "captured"
    assert w.destruction_probability[i].as_py() is None
    assert w.method[i].as_py() == "sigma_point"
    close(facts(r), PINNED["not_measured"])


def test_auto_four_days_on_climbs_with_the_estimate_below_the_bound():
    r = run(Auto(), days=(4.0,))
    b = r.auto_row_bases
    assert b.climb.to_pylist() == ["rows_past_possible_destruction"]
    assert (
        b.climb_destruction_probability[0].as_py()
        < b.climb_destruction_probability_upper[0].as_py()
    )
    close(facts(r), PINNED["auto_four_days"])
