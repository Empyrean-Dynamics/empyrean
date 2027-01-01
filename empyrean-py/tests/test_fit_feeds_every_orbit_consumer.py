"""A fit's orbit goes into every function that takes an orbit.

The packed joint is the one covariance authority and ``coordinates.covariance``
is a mirror of its leading 6x6 block. Every place Python builds an orbit that
has a joint fills the mirror from it, bit for bit; an orbit with no
covariance keeps an absent one. Tests hardcode nothing: the fixture is the
registered ``weights_arc.psv`` of the C suite.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from empyrean import (
    CartesianOrbits,
    CometaryOrbits,
    CovarianceRepresentation,
    Epochs,
    KeplerianOrbits,
    ODConfig,
    PlannedObservation,
    PlanningConfig,
    Session,
    determine,
    evaluate,
    evaluate_plan,
    read_ades,
    refine,
    transform_orbits,
)
from empyrean.coordinates.coordinates import CartesianCoordinates

FIXTURES = Path(__file__).parent.parent.parent / "empyrean-c" / "tests" / "fixtures"


@pytest.fixture(scope="module")
def optical():
    obs, _radar = read_ades(FIXTURES / "weights_arc.psv")
    return obs


@pytest.fixture(scope="module")
def fit(optical):
    return determine(optical).single()


def _mirror(orbits) -> np.ndarray:
    return np.asarray(orbits.coordinates.covariance.to_matrix())[0]


def _state_block(orbits) -> np.ndarray:
    return np.asarray(orbits.covariance.state_blocks())[0]


def _assert_mirror_is_the_joint(orbits) -> None:
    mirror = _mirror(orbits)
    assert np.isfinite(mirror).all(), "the covariance mirror is not filled"
    assert np.array_equal(mirror, _state_block(orbits)), "mirror differs from the joint block"


def test_the_fit_orbit_and_posterior_carry_the_joints_state_block(fit):
    _assert_mirror_is_the_joint(fit.orbit)
    _assert_mirror_is_the_joint(fit.posterior)


def test_refine_evaluate_and_session_deliver_the_filled_mirror(fit, optical):
    _assert_mirror_is_the_joint(refine(fit.orbit, optical).orbit)
    _assert_mirror_is_the_joint(Session.from_observations(optical).refine().orbit)
    assert evaluate(fit.orbit, optical).summary.num_obs > 0


@pytest.mark.parametrize(
    "representation, cls",
    [
        (CovarianceRepresentation.KEPLERIAN, KeplerianOrbits),
        (CovarianceRepresentation.COMETARY, CometaryOrbits),
    ],
)
def test_a_fit_delivered_in_elements_carries_the_state_block_too(optical, representation, cls):
    out = determine(optical, config=ODConfig(output_representation=representation)).single()
    assert isinstance(out.orbit, cls)
    mirror = np.asarray(out.orbit.coordinates.covariance.to_matrix())[0]
    assert np.isfinite(mirror).all()


def test_orbits_read_from_files_carry_the_filled_mirror(fit, tmp_path):
    from empyrean.io import read_orbits_json, write_orbits_json

    path = tmp_path / "fit.json"
    write_orbits_json(str(path), fit.orbit)
    _assert_mirror_is_the_joint(read_orbits_json(str(path)))


def test_an_orbit_with_no_covariance_keeps_an_absent_one():
    orbit = CartesianOrbits.from_kwargs(
        orbit_id=["bare"],
        object_id=["bare"],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_kwargs(mjd=np.array([61000.0]), scale="tdb"),
            x=[1.6],
            y=[0.1],
            z=[0.02],
            vx=[-0.002],
            vy=[0.011],
            vz=[0.001],
            frame="ecliptic_j2000",
            origin=["Sun"],
        ),
    )
    assert np.isnan(_mirror(orbit)).all()


def test_evaluate_plan_takes_the_fit_orbit_and_the_posterior(fit):
    """The fit is about the Sun: it plans as it is, and equals the orbit
    moved to the barycentre by hand, metric for metric."""
    t0 = float(fit.orbit.coordinates.epochs.mjd_tdb()[0])
    planned = [
        PlannedObservation.optical(Epochs.from_mjd(t0 + 100.0, scale="tdb"), "F51", (0.2, 0.2))
    ]
    for delivered in (fit.orbit, fit.posterior):
        plan = evaluate_plan(delivered, planned, PlanningConfig())
        assert len(plan.candidates) == 1
        barycentric = transform_orbits(delivered, CartesianOrbits, origin="SSB").orbits
        by_hand = evaluate_plan(barycentric, planned, PlanningConfig())
        assert plan.metrics.table.equals(by_hand.metrics.table)
        assert plan.candidates.table.equals(by_hand.candidates.table)


def test_transform_coordinates_covariance_refusal_names_the_python_route():
    from empyrean import PushError, transform_coordinates

    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=np.array([61000.0]), scale="tdb"),
        x=[1.6],
        y=[0.1],
        z=[0.02],
        vx=[-0.002],
        vy=[0.011],
        vz=[0.001],
        frame="ecliptic_j2000",
        origin=["Sun"],
    )
    from empyrean.coordinates.covariance import CartesianCovariance

    with_cov = coords.set_column(
        "covariance", CartesianCovariance.from_matrix(np.eye(6)[None] * 1e-12)
    )
    with pytest.raises(PushError) as err:
        transform_coordinates(with_cov, CartesianCoordinates, origin="SSB")
    text = str(err.value)
    assert "transform_orbits" in text
    assert "empyrean_transform_orbits" not in text and "has_covariance" not in text


@pytest.mark.parametrize(
    "label, elements, epoch",
    [
        ("perihelion before 1960", [0.6, 0.3, 0.2, 1.0, 2.0, 6175.375505037016], 61000.0),
        ("hyperbolic", [1.1, 1.3, 0.4, 1.0, 2.0, 61010.0], 61000.0),
        ("far future", [0.9, 0.5, 0.2, 1.0, 2.0, 1.0e6], 1.0e6 + 50.0),
    ],
)
def test_cometary_delivery_is_in_tdb_whatever_the_dates(fit, label, elements, epoch):
    """UTC does not exist before 1960, so the table is delivered in TDB; no
    date, hyperbolic or far-future, goes through a scale conversion."""
    from empyrean.od.determine import _deliver_in_representation

    result = {
        "orbit_representation": "cometary",
        "orbit_elements": elements,
        "orbit_epoch": epoch,
    }
    out = _deliver_in_representation(fit.orbit, result)
    assert isinstance(out, CometaryOrbits), label
    assert out.coordinates.epochs.scale == "tdb"
    assert float(out.coordinates.epochs.mjd_tdb()[0]) == pytest.approx(epoch)
    assert float(out.coordinates.perihelion_epochs.mjd_tdb()[0]) == pytest.approx(elements[5])
    assert np.array_equal(_mirror(out), _state_block(out))


def test_an_explicit_solve_for_is_refused_by_name():
    from empyrean import SolveForParams

    with pytest.raises(ValueError) as err:
        determine_config = ODConfig(solve_for=SolveForParams.EXPLICIT)
        determine_config._to_wire_dict()
    text = str(err.value)
    assert "EXPLICIT" in text and "solve_for_flags" in text and "solve_for_used" in text


def test_a_zero_iteration_cap_is_refused():
    with pytest.raises(ValueError, match="max_iterations"):
        ODConfig(max_iterations=0)._to_wire_dict()


def test_the_retired_span_grouping_knob_is_refused():
    with pytest.raises(ValueError, match="use_span_grouping"):
        ODConfig(use_span_grouping=True)._to_wire_dict()


def test_to_csv_on_an_orbit_names_the_writers_that_hold_a_covariance(fit, tmp_path):
    with pytest.raises(ValueError) as err:
        fit.orbit.to_csv(str(tmp_path / "x.csv"))
    text = str(err.value)
    assert "write_orbits_parquet" in text and "write_orbits_json" in text
