"""A plan of a prior that is singular on its parameter directions alone is
delivered on its support; a prior singular on the state is refused by name;
and a second-order plan at its report date publishes the parameter rows.

The orbit is hermetic: Apophis's state at one epoch with an A1, A2, A3 block
declared on its packed joint. A burn's three axes known exactly in direction
and uncertain in size is the same joint, a rank-one block on the parameter
axes (a planned orbit takes its force record from its table, and the Python
table carries no thrust record, so the parameter axes stand in for it here).
"""

from __future__ import annotations

import json
import os
import subprocess

import empyrean
import numpy as np
import pytest
from empyrean import (
    CartesianCoordinates,
    CartesianCovariance,
    CartesianOrbits,
    CovarianceKind,
    Epochs,
    JointFunctional,
    JointProvenance,
    JointQuality,
    PackedJoint,
    PackedJoints,
    PlannedObservation,
    PlanningConfig,
    UncertaintyMethod,
    evaluate_plan,
)
from empyrean.io.orbits import write_orbits_json
from empyrean.orbits.nongrav import NonGravParams

_EPOCH = 61000.0


def _joint(full: np.ndarray, bits: int) -> PackedJoint:
    n = full.shape[0]
    tri = [full[i, j] for i in range(n) for j in range(i + 1)]
    return PackedJoint(
        layout_present=bits,
        layout_considered=0,
        layout_marginalized=0,
        width=n,
        tri=np.asarray(tri),
        kind=CovarianceKind.LINEAR,
        quality=JointQuality.POSITIVE_DEFINITE,
        cov_rank=0,
        cov_null_axes=0,
        cov_min_eig_corr=float("nan"),
        functional=JointFunctional.STATE,
        provenance=JointProvenance.DERIVED,
        asserted_source=None,
    )


def _orbit(full: np.ndarray, bits: int) -> CartesianOrbits:
    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=np.array([_EPOCH]), scale="tdb"),
        x=[-8.18903154079353157e-02],
        y=[-8.25280676309557037e-01],
        z=[4.20312157909258355e-02],
        vx=[1.98823903215481629e-02],
        vy=[1.32186530066730917e-03],
        vz=[3.99358827504333659e-04],
        frame="ecliptic_j2000",
        origin=["SSB"],
        covariance=CartesianCovariance.from_matrix(full[None, :6, :6]),
    )
    orbit = CartesianOrbits.from_kwargs(
        orbit_id=["axes"], object_id=["99942"], coordinates=coords
    ).set_column("covariance", PackedJoints.from_joints([_joint(full, bits)]))
    return orbit.set_column(
        "non_grav",
        NonGravParams.from_kwargs(a1=[0.0], a2=[1e-13], a3=[0.0], model=["inverse_square"]),
    )


def _plan() -> list[PlannedObservation]:
    return [
        PlannedObservation.optical(Epochs.from_mjd(_EPOCH + 10.0, scale="tdb"), "F51", (0.2, 0.2)),
        PlannedObservation.optical(Epochs.from_mjd(_EPOCH + 12.0, scale="tdb"), "568", (0.3, 0.3)),
    ]


def _state_block() -> np.ndarray:
    return np.diag([1e-14] * 3 + [1e-18] * 3)


@pytest.mark.parametrize("method", [UncertaintyMethod.FIRST_ORDER, UncertaintyMethod.SECOND_ORDER])
def test_a_parameter_block_known_in_direction_is_planned_on_its_support(method) -> None:
    empyrean.initialize()
    v = np.array([1.0, 2.0, 3.0]) * 1e-10
    full = np.zeros((9, 9))
    full[:6, :6] = _state_block()
    full[6:, 6:] = np.outer(v, v)
    plan = evaluate_plan(_orbit(full, 0b111), _plan(), PlanningConfig(uncertainty_method=method))
    assert plan.active_width == 9
    assert np.isfinite(plan.posterior_sigma_a2) and plan.posterior_sigma_a2 > 0.0


def test_a_state_singular_prior_is_refused_by_name() -> None:
    empyrean.initialize()
    full = np.zeros((9, 9))
    full[:6, :6] = np.diag([1e-14, 0.0, 1e-14] + [1e-18] * 3)
    full[6:, 6:] = np.diag([1e-20] * 3)
    with pytest.raises(Exception, match="singular to working precision"):
        evaluate_plan(_orbit(full, 0b111), _plan())


def test_a_second_order_plan_at_its_report_date_carries_the_parameter_rows() -> None:
    empyrean.initialize()
    full = np.zeros((7, 7))
    full[:6, :6] = _state_block()
    full[6, 6] = 1e-20
    orbit = _orbit(full, 0b010)
    first = evaluate_plan(
        orbit, _plan(), PlanningConfig(uncertainty_method=UncertaintyMethod.FIRST_ORDER)
    )
    second = evaluate_plan(
        orbit, _plan(), PlanningConfig(uncertainty_method=UncertaintyMethod.SECOND_ORDER)
    )
    assert float(second.report_epoch.mjd[0].as_py()) > float(second.prior_epoch.mjd[0].as_py())
    assert second.posterior_sigma_a2 > 0.0, "the parameter block is not zeros"
    assert second.posterior_sigma_a2 == pytest.approx(first.posterior_sigma_a2, rel=1e-9)


# The command line plans the same orbits from an orbit file.


def _cli(*args: str) -> subprocess.CompletedProcess:
    exe = os.environ.get("EMPYREAN_CLI")
    if not exe:
        pytest.fail("EMPYREAN_CLI names the empyrean binary these tests run")
    return subprocess.run([exe, *args], capture_output=True, text=True, timeout=600, check=False)


def _cli_plan(tmp_path, orbit: CartesianOrbits, method: str):
    orbits = tmp_path / "orbit.json"
    write_orbits_json(str(orbits), orbit)
    candidates = tmp_path / "plan.csv"
    candidates.write_text(
        "kind,epoch_mjd,scale,station,sigma_ra_arcsec,sigma_dec_arcsec\n"
        f"optical,{_EPOCH + 10.0},tdb,F51,0.2,0.2\n"
        f"optical,{_EPOCH + 12.0},tdb,568,0.3,0.3\n"
    )
    out = tmp_path / f"out-{method}"
    result = _cli(
        "plan",
        "--input",
        str(orbits),
        "--observations",
        str(candidates),
        "--uncertainty-method",
        method,
        "--out-dir",
        str(out),
        "--format",
        "csv",
    )
    return result, out


def test_the_command_line_plans_a_parameter_block_known_in_direction(tmp_path) -> None:
    v = np.array([1.0, 2.0, 3.0]) * 1e-10
    full = np.zeros((9, 9))
    full[:6, :6] = _state_block()
    full[6:, 6:] = np.outer(v, v)
    for method in ("first-order", "second-order"):
        result, out = _cli_plan(tmp_path, _orbit(full, 0b111), method)
        assert result.returncode == 0, result.stderr
        assert json.loads((out / "plan.json").read_text())[0]["posterior_sigma_a2"] is not None


def test_the_command_line_refuses_a_state_singular_prior_by_name(tmp_path) -> None:
    full = np.zeros((9, 9))
    full[:6, :6] = np.diag([1e-14, 0.0, 1e-14] + [1e-18] * 3)
    full[6:, 6:] = np.diag([1e-20] * 3)
    result, _ = _cli_plan(tmp_path, _orbit(full, 0b111), "first-order")
    assert result.returncode != 0
    assert "singular to working precision" in result.stdout + result.stderr


def test_the_command_line_second_order_plan_carries_the_parameter_rows(tmp_path) -> None:
    full = np.zeros((7, 7))
    full[:6, :6] = _state_block()
    full[6, 6] = 1e-20
    orbit = _orbit(full, 0b010)
    sigmas = {}
    for method in ("first-order", "second-order"):
        result, out = _cli_plan(tmp_path, orbit, method)
        assert result.returncode == 0, result.stderr
        plan = json.loads((out / "plan.json").read_text())[0]
        assert plan["report_epoch"] != plan["prior_epoch"]
        sigmas[method] = plan["posterior_sigma_a2"]
    assert sigmas["second-order"] > 0.0
    assert sigmas["second-order"] == pytest.approx(sigmas["first-order"], rel=1e-9)
