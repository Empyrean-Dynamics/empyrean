"""A states file is a record: it holds every covariance the engine delivered.

A propagated state's joint can be linear, second-order, sigma-point, Monte
Carlo or a Gaussian mixture. Each of csv, parquet, json and the result
directory must hold the joint the call returned with its kind, width, axes and
every tag, and read it back with the same bits. Using such a joint as an input
prior is a different act, which the engine refuses by name. One file that
cannot be written must not take the others with it.

The matrix is every method x two epochs (before and after the 2029 Earth
encounter) x every format.
"""

from __future__ import annotations

import math
import os

import empyrean
import numpy as np
import pytest
from empyrean import Auto, Epochs, MonteCarlo, PropagationResult, UncertaintyMethod
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.coordinates.covariance import CartesianCovariance
from empyrean.io.orbits import (
    read_orbits_csv,
    read_orbits_json,
    read_orbits_parquet,
    write_orbits_csv,
    write_orbits_json,
    write_orbits_parquet,
)
from empyrean.orbits.orbits import CartesianOrbits

_STATE = [
    -0.07852649149069046,
    -0.8197480519020646,
    0.04189395153233909,
    0.01987510249688846,
    0.001322088445361402,
    0.0003994960444223522,
]
_EPOCHS = [62000.0, 63340.0]
_FORMATS = {
    "parquet": (write_orbits_parquet, read_orbits_parquet, "s.parquet"),
    "csv": (write_orbits_csv, read_orbits_csv, "s.csv"),
    "json": (write_orbits_json, read_orbits_json, "s.json"),
}
_METHODS = {
    "first-order": (UncertaintyMethod.FIRST_ORDER, "linear"),
    "second-order": (UncertaintyMethod.SECOND_ORDER, "second_order"),
    "sigma-point": (UncertaintyMethod.SIGMA_POINT, "sigma_point"),
    "monte-carlo": (MonteCarlo(n_samples=1000, seed=42), "monte_carlo"),
    "auto": (Auto(), None),
    "mixture": (UncertaintyMethod.GAUSSIAN_MIXTURE, "mixture"),
}


def _apophis(zero_axis: int | None = None, orbit_id: str = "a") -> CartesianOrbits:
    cov = np.zeros((1, 6, 6))
    for k, d in enumerate([1e-10] * 3 + [1e-16] * 3):
        cov[0, k, k] = d
    if zero_axis is not None:
        cov[0, zero_axis, zero_axis] = 0.0
    return CartesianOrbits.from_kwargs(
        orbit_id=[orbit_id],
        object_id=[orbit_id],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_kwargs(mjd=np.array([61000.0]), scale="tdb"),
            x=[_STATE[0]],
            y=[_STATE[1]],
            z=[_STATE[2]],
            vx=[_STATE[3]],
            vy=[_STATE[4]],
            vz=[_STATE[5]],
            frame="ecliptic_j2000",
            origin=["Sun"],
            covariance=CartesianCovariance.from_matrix(cov),
        ),
    )


def _propagate(method, mjd: float, orbit: CartesianOrbits | None = None) -> PropagationResult:
    empyrean.initialize()
    return empyrean.propagate(
        orbit if orbit is not None else _apophis(),
        Epochs.from_mjd(np.array([mjd]), scale="tdb"),
        uncertainty_method=method,
    )


def _same_joint(what: str, wrote, read) -> None:
    assert read.kind == wrote.kind, f"{what}: kind"
    assert read.width == wrote.width, f"{what}: width"
    assert (read.layout_present, read.layout_considered, read.layout_marginalized) == (
        wrote.layout_present,
        wrote.layout_considered,
        wrote.layout_marginalized,
    ), f"{what}: axes and marginalisation"
    assert read.quality == wrote.quality, f"{what}: quality"
    assert read.functional == wrote.functional, f"{what}: functional"
    assert read.provenance == wrote.provenance, f"{what}: provenance"
    assert read.asserted_source == wrote.asserted_source, f"{what}: asserted source"
    assert len(read.tri) == len(wrote.tri), f"{what}: triangle length"
    assert np.array_equal(
        np.asarray(wrote.tri).view(np.uint64), np.asarray(read.tri).view(np.uint64)
    ), f"{what}: triangle bits"


@pytest.mark.parametrize("mname", list(_METHODS))
def test_every_format_and_epoch_reads_back_what_the_call_returned(tmp_path, mname) -> None:
    method, expect_kind = _METHODS[mname]
    nonlinear = 0
    for mjd in _EPOCHS:
        result = _propagate(method, mjd)
        wrote = result.states.covariance.joint(0)
        assert wrote is not None, f"{mname} at {mjd}: the engine delivered no joint"
        if expect_kind is not None:
            assert wrote.kind.value == expect_kind, f"{mname} at {mjd}"
        for fname, (write, read, file) in _FORMATS.items():
            what = f"{mname} {mjd} {fname}"
            path = str(tmp_path / f"{mjd}_{file}")
            write(path, result.states)
            back = read(path)
            assert len(back) == 1, what
            got = back.covariance.joint(0)
            assert got is not None, f"{what}: the joint came back absent"
            _same_joint(what, wrote, got)
            if wrote.kind.value != "linear":
                nonlinear += 1
        # The directory format holds the same joint.
        d = str(tmp_path / f"dir_{mjd}")
        result.to_dir(d)
        got = PropagationResult.from_dir(d).states.covariance.joint(0)
        assert got is not None, f"{mname} {mjd} dir: the joint came back absent"
        _same_joint(f"{mname} {mjd} dir", wrote, got)
        if wrote.kind.value != "linear":
            nonlinear += 1
    if mname != "first-order":
        assert nonlinear >= 4, f"{mname}: non-linear files written: {nonlinear}"


def test_auto_after_the_encounter_writes_the_kind_it_delivered(tmp_path) -> None:
    result = _propagate(Auto(), 63340.0)
    wrote = result.states.covariance.joint(0)
    assert wrote.kind.value != "linear", "the row climbs after the flyby"
    for fname, (write, read, file) in _FORMATS.items():
        path = str(tmp_path / file)
        write(path, result.states)
        assert read(path).covariance.joint(0).kind == wrote.kind, fname


def test_a_withheld_covariance_row_is_written_without_one(tmp_path) -> None:
    result = _propagate(UncertaintyMethod.SIGMA_POINT, 62000.0, _apophis(zero_axis=5))
    assert result.states.covariance.joint(0) is None, "sigma-point withholds a zero-variance axis"
    assert len(result.warnings) > 0
    for fname, (write, read, file) in _FORMATS.items():
        path = str(tmp_path / file)
        write(path, result.states)
        back = read(path)
        assert len(back) == 1, fname
        assert back.covariance.joint(0) is None, (
            f"{fname}: a withheld covariance must not come back"
        )
        assert math.isclose(back.coordinates.x[0].as_py(), result.states.coordinates.x[0].as_py())
    d = str(tmp_path / "dir")
    result.to_dir(d)
    assert PropagationResult.from_dir(d).states.covariance.joint(0) is None


@pytest.mark.parametrize("fname", list(_FORMATS))
def test_a_non_linear_joint_read_from_a_file_is_refused_as_a_prior(tmp_path, fname) -> None:
    write, read, file = _FORMATS[fname]
    result = _propagate(MonteCarlo(n_samples=1000, seed=42), 62000.0)
    path = str(tmp_path / file)
    write(path, result.states)
    again = read(path)
    with pytest.raises(Exception) as err:
        empyrean.propagate(again, Epochs.from_mjd(np.array([62100.0]), scale="tdb"))
    assert type(err.value).__name__ == "PushError", repr(err.value)
    assert err.value.args[0] == "UnsupportedInputKind", repr(err.value)


def test_one_failing_file_does_not_stop_the_others_and_is_named(tmp_path) -> None:
    result = _propagate(UncertaintyMethod.FIRST_ORDER, 62000.0)
    out = tmp_path / "out"
    out.mkdir()
    (out / "states.parquet").mkdir()  # a directory where the states file belongs
    with pytest.raises(OSError) as err:
        result.to_dir(str(out))
    assert "states.parquet" in str(err.value), str(err.value)
    for kept in ("status.parquet", "warnings.parquet", "auto_decisions.parquet"):
        assert os.path.isfile(out / kept), f"{kept} must still be written"
