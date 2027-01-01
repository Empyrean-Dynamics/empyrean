"""A propagated state's expansion index through every orbit file format.

The index says how far the linear covariance can be trusted at the row. Every
orbit file carries it, so a row reads back with the index it was written with,
in every format. A row that was written with none reads back as not applicable
(``None``) or as a named reason (no curvature propagated, not retained,
assessment failed), never as "formed, value zero", which would claim a
perfectly linear row the propagation never assessed.
"""

from __future__ import annotations

import empyrean
import numpy as np
from empyrean import Epochs, PropagationResult, UncertaintyMethod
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

_EPOCH_MJD_TDB = 61000.0
_STATE = [
    -0.07852649149069046,
    -0.8197480519020646,
    0.04189395153233909,
    0.01987510249688846,
    0.001322088445361402,
    0.0003994960444223522,
]


def _apophis(orbit_id: str, pos_var: float, vel_var: float) -> CartesianOrbits:
    cov = np.zeros((1, 6, 6))
    for k, d in enumerate([pos_var] * 3 + [vel_var] * 3):
        cov[0, k, k] = d
    return CartesianOrbits.from_kwargs(
        orbit_id=[orbit_id],
        object_id=["99942"],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_kwargs(mjd=np.array([_EPOCH_MJD_TDB]), scale="tdb"),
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


def _propagate(method) -> PropagationResult:
    empyrean.initialize()
    return empyrean.propagate(
        _apophis("idx", 1e-10, 1e-16),
        Epochs.from_mjd(np.array([62100.0]), scale="tdb"),
        uncertainty_method=method,
    )


_FORMATS = {
    "parquet": (write_orbits_parquet, read_orbits_parquet, "o.parquet"),
    "json": (write_orbits_json, read_orbits_json, "o.json"),
    "csv": (write_orbits_csv, read_orbits_csv, "o.csv"),
}


def test_a_first_order_index_reads_back_as_its_named_reason_in_every_format(tmp_path) -> None:
    result = _propagate(UncertaintyMethod.FIRST_ORDER)
    index = result.states.covariance.joint(0).expansion_index
    assert index is not None and index.verdict == "no_curvature_propagated"
    for name, (write, read, fname) in _FORMATS.items():
        path = str(tmp_path / fname)
        write(path, result.states)
        back = read(path).covariance.joint(0)
        assert back is not None, name
        assert back.expansion_index == index, f"{name}: {back.expansion_index}"
        assert back.expansion_index.verdict == "no_curvature_propagated", name


def test_a_nonzero_index_reads_back_as_itself_in_every_format(tmp_path) -> None:
    result = _propagate(UncertaintyMethod.SECOND_ORDER)
    index = result.states.covariance.joint(0).expansion_index
    assert index is not None and index.verdict == "formed"
    assert index.first > 0.0 and index.second > 0.0
    for name, (write, read, fname) in _FORMATS.items():
        path = str(tmp_path / fname)
        write(path, result.states)
        back = read(path).covariance.joint(0)
        assert back is not None, name
        assert back.expansion_index == index, (
            f"{name}: read back {back.expansion_index}, propagated {index}"
        )


def test_the_directory_format_keeps_the_index(tmp_path) -> None:
    result = _propagate(UncertaintyMethod.SECOND_ORDER)
    index = result.states.covariance.joint(0).expansion_index
    result.to_dir(str(tmp_path))
    back = PropagationResult.from_dir(str(tmp_path)).states.covariance.joint(0)
    assert back.expansion_index == index
