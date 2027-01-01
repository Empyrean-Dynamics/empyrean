"""A value the engine did not compute is null, never zero.

Two tables used to spell "nothing here" as a number: an orbit batch read back
from a file gave an orbit with no non-gravitational model a1 = a2 = a3 = 0.0,
dt = NaN and the model "", and an impact-probability row that drew samples
and found no impactor had no count of impactors at all.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
from empyrean import CartesianOrbits, Epochs, NonGravParams
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.impact import _count_null_without_sample
from empyrean.io.orbits import (
    read_orbits_json,
    read_orbits_parquet,
    write_orbits_json,
    write_orbits_parquet,
)


def _mixed_batch() -> CartesianOrbits:
    """Two orbits: the first carries a Marsden model, the second none."""
    non_grav = NonGravParams.from_kwargs(
        a1=[1.0e-9, None],
        a2=[2.0e-10, None],
        a3=[0.0, None],
        model=["inverse_square", None],
        dt=[None, None],
        permit_nulls=True,
    )
    return CartesianOrbits.from_kwargs(
        orbit_id=["with-model", "no-model"],
        object_id=["with-model", "no-model"],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_kwargs(mjd=np.array([61000.0, 61000.0]), scale="tdb"),
            x=[1.6, 1.7],
            y=[0.1, 0.2],
            z=[0.02, 0.03],
            vx=[-0.002, -0.003],
            vy=[0.011, 0.012],
            vz=[0.001, 0.002],
            frame="ecliptic_j2000",
            origin=["Sun", "Sun"],
        ),
        non_grav=non_grav,
    )


def _assert_second_row_has_no_model(orbits: CartesianOrbits) -> None:
    ng = orbits.non_grav
    models = ng.model.to_pylist()
    assert models[0] and models[1] is None
    assert ng.a1.to_pylist() == [1.0e-9, None]
    assert ng.a2.to_pylist() == [2.0e-10, None]
    assert ng.a3.to_pylist() == [0.0, None]
    assert ng.dt.to_pylist()[1] is None


@pytest.mark.parametrize(
    "write, read, name",
    [
        (write_orbits_parquet, read_orbits_parquet, "mixed.parquet"),
        (write_orbits_json, read_orbits_json, "mixed.json"),
    ],
)
def test_an_orbit_without_a_model_reads_back_with_nulls(write, read, name, tmp_path) -> None:
    empyrean_init()
    path = str(tmp_path / name)
    write(path, _mixed_batch())
    _assert_second_row_has_no_model(read(path))


def empyrean_init() -> None:
    import empyrean

    empyrean.initialize()


def test_a_sampled_row_with_no_impactor_reports_a_count_of_zero() -> None:
    n_samples = np.array([400, 400, 0], dtype=np.uint64)
    n_impacts = np.array([0, 7, 0], dtype=np.uint64)
    out = _count_null_without_sample(n_impacts, n_samples)
    assert isinstance(out, pa.Array)
    assert out.to_pylist() == [0, 7, None]
