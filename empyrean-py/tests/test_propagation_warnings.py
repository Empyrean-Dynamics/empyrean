"""Typed propagation, ephemeris and transform warnings reach Python.

The engine reports its non-fatal conditions as typed warnings per orbit. A
Monte Carlo run below the 7-draw rank floor publishes no covariance, and the
only trace of why was a warning the distribution dropped. These tests fly the
runs that raise warnings and read the typed kind, the orbit, the numbers and
the engine's message from the result tables, the written directory and the
transform carriers.
"""

from __future__ import annotations

import empyrean
import numpy as np
import pyarrow as pa
import pytest
from empyrean import (
    Epochs,
    MonteCarlo,
    PropagationResult,
    PropagationWarnings,
    TransformedCoordinates,
    TransformResult,
    UncertaintyMethod,
)
from empyrean.coordinates.coordinates import CartesianCoordinates, KeplerianCoordinates
from empyrean.coordinates.covariance import CartesianCovariance
from empyrean.orbits.orbits import CartesianOrbits
from empyrean.propagation.warnings import build_propagation_warnings

_EPOCH_MJD_TDB = 61000.0


def _orbit(orbit_id: str, pos_var: float = 1e-12, vel_var: float = 1e-16) -> CartesianOrbits:
    cov = np.zeros((1, 6, 6))
    for k, d in enumerate([pos_var] * 3 + [vel_var] * 3):
        cov[0, k, k] = d
    return CartesianOrbits.from_kwargs(
        orbit_id=[orbit_id],
        object_id=[orbit_id],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_kwargs(mjd=np.array([_EPOCH_MJD_TDB]), scale="tdb"),
            x=[1.6],
            y=[0.1],
            z=[0.02],
            vx=[-0.002],
            vy=[0.011],
            vz=[0.001],
            frame="ecliptic_j2000",
            origin=["Sun"],
            covariance=CartesianCovariance.from_matrix(cov),
        ),
    )


@pytest.fixture(scope="module")
def below_floor() -> PropagationResult:
    empyrean.initialize()
    times = Epochs.from_mjd(np.array([_EPOCH_MJD_TDB, _EPOCH_MJD_TDB + 30.0]), scale="tdb")
    return empyrean.propagate(
        _orbit("py-below-floor"), times, uncertainty_method=MonteCarlo(n_samples=3, seed=3)
    )


def test_monte_carlo_below_the_floor_warns_with_kind_orbit_and_numbers(below_floor) -> None:
    w = below_floor.warnings
    assert isinstance(w, PropagationWarnings)
    hits = w.of_kind("monte_carlo_ensemble_below_floor")
    assert len(hits) == 1, w.kind.to_pylist()
    assert hits.orbit_id[0].as_py() == "py-below-floor"
    assert hits.n_samples[0].as_py() == 3
    assert hits.floor[0].as_py() == 7
    assert "below the 7-sample floor" in hits.message[0].as_py()
    # A field the kind does not carry is null, never zero.
    assert hits.n_steps[0].as_py() is None
    assert hits.epoch_mjd_tdb[0].as_py() is None
    assert len(w.for_orbit("py-below-floor")) >= 1
    assert len(w.for_orbit("someone-else")) == 0


def test_the_warning_text_names_the_orbit_by_the_callers_id(below_floor) -> None:
    text = below_floor.warnings.of_kind("monte_carlo_ensemble_below_floor").message[0].as_py()
    assert "py-below-floor" in text
    assert "orbit_0" not in text


def test_ids_that_look_like_the_engines_own_positions_are_not_confused() -> None:
    """Two orbits whose ids are each other's positional names: each warning's
    text carries its own orbit's id and the other's does not appear."""
    empyrean.initialize()
    both = CartesianOrbits.from_pyarrow(
        pa.concat_tables([_orbit("orbit_1").table, _orbit("orbit_0").table])
    )
    times = Epochs.from_mjd(np.array([_EPOCH_MJD_TDB, _EPOCH_MJD_TDB + 30.0]), scale="tdb")
    res = empyrean.propagate(both, times, uncertainty_method=MonteCarlo(n_samples=3, seed=3))
    hits = res.warnings.of_kind("monte_carlo_ensemble_below_floor")
    assert sorted(hits.orbit_id.to_pylist()) == ["orbit_0", "orbit_1"]
    for orbit_id, text in zip(hits.orbit_id.to_pylist(), hits.message.to_pylist(), strict=True):
        other = "orbit_0" if orbit_id == "orbit_1" else "orbit_1"
        assert orbit_id in text and other not in text, (orbit_id, text)


def test_a_run_above_the_floor_does_not_carry_the_floor_warning() -> None:
    empyrean.initialize()
    times = Epochs.from_mjd(np.array([_EPOCH_MJD_TDB, _EPOCH_MJD_TDB + 30.0]), scale="tdb")
    res = empyrean.propagate(
        _orbit("py-above-floor"), times, uncertainty_method=MonteCarlo(n_samples=64, seed=3)
    )
    assert len(res.warnings.of_kind("monte_carlo_ensemble_below_floor")) == 0


def test_the_directory_format_keeps_the_warnings(below_floor, tmp_path) -> None:
    below_floor.to_dir(str(tmp_path))
    assert (tmp_path / "warnings.parquet").exists()
    back = PropagationResult.from_dir(str(tmp_path))
    assert back.warnings.kind.to_pylist() == below_floor.warnings.kind.to_pylist()
    assert back.warnings.message.to_pylist() == below_floor.warnings.message.to_pylist()
    assert back.warnings.n_samples.to_pylist() == below_floor.warnings.n_samples.to_pylist()


def test_a_clean_resave_into_a_reused_directory_leaves_no_stale_warnings(
    below_floor, tmp_path
) -> None:
    below_floor.to_dir(str(tmp_path))
    clean = PropagationResult(states=below_floor.states, events=below_floor.events)
    clean.to_dir(str(tmp_path))
    assert len(PropagationResult.from_dir(str(tmp_path)).warnings) == 0


def test_the_ephemeris_carries_typed_warnings_not_strings(tmp_path) -> None:
    empyrean.initialize()
    observers = empyrean.get_observer_states(
        ["500"], Epochs.from_mjd(np.array([_EPOCH_MJD_TDB + 40.0]), scale="tdb")
    )
    # A very wide prior: the sampled sky members spread past the flat-sky
    # bound, the row's covariance is withheld and the engine says so.
    orbit = _orbit("py-eph", pos_var=1e-4, vel_var=1e-10)
    eph = empyrean.generate_ephemeris(
        orbit, observers, uncertainty_method=UncertaintyMethod.SIGMA_POINT
    )
    assert isinstance(eph.warnings, PropagationWarnings)
    assert all(isinstance(m, str) and m for m in eph.warnings.message.to_pylist())
    eph.to_dir(str(tmp_path))
    assert (tmp_path / "warnings.parquet").exists()
    assert not (tmp_path / "warnings.json").exists()
    back = type(eph).from_dir(str(tmp_path))
    assert back.warnings.kind.to_pylist() == eph.warnings.kind.to_pylist()


def test_the_transforms_carry_a_warnings_channel() -> None:
    empyrean.initialize()
    orbit = _orbit("py-transform")
    out = empyrean.transform_orbits(orbit, "keplerian")
    assert isinstance(out, TransformResult)
    assert isinstance(out.warnings, PropagationWarnings)
    assert len(out.orbits) == 1
    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=np.array([_EPOCH_MJD_TDB]), scale="tdb"),
        x=[1.6],
        y=[0.1],
        z=[0.02],
        vx=[-0.002],
        vy=[0.011],
        vz=[0.001],
        frame="ecliptic_j2000",
        origin=["Sun"],
    )
    res = empyrean.transform_coordinates(coords, KeplerianCoordinates)
    assert isinstance(res, TransformedCoordinates)
    assert len(res.coordinates) == 1
    assert len(res.warnings) == 0


def test_a_field_the_table_has_no_column_for_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="no_such_field"):
        build_propagation_warnings([{"kind": "x", "message": "m", "no_such_field": 1}])


def test_an_unrecognized_kind_keeps_its_message() -> None:
    t = build_propagation_warnings([{"kind": "unrecognized", "message": "a newer engine says so"}])
    assert t.kind[0].as_py() == "unrecognized"
    assert t.message[0].as_py() == "a newer engine says so"
    assert t.orbit_id[0].as_py() is None
    assert isinstance(t.to_structarray(), pa.StructArray)
