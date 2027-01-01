"""How the wrapper builds the tables a call returns: each once, and right."""

from __future__ import annotations

import empyrean
import numpy as np
import pyarrow as pa
import pytest
import quivr as qv
from empyrean import CartesianCoordinates, CartesianOrbits, Epochs, Frame, Origin
from empyrean.od.ades_observations import ADESObservations
from empyrean.od.determine import _nullable_text, _posterior_is_the_orbit
from empyrean.orbits.joint import _list_column

EVENT_TABLES = 26


def _orbit() -> CartesianOrbits:
    return CartesianOrbits.from_kwargs(
        orbit_id=["quiet"],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_mjd(60200.0, scale="tdb"),
            x=[2.5],
            y=[0.3],
            z=[0.1],
            vx=[-0.001],
            vy=[0.0107],
            vz=[0.0004],
            frame=Frame.ECLIPTICJ2000.value,
            origin=[Origin.SUN.name],
        ),
    )


def _event_tables(result: empyrean.PropagationResult) -> dict[str, qv.Table]:
    return {k: v for k, v in vars(result.events).items() if isinstance(v, qv.Table)}


def test_a_propagation_does_not_rebuild_its_empty_event_tables(monkeypatch):
    """The event tables of a quiet orbit are built once per class and scale.
    Building them on every call made a one-row propagation 1.6 times slower
    than 0.11.0."""
    orbit, epochs = _orbit(), Epochs.from_mjd(60210.0, scale="tdb")
    empyrean.propagate(orbit, epochs)

    built: list[str] = []
    real = qv.Table.from_kwargs.__func__
    monkeypatch.setattr(
        qv.Table,
        "from_kwargs",
        classmethod(lambda cls, *a, **k: (built.append(cls.__name__), real(cls, *a, **k))[1]),
    )
    result = empyrean.propagate(orbit, epochs)
    tables = _event_tables(result)
    assert len(tables) == EVENT_TABLES
    assert all(len(t) == 0 for t in tables.values())
    assert not {type(t).__name__ for t in tables.values()} & set(built)


def test_empty_event_tables_carry_the_scale_of_their_own_request():
    orbit = _orbit()
    for scale in ("utc", "tdb", "utc"):
        result = empyrean.propagate(orbit, Epochs.from_mjd(60210.0, scale=scale))
        assert {t.epochs.scale for t in _event_tables(result).values()} == {scale}


def test_two_results_do_not_share_a_table():
    orbit, epochs = _orbit(), Epochs.from_mjd(60210.0, scale="tdb")
    first, second = (_event_tables(empyrean.propagate(orbit, epochs)) for _ in range(2))
    for name, table in first.items():
        assert table is not second[name]
        assert table.table.equals(second[name].table, check_metadata=True)


@pytest.mark.parametrize("is_present", [[True, True], [True, False, True, False], [False], []])
def test_a_list_column_is_the_one_arrow_builds_row_by_row(is_present):
    rng = np.random.default_rng(3)
    sizes = (21, 45, 28, 6)[: len(is_present)]
    cells = [rng.normal(size=size) for size, p in zip(sizes, is_present, strict=True) if p]
    left = iter(cells)
    rows = [next(left).tolist() if p else None for p in is_present]
    got = _list_column(is_present, cells)
    want = pa.array(rows, type=pa.large_list(pa.float64()))
    assert got.type == want.type
    assert got.equals(want)
    assert got.null_count == is_present.count(False)


def test_a_text_column_reads_empty_as_null():
    column = ADESObservations.schema.field("prog").type
    for values in (["", "", ""], ["a", "", "b"], []):
        got = pa.array(_nullable_text(values), type=column)
        assert got.to_pylist() == [v or None for v in values]


def _wire(prefix: str, **changed) -> dict:
    joint = {"width": 6, "tri": np.arange(21.0), "cov_min_eig_corr": float("nan")}
    fields = {"x": 1.0, "origin": 10, "object_id": "a", "a1": None, "covariance": [joint]}
    return {prefix + k: v for k, v in (fields | changed).items()}


def test_a_posterior_equal_in_every_field_is_the_orbit():
    delivered = _wire("orbit_") | {"orbit_representation": "cartesian"}
    assert _posterior_is_the_orbit(delivered | _wire("fitted_"))


@pytest.mark.parametrize(
    "changed",
    [
        {"x": np.nextafter(1.0, 2.0)},
        {"origin": 399},
        {"object_id": "b"},
        {"a1": 0.0},
        {"covariance": None},
        {"covariance": [{"width": 6, "tri": np.arange(21.0), "cov_min_eig_corr": 0.5}]},
        {
            "covariance": [
                {"width": 6, "tri": np.arange(21.0) + 1e-9, "cov_min_eig_corr": float("nan")}
            ]
        },
        {"srp_amrat": 0.01},
    ],
)
def test_a_posterior_that_differs_in_one_field_is_its_own_table(changed):
    delivered = _wire("orbit_") | {"orbit_representation": "cartesian"}
    assert not _posterior_is_the_orbit(delivered | _wire("fitted_", **changed))
