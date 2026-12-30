"""A written events file holds what the result holds, and reads back equal.

Two cases, each across the three writers (parquet, JSON, CSV):

* a result with one event of every type, every field set to a distinct
  value, plus a second row of each type that leaves the optional fields
  absent: the file must carry every row and every field, and
  ``read_events_*`` must rebuild the very tables written;
* a real propagation (2020 CD3's temporary capture), where the file must
  hold every event the summary lists, the engine's periapsis about the
  integration origin and the ephemeris overlap included.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from typing import Any

import empyrean
import numpy as np
import pyarrow.parquet as pq
import pytest
from empyrean import (
    CartesianCoordinates,
    CartesianOrbits,
    Epochs,
    KeplerianCoordinates,
    Origin,
    transform_coordinates,
)
from empyrean.io.events import (
    _SPECS,
    read_events_csv,
    read_events_json,
    read_events_parquet,
    write_events_csv,
    write_events_json,
    write_events_parquet,
)
from empyrean.propagation.events import Events
from empyrean.propagation.propagate import _build_events

_NAN = float("nan")

_FLOATS = [
    "distance_au",
    "distance_km",
    "relative_velocity_au_day",
    "two_body_energy",
    "jacobi_constant",
    "jacobi_constant_sigma",
    "jacobi_constant_l1",
    "jacobi_constant_l2",
    "impact_latitude_deg",
    "impact_longitude_deg",
    "impact_altitude_km",
    "shadow_fraction",
    "illumination",
    "relative_x",
    "relative_y",
    "relative_z",
    "relative_vx",
    "relative_vy",
    "relative_vz",
    "effective_radius_au",
    "effective_radius_km",
    "sigma_distance_au",
    "ip_linear",
    "ip_second_order",
    "nonlinearity",
    "ip_agm",
    "ip_mc",
    "kappa",
    "threshold_below",
    "threshold_above",
    "episode_start_mjd_tdb",
    "end_epoch_mjd_tdb",
    "episode_probability",
    "episode_interval_lo",
    "episode_interval_hi",
    "reason_start_mjd_tdb",
    "reason_end_mjd_tdb",
    "periapsis_probability",
    "validity_index",
    "validity_bound",
    "diagnostic_value",
    "diagnostic_threshold",
    "keyhole_width_km",
]
_PLANE_FLOATS = [
    "plane_center_1_km",
    "plane_center_2_km",
    "plane_radius_km",
    "plane_axis_1_x",
    "plane_axis_1_y",
    "plane_axis_1_z",
    "plane_axis_2_x",
    "plane_axis_2_y",
    "plane_axis_2_z",
    "plane_state_crossing_radius_au",
    "plane_state_epoch_mjd_tdb",
    "plane_state_x",
    "plane_state_y",
    "plane_state_z",
    "plane_state_vx",
    "plane_state_vy",
    "plane_state_vz",
]
_COUNTS = [
    "n_periapses",
    "member_index",
    "drawn",
    "tally_impactors",
    "tally_atmospheric_entries",
    "tally_periapsis_misses",
    "tally_wide_misses",
    "tally_absorbed",
    "tally_unresolved",
    "tally_failed",
    "tally_bound_to_body",
    "tally_near_parabolic",
]
_ALL_TYPES = list(_SPECS)
# Types whose table has no `body` column: the row's body is empty.
_NO_BODY = {
    "high_sensitivity",
    "chaotic_region",
    "high_nonlinearity",
    "central_periapse",
}


def _flat_rows() -> list[dict[str, Any]]:
    """One fully populated row per event type, then one row per type with
    every optional field absent."""
    rows: list[dict[str, Any]] = []
    for i, event_type in enumerate(_ALL_TYPES):
        x = 1.0 + i
        row: dict[str, Any] = {
            "orbit_id": f"orbit-{i}",
            "object_id": f"object-{i}",
            "event_type": event_type,
            "body": "" if event_type in _NO_BODY else "Earth",
            "epochs": 59000.0 + x,
            "detail": f"fold {i}" if event_type == "bifurcation" else "",
            "capture_criterion": "individual" if event_type == "captured_at_epoch" else "",
        }
        for k, name in enumerate([*_FLOATS, *_PLANE_FLOATS]):
            row[name] = 0.001 * x * (k + 1)
        for k, name in enumerate(_COUNTS):
            row[name] = 3 + i + k
        row.update(
            previous_kind=0,
            regime_resolved_kind=1,
            starts_captured=i % 2,
            episode_method=4,
            episode_status=0,
            contact_surface=1,
            sample_method=1,
            contact_kind=1,
            unattributed_reason=2,
            validity_kind=0,
            periapsis_below_surface=i % 2 if event_type == "nominal_encounter" else -1,
            plane_region=i % 4 if event_type == "nominal_encounter" else -1,
            plane_disc_refusal=-1,
            plane_state_point=i % 3 if event_type == "nominal_encounter" else -1,
        )
        rows.append(row)
    for i, event_type in enumerate(_ALL_TYPES):
        row = {
            "orbit_id": f"orbit-{i}",
            "object_id": "",
            "event_type": event_type,
            "body": "" if event_type in _NO_BODY else "Moon",
            "epochs": 59100.0 + i,
            "detail": "x" if event_type == "bifurcation" else "",
            "capture_criterion": "population" if event_type == "captured_at_epoch" else "",
        }
        for name in [*_FLOATS, *_PLANE_FLOATS]:
            row[name] = _NAN
        for name in _COUNTS:
            row[name] = -1
        row.update(
            previous_kind=0 if event_type == "covariance_regime_change" else -1,
            regime_resolved_kind=1 if event_type == "covariance_regime_change" else -1,
            starts_captured=0,
            episode_method=0,
            episode_status=1,
            contact_surface=-1,
            sample_method=0,
            contact_kind=0,
            unattributed_reason=0,
            validity_kind=0,
            periapsis_below_surface=0 if event_type == "nominal_encounter" else -1,
            plane_region=0 if event_type == "nominal_encounter" else -1,
            plane_disc_refusal=-1,
            plane_state_point=-1,
        )
        if event_type == "capture_end":
            row["n_periapses"] = 4
        if event_type == "capture_episode":
            row["n_periapses"] = 0
        if event_type == "sampled_contact_outside_encounters":
            row["member_index"] = 5
            row["drawn"] = 9
        rows.append(row)
    return rows


def _events_from_rows(rows: list[dict[str, Any]]) -> Events:
    n = len(rows)
    ev: dict[str, Any] = {
        "orbit_ids": [r["orbit_id"] for r in rows],
        "object_ids": [r["object_id"] for r in rows],
        "event_types": [r["event_type"] for r in rows],
        "bodies": [r["body"] for r in rows],
        "detail": [r["detail"] for r in rows],
        "capture_criterion": [r["capture_criterion"] for r in rows],
        "epochs": np.array([r["epochs"] for r in rows], dtype=np.float64),
    }
    for name in [*_FLOATS, *_PLANE_FLOATS]:
        ev[name] = np.array([r[name] for r in rows], dtype=np.float64)
    for name in [
        *_COUNTS,
        "previous_kind",
        "regime_resolved_kind",
        "starts_captured",
        "episode_method",
        "episode_status",
        "contact_surface",
        "sample_method",
        "contact_kind",
        "unattributed_reason",
        "validity_kind",
        "periapsis_below_surface",
        "plane_region",
        "plane_disc_refusal",
        "plane_state_point",
    ]:
        ev[name] = np.array([r[name] for r in rows], dtype=np.int64)
    assert n == len(ev["orbit_ids"])
    return _build_events({"events": ev}, "tdb")


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _assert_events_equal(want: Events, got: Events, where: str) -> None:
    for f in fields(Events):
        a = getattr(want, f.name)
        b = getattr(got, f.name)
        assert len(a) == len(b), f"{where}: {f.name} holds {len(b)} rows, wrote {len(a)}"
        assert a.table.schema.names == b.table.schema.names, f"{where}: {f.name} columns differ"
        for col in a.table.schema.names:
            wrote = a.table.column(col).to_pylist()
            read = b.table.column(col).to_pylist()
            assert _same(wrote, read), (
                f"{where}: {f.name}.{col} reads back different from what was written:\n"
                f"  wrote {wrote}\n  read  {read}"
            )


_WRITERS: list[tuple[str, Callable[..., None], Callable[..., Events]]] = [
    ("parquet", write_events_parquet, read_events_parquet),
    ("json", write_events_json, read_events_json),
    ("csv", write_events_csv, read_events_csv),
]


@pytest.fixture(scope="module")
def every_field() -> Events:
    return _events_from_rows(_flat_rows())


def test_the_fixture_exercises_every_event_type_and_table(every_field: Events) -> None:
    """The fixture itself is complete: a row of every type, a table each."""
    counts = every_field.count_by_type()
    assert counts.pop("summary") == 2 * len(_ALL_TYPES)
    assert {name: n for name, n in counts.items() if n != 2} == {}, counts
    assert set(counts) == {attr for attr, _ in _SPECS.values()}


@pytest.mark.parametrize("fmt,write,read", _WRITERS, ids=[w[0] for w in _WRITERS])
def test_every_event_and_field_is_written_and_reads_back_equal(
    fmt: str,
    write: Callable[..., None],
    read: Callable[..., Events],
    every_field: Events,
    tmp_path: Path,
) -> None:
    path = str(tmp_path / f"events.{fmt}")
    write(path, every_field)
    _assert_events_equal(every_field, read(path), fmt)


def test_the_parquet_file_carries_object_ids_and_every_row(
    every_field: Events, tmp_path: Path
) -> None:
    path = str(tmp_path / "events.parquet")
    write_events_parquet(path, every_field)
    written = pq.read_table(path)
    assert written.num_rows == len(every_field.summary)
    assert written.column("object_id").to_pylist()[: len(_ALL_TYPES)] == [
        f"object-{i}" for i in range(len(_ALL_TYPES))
    ]
    assert set(written.column("event_type").to_pylist()) == set(_ALL_TYPES)
    # In the engine's order: the summary's.
    assert written.column("event_type").to_pylist() == every_field.summary.event_type.to_pylist()


def test_an_inconsistent_result_is_refused_not_thinned(every_field: Events, tmp_path: Path) -> None:
    """An event the summary lists with no table row is an error, never a
    row that quietly goes missing."""
    broken = Events(
        **{
            f.name: (
                every_field.impacts.empty() if f.name == "impacts" else getattr(every_field, f.name)
            )
            for f in fields(Events)
        }
    )
    with pytest.raises(ValueError, match="impacts"):
        write_events_parquet(str(tmp_path / "x.parquet"), broken)


def test_a_file_from_before_object_ids_is_refused(tmp_path: Path) -> None:
    import pyarrow as pa

    path = str(tmp_path / "old.parquet")
    pq.write_table(pa.table({"orbit_id": ["o"], "event_type": ["impact"]}), path)
    with pytest.raises(ValueError, match="not an events file"):
        read_events_parquet(path)


def _cd3_orbit() -> CartesianOrbits:
    kep = KeplerianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[61000.0], scale="tdb"),
        a=[1.0290321],
        e=[0.0123739],
        i=[0.63395],
        raan=[82.23884],
        ap=[49.97029],
        ma=[204.06955],
        frame="ecliptic_j2000",
        origin=[str(Origin.SUN)],
    )
    cart = transform_coordinates(kep, CartesianCoordinates).coordinates
    return CartesianOrbits.from_kwargs(
        orbit_id=["2020 CD3"], object_id=["2020 CD3"], coordinates=cart
    )


@pytest.mark.parametrize("fmt,write,read", _WRITERS, ids=[w[0] for w in _WRITERS])
def test_a_real_run_is_written_whole(
    fmt: str, write: Callable[..., None], read: Callable[..., Events], tmp_path: Path
) -> None:
    """2020 CD3's capture: every event the summary lists is in the file, the
    summary-only types included, and the file reads back to the same result."""
    config = empyrean.PropagationConfig(
        force_model=empyrean.ForceModelTier.APPROXIMATE,
        events=empyrean.EventConfig(close_approaches=True),
    )
    target = Epochs.from_mjd(np.array([57000.0 + 50.0 * i for i in range(41)]), scale="tdb")
    ev = empyrean.propagate(_cd3_orbit(), target, config=config).events
    types = set(ev.summary.event_type.to_pylist())
    assert "capture_episode" in types
    assert {"central_periapse", "ephemeris_overlap"} & types, (
        "the run reports neither summary-only event type, so it proves nothing about them"
    )
    path = str(tmp_path / f"events.{fmt}")
    write(path, ev)
    if fmt == "parquet":
        assert pq.read_table(path).num_rows == len(ev.summary)
    _assert_events_equal(ev, read(path), fmt)
