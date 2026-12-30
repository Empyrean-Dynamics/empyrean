"""Write and read events: parquet, JSON and CSV.

An events file holds every event of an :class:`~empyrean.propagation.events.Events`
and every field its tables carry, one row per event, in the order the engine
reported them (the order of ``Events.summary``). ``read_events_*`` rebuilds
the same :class:`Events` from a file, so a result written and read back
compares equal table by table.

The columns are the engine's flat event row: ``orbit_id``, ``object_id``,
``event_type``, ``body``, ``body_naif_id``, ``epoch_mjd_tdb`` and the
distance, velocity and payload columns of each event type. A field an event
type does not carry is NaN (a number) or ``-1`` (a count or code); a code is
the engine's integer, named in ``empyrean.h``.
"""

import csv
import json
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from empyrean._convert import origin_to_naif
from empyrean.orbits.joint import KIND_TO_CODE
from empyrean.propagation.events import Events
from empyrean.propagation.propagate import (
    _CONTACT_KIND,
    _CONTACT_SURFACE,
    _EPISODE_STATUS,
    _EXPANSION_VALIDITY,
    _SAMPLE_METHOD,
    _UNATTRIBUTED_REASON,
    _build_events,
)

# The flat row's columns, by kind. Every column is written; the order is the
# file's.
_FLOAT_COLUMNS = (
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
)
# `-1` is "not applicable" in each of these.
_INT_COLUMNS = (
    "n_periapses",
    "previous_kind",
    "regime_resolved_kind",
    "starts_captured",
    "episode_method",
    "episode_status",
    "contact_surface",
    "sample_method",
    "tally_impactors",
    "tally_atmospheric_entries",
    "tally_periapsis_misses",
    "tally_wide_misses",
    "tally_absorbed",
    "tally_unresolved",
    "tally_failed",
    "tally_bound_to_body",
    "tally_near_parabolic",
    "drawn",
    "contact_kind",
    "member_index",
    "unattributed_reason",
    "validity_kind",
    "periapsis_below_surface",
    "plane_region",
    "plane_disc_refusal",
    "plane_state_point",
)

# File column -> the flat dict's key, where they differ.
_FILE_TO_FLAT = {
    "orbit_id": "orbit_ids",
    "object_id": "object_ids",
    "event_type": "event_types",
    "body": "bodies",
    "body_naif_id": "body_naif_ids",
    "epoch_mjd_tdb": "epochs",
    "resolved_kind": "regime_resolved_kind",
}
_FLAT_TO_FILE = {v: k for k, v in _FILE_TO_FLAT.items()}
_STRING_COLUMNS = ("orbit_id", "object_id", "event_type", "body", "detail")

# The capture criterion is a code in a file and a name in memory.
_CRITERION_BY_CODE = {0: "", 1: "population", 2: "individual", 3: "energy_only"}
_CRITERION_TO_CODE = {v: k for k, v in _CRITERION_BY_CODE.items()}


def _invert(table: dict[int, str]) -> dict[str, int]:
    return {v: k for k, v in table.items()}


_CONTACT_KIND_CODE = _invert(_CONTACT_KIND)
_SAMPLE_METHOD_CODE = _invert(_SAMPLE_METHOD)
_CONTACT_SURFACE_CODE = _invert(_CONTACT_SURFACE)
_UNATTRIBUTED_REASON_CODE = _invert(_UNATTRIBUTED_REASON)
_EPISODE_STATUS_CODE = _invert(_EPISODE_STATUS)
_EXPANSION_VALIDITY_CODE = _invert(_EXPANSION_VALIDITY)


def _enum_codes(key: str) -> dict[str, int]:
    from empyrean._empyrean_rs import _encounter_enum_names

    return _invert(_encounter_enum_names()[key])


_PLANE_REGION_CODE = _enum_codes("plane_region")
_DISC_REFUSAL_CODE = _enum_codes("disc_refusal")
_PLANE_STATE_CODE = _enum_codes("plane_state_point")


def _floats(table: Any, name: str) -> list[float]:
    """A float column as a list, a null as NaN."""
    return [math.nan if v is None else float(v) for v in table.column(name).to_pylist()]


def _ints(table: Any, name: str) -> list[int]:
    """A nullable count column as a list, a null as -1."""
    return [-1 if v is None else int(v) for v in table.column(name).to_pylist()]


def _coded(table: Any, name: str, codes: dict[str, int]) -> list[int]:
    """A label column as the engine's codes, a null as -1; a label with no
    code is refused."""
    out: list[int] = []
    for v in table.column(name).to_pylist():
        if v is None:
            out.append(-1)
        elif v in codes:
            out.append(codes[v])
        else:
            raise ValueError(f"{name}: no engine code for {v!r}")
    return out


def _kinds(table: Any, name: str) -> list[int]:
    """A covariance-kind label column as the engine's tag, a null as -1."""
    by_label = {k.value: c for k, c in KIND_TO_CODE.items()}
    out: list[int] = []
    for v in table.column(name).to_pylist():
        if v is None:
            out.append(-1)
        elif v in by_label:
            out.append(by_label[v])
        else:
            raise ValueError(f"{name}: no covariance kind tag for {v!r}")
    return out


# One entry per event type: the table, and for each flat column the table
# supplies, how. A flat column the type does not supply stays NaN / -1.
_Source = Callable[[Any], Sequence[float | int | str]]


def _col(name: str, kind: str = "f") -> _Source:
    if kind == "f":
        return lambda t: _floats(t, name)
    return lambda t: _ints(t, name)


_SPECS: dict[str, tuple[str, dict[str, _Source]]] = {
    "close_approach_start": (
        "close_approach_starts",
        {"distance_au": _col("distance_au"), "distance_km": _col("distance_km")},
    ),
    "close_approach_end": (
        "close_approach_ends",
        {"distance_au": _col("distance_au"), "distance_km": _col("distance_km")},
    ),
    "periapsis": (
        "periapses",
        {
            name: _col(name)
            for name in (
                "distance_au",
                "distance_km",
                "relative_velocity_au_day",
                "relative_x",
                "relative_y",
                "relative_z",
                "relative_vx",
                "relative_vy",
                "relative_vz",
            )
        },
    ),
    "impact": (
        "impacts",
        {
            "impact_latitude_deg": _col("latitude_deg"),
            "impact_longitude_deg": _col("longitude_deg"),
            "impact_altitude_km": _col("altitude_km"),
            "relative_velocity_au_day": _col("relative_velocity_au_day"),
        },
    ),
    "possible_impact": (
        "possible_impacts",
        {
            "distance_au": _col("miss_distance_au"),
            "distance_km": _col("miss_distance_km"),
            "effective_radius_au": _col("effective_radius_au"),
            "effective_radius_km": _col("effective_radius_km"),
            "sigma_distance_au": _col("sigma_distance_au"),
            "ip_linear": _col("ip_linear"),
            "relative_velocity_au_day": _col("relative_velocity_au_day"),
            "ip_second_order": _col("ip_second_order"),
            "nonlinearity": _col("nonlinearity"),
            "ip_agm": _col("ip_agm"),
            "ip_mc": _col("ip_mc"),
        },
    ),
    "atmospheric_entry": (
        "atmospheric_entries",
        {
            "distance_au": _col("distance_au"),
            "impact_altitude_km": _col("altitude_km"),
            "relative_velocity_au_day": _col("relative_velocity_au_day"),
            "impact_latitude_deg": _col("latitude_deg"),
            "impact_longitude_deg": _col("longitude_deg"),
        },
    ),
    "atmospheric_exit": ("atmospheric_exits", {"distance_au": _col("distance_au")}),
    "capture_start": (
        "capture_starts",
        {
            name: _col(name)
            for name in (
                "distance_au",
                "distance_km",
                "relative_velocity_au_day",
                "two_body_energy",
                "jacobi_constant",
                "jacobi_constant_sigma",
                "jacobi_constant_l1",
                "jacobi_constant_l2",
            )
        },
    ),
    "capture_end": (
        "capture_ends",
        {
            **{
                name: _col(name)
                for name in (
                    "distance_au",
                    "distance_km",
                    "relative_velocity_au_day",
                    "two_body_energy",
                    "jacobi_constant",
                    "jacobi_constant_sigma",
                    "jacobi_constant_l1",
                    "jacobi_constant_l2",
                )
            },
            "n_periapses": _col("n_periapses", "i"),
        },
    ),
    "shadow_entry": (
        "shadow_entries",
        {"shadow_fraction": _col("shadow_fraction"), "illumination": _col("illumination")},
    ),
    "shadow_exit": (
        "shadow_exits",
        {"shadow_fraction": _col("shadow_fraction"), "illumination": _col("illumination")},
    ),
    "covariance_regime_change": (
        "covariance_regime_changes",
        {
            "previous_kind": lambda t: _kinds(t, "previous_kind"),
            "regime_resolved_kind": lambda t: _kinds(t, "resolved_kind"),
            "kappa": _col("kappa"),
            "threshold_below": _col("threshold_below"),
            "threshold_above": _col("threshold_above"),
        },
    ),
    "surface_exit": (
        "surface_exits",
        {
            "impact_latitude_deg": _col("latitude_deg"),
            "impact_longitude_deg": _col("longitude_deg"),
            "impact_altitude_km": _col("altitude_km"),
            "relative_velocity_au_day": _col("relative_velocity_au_day"),
        },
    ),
    "sampled_contact_outside_encounters": (
        "sampled_contacts_outside_encounters",
        {
            **{
                name: _col(name)
                for name in (
                    "distance_au",
                    "distance_km",
                    "relative_velocity_au_day",
                    "relative_x",
                    "relative_y",
                    "relative_z",
                    "relative_vx",
                    "relative_vy",
                    "relative_vz",
                )
            },
            "contact_kind": lambda t: _coded(t, "contact_kind", _CONTACT_KIND_CODE),
            "sample_method": lambda t: _coded(t, "sample_method", _SAMPLE_METHOD_CODE),
            "member_index": _col("member_index", "i"),
            "drawn": _col("drawn", "i"),
            "unattributed_reason": lambda t: _coded(t, "reason", _UNATTRIBUTED_REASON_CODE),
            "reason_start_mjd_tdb": _col("reason_start_mjd_tdb"),
            "reason_end_mjd_tdb": _col("reason_end_mjd_tdb"),
        },
    ),
    "captured_at_epoch": (
        "captured_at_epochs",
        {
            "distance_au": _col("distance_au"),
            "distance_km": _col("distance_km"),
            "two_body_energy": _col("two_body_energy"),
        },
    ),
    "capture_episode": (
        "capture_episodes",
        {
            "end_epoch_mjd_tdb": _col("end_mjd_tdb"),
            "starts_captured": lambda t: [
                1 if v else 0 for v in t.column("starts_captured").to_pylist()
            ],
            "episode_method": lambda t: _kinds(t, "method"),
            "n_periapses": _col("n_periapses", "i"),
            "episode_status": lambda t: _coded(t, "probability_status", _EPISODE_STATUS_CODE),
            "episode_probability": _col("probability"),
            "episode_interval_lo": _col("interval_lo"),
            "episode_interval_hi": _col("interval_hi"),
            "contact_surface": lambda t: _coded(t, "contact_surface", _CONTACT_SURFACE_CODE),
            "sample_method": lambda t: _coded(t, "sample_method", _SAMPLE_METHOD_CODE),
            **{
                name: _col(name, "i")
                for name in (
                    "tally_impactors",
                    "tally_atmospheric_entries",
                    "tally_periapsis_misses",
                    "tally_wide_misses",
                    "tally_absorbed",
                    "tally_unresolved",
                    "tally_failed",
                    "tally_bound_to_body",
                    "tally_near_parabolic",
                    "drawn",
                )
            },
        },
    ),
    "capture_periapsis": (
        "capture_periapses",
        {
            "episode_start_mjd_tdb": _col("episode_start_mjd_tdb"),
            "distance_au": _col("distance_au"),
            "distance_km": _col("distance_km"),
            "periapsis_probability": _col("impact_probability"),
            "validity_kind": lambda t: _coded(t, "validity", _EXPANSION_VALIDITY_CODE),
            "validity_index": _col("validity_index"),
            "validity_bound": _col("validity_bound"),
        },
    ),
    "high_sensitivity": (
        "high_sensitivities",
        {"diagnostic_value": _col("sensitivity"), "diagnostic_threshold": _col("threshold")},
    ),
    "chaotic_region": (
        "chaotic_regions",
        {"diagnostic_value": _col("lyapunov_exponent"), "diagnostic_threshold": _col("threshold")},
    ),
    "high_nonlinearity": (
        "high_nonlinearities",
        {"diagnostic_value": _col("index"), "diagnostic_threshold": _col("threshold")},
    ),
    "keyhole": (
        "keyholes",
        {"diagnostic_value": _col("keyhole_metric"), "keyhole_width_km": _col("keyhole_width_km")},
    ),
    "bifurcation": ("bifurcations", {}),
    "nominal_encounter": (
        "nominal_encounters",
        {
            "distance_au": _col("distance_au"),
            "distance_km": _col("distance_km"),
            "periapsis_below_surface": lambda t: [
                1 if v else 0 for v in t.column("periapsis_below_surface").to_pylist()
            ],
            "plane_region": lambda t: _coded(t, "plane_region", _PLANE_REGION_CODE),
            "plane_disc_refusal": lambda t: _coded(t, "plane_disc_refusal", _DISC_REFUSAL_CODE),
            "plane_state_point": lambda t: _coded(t, "plane_state_point", _PLANE_STATE_CODE),
            **{
                name: _col(name)
                for name in (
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
                )
            },
        },
    ),
    "central_periapse": (
        "central_periapses",
        {"distance_au": _col("distance_au"), "distance_km": _col("distance_km")},
    ),
    "ephemeris_overlap": (
        "ephemeris_overlaps",
        {
            "distance_au": _col("position_delta_au"),
            "distance_km": _col("position_delta_km"),
            "relative_velocity_au_day": _col("velocity_delta_au_day"),
        },
    ),
}


def _events_to_flat(events: Events) -> dict[str, Any]:
    """The flat column dict of an :class:`Events`: one row per event, in
    ``Events.summary`` order.

    Raises
    ------
    ValueError
        If the summary and the per-type tables disagree (an event with no
        table row, or a table row with no event), or a label has no engine
        code. Nothing is dropped or defaulted.
    """
    summary = events.summary
    types = [str(t) for t in summary.event_type.to_pylist()]
    unknown = sorted(set(types) - set(_SPECS))
    if unknown:
        raise ValueError(f"events of types this build cannot write: {unknown}")

    n = len(types)
    flat: dict[str, Any] = {
        "orbit_ids": list(summary.orbit_id.to_pylist()),
        "event_types": types,
        "bodies": [""] * n,
        "object_ids": [v or "" for v in summary.object_id.to_pylist()],
        "epochs": np.asarray(summary.epochs.mjd_tdb(), dtype=np.float64),
        "detail": [""] * n,
        "capture_criterion": [""] * n,
    }
    for name in _FLOAT_COLUMNS:
        flat[name] = np.full(n, np.nan, dtype=np.float64)
    for name in _INT_COLUMNS:
        flat[name] = np.full(n, -1, dtype=np.int64)

    rows_of: dict[str, list[int]] = {t: [] for t in _SPECS}
    for i, t in enumerate(types):
        rows_of[t].append(i)

    for event_type, (attr, sources) in _SPECS.items():
        rows = rows_of[event_type]
        table = getattr(events, attr)
        if len(table) != len(rows):
            raise ValueError(
                f"events.{attr} holds {len(table)} rows but the summary lists "
                f"{len(rows)} {event_type!r} events"
            )
        if not rows:
            continue
        # The summary and the table list the same events, in the same order.
        for column in ("orbit_id",):
            if list(table.column(column).to_pylist()) != [flat["orbit_ids"][i] for i in rows]:
                raise ValueError(f"events.{attr} is not in the summary's order")
        if "body" in table.table.column_names:
            for i, b in zip(rows, table.column("body").to_pylist(), strict=True):
                flat["bodies"][i] = b or ""
        for key, source in sources.items():
            values = source(table)
            flat[key][rows] = values
        if event_type == "captured_at_epoch":
            for i, c in zip(rows, table.column("criterion").to_pylist(), strict=True):
                if c not in _CRITERION_TO_CODE:
                    raise ValueError(f"criterion: no engine code for {c!r}")
                flat["capture_criterion"][i] = c
        if event_type in ("bifurcation", "nominal_encounter"):
            for i, d in zip(rows, table.column("detail").to_pylist(), strict=True):
                flat["detail"][i] = d

    flat["body_naif_ids"] = np.asarray(
        [origin_to_naif(b) if b else -1 for b in flat["bodies"]], dtype=np.int64
    )
    return flat


def write_events_parquet(path: str, events: Events) -> None:
    """Write an :class:`Events` to parquet: every event, every field."""
    from empyrean._empyrean_rs import _write_events_parquet

    _write_events_parquet(path, _events_to_flat(events))


def write_events_json(path: str, events: Events) -> None:
    """Write an :class:`Events` to JSON: every event, every field."""
    from empyrean._empyrean_rs import _write_events_json

    _write_events_json(path, _events_to_flat(events))


def write_events_csv(path: str, events: Events) -> None:
    """Write an :class:`Events` to CSV: every event, every field."""
    from empyrean._empyrean_rs import _write_events_csv

    _write_events_csv(path, _events_to_flat(events))


def _flat_from_columns(columns: dict[str, list[Any]]) -> dict[str, Any]:
    """The flat dict from file columns (names as in the file)."""
    required = {
        "orbit_id",
        "object_id",
        "event_type",
        "body",
        "body_naif_id",
        "epoch_mjd_tdb",
        "detail",
        "capture_criterion",
        "resolved_kind",
        *_FLOAT_COLUMNS,
        *_INT_COLUMNS,
    } - {"regime_resolved_kind"}
    missing = sorted(required - set(columns))
    if missing:
        raise ValueError(
            f"not an events file this version wrote: it has no {missing} column(s) "
            "(a file from an older version lacks object_id and the payload columns)"
        )
    n = len(columns["orbit_id"])
    flat: dict[str, Any] = {}
    for col, values in columns.items():
        key = _FILE_TO_FLAT.get(col, col)
        if col in _STRING_COLUMNS:
            flat[key] = ["" if v is None else str(v) for v in values]
        elif col == "capture_criterion":
            flat[key] = [_CRITERION_BY_CODE[int(v)] for v in values]
        elif col in _FLOAT_COLUMNS or col == "epoch_mjd_tdb":
            flat[key] = np.asarray([math.nan if v is None else v for v in values], dtype=np.float64)
        else:
            flat[key] = np.asarray([-1 if v is None else int(v) for v in values], dtype=np.int64)
    if n == 0:
        for key in flat:
            flat[key] = flat[key][:0]
    return flat


def _events_from_columns(columns: dict[str, list[Any]], scale: str) -> Events:
    flat = _flat_from_columns(columns)
    return _build_events({"events": flat}, scale)


def read_events_parquet(path: str, scale: str = "tdb") -> Events:
    """Read an events parquet file written by :func:`write_events_parquet`
    (or by the Rust, C or command-line writers) into an :class:`Events`.

    Parameters
    ----------
    path : str
        The file.
    scale : str
        Time scale of the epochs in the returned tables. The file holds
        MJD TDB; default ``"tdb"``.

    Raises
    ------
    ValueError
        If the file lacks a column this version writes, or holds an event
        type or code this build has no name for.
    """
    table: pa.Table = pq.read_table(path)
    return _events_from_columns({n: table.column(n).to_pylist() for n in table.column_names}, scale)


def read_events_json(path: str, scale: str = "tdb") -> Events:
    """Read an events JSON file; see :func:`read_events_parquet`."""
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    names = list(rows[0].keys()) if rows else []
    return _events_from_columns({n: [r[n] for r in rows] for n in names}, scale)


def read_events_csv(path: str, scale: str = "tdb") -> Events:
    """Read an events CSV file; see :func:`read_events_parquet`."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        names = list(reader.fieldnames or [])
    columns: dict[str, list[Any]] = {}
    for n in names:
        if n in _STRING_COLUMNS:
            columns[n] = [r[n] for r in rows]
        elif n in _FLOAT_COLUMNS or n == "epoch_mjd_tdb":
            columns[n] = [float(r[n]) for r in rows]
        else:
            columns[n] = [int(float(r[n])) for r in rows]
    return _events_from_columns(columns, scale)
