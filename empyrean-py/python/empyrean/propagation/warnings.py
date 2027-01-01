"""Typed propagation and ephemeris warnings.

The engine reports non-fatal conditions per run: a covariance withheld from
a row, a Monte Carlo run below its ensemble floor, an Earth-orientation
fallback, an Auto request that climbed to a richer method. Each is a
*typed* warning: a stable ``kind``, the orbit it names, the numbers it
carries, and the engine's own ``message``. This module surfaces them as one
flat quivr table, :class:`PropagationWarnings`, shared by
:class:`~empyrean.propagation.result.PropagationResult`,
:class:`~empyrean.ephemeris.result.EphemerisResult` and the transforms.

The table is flat: one row per warning, in the engine's order, with one
nullable column per field any kind carries. A column that does not apply to
a row's ``kind`` is null, never zero. A kind this build does not know arrives
as ``kind == "unrecognized"`` with its ``message``, never dropped.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
import quivr as qv

from empyrean._tables import empty_table


class PropagationWarnings(qv.Table):
    """One row per warning, in the engine's order.

    ``kind`` is the stable snake_case name of the warning and ``message`` the
    engine's own text. Every other column is the kind's own field (null where
    the kind does not carry it). Epoch columns are MJD TDB; ``orbit_id``
    names the orbit the warning is about (null for a run-level warning).
    """

    # The stable snake_case name of the warning, and the engine's message.
    message = qv.LargeStringColumn()
    achieved = qv.Float64Column(nullable=True)
    active_width = qv.Int64Column(nullable=True)
    applied_trigger_epoch_mjd_tdb = qv.Float64Column(nullable=True)
    body = qv.LargeStringColumn(nullable=True)
    body_naif_id = qv.Int64Column(nullable=True)
    body_name = qv.LargeStringColumn(nullable=True)
    bound_rad = qv.Float64Column(nullable=True)
    bpc_loaded = qv.BooleanColumn(nullable=True)
    cache_owner_orbit_id = qv.LargeStringColumn(nullable=True)
    clamped_count = qv.Int64Column(nullable=True)
    context = qv.LargeStringColumn(nullable=True)
    declared_covariance_dropped = qv.BooleanColumn(nullable=True)
    delta_len = qv.Int64Column(nullable=True)
    depth = qv.Int64Column(nullable=True)
    egress_epoch_mjd_tdb = qv.Float64Column(nullable=True)
    encounter_epoch_mjd_tdb = qv.Float64Column(nullable=True)
    entropy_split_indicated = qv.BooleanColumn(nullable=True)
    entry_point = qv.LargeStringColumn(nullable=True)
    epoch_mjd_tdb = qv.Float64Column(nullable=True)
    estimated_axes = qv.Int64Column(nullable=True)
    event = qv.LargeStringColumn(nullable=True)
    event_epoch_mjd_tdb = qv.Float64Column(nullable=True)
    exit = qv.LargeStringColumn(nullable=True)
    expected_chain_len = qv.Int64Column(nullable=True)
    failed = qv.Int64Column(nullable=True)
    failed_member_indices = qv.LargeListColumn(pa.int64(), nullable=True)
    failed_member_reasons = qv.LargeListColumn(pa.large_string(), nullable=True)
    failed_node_indices = qv.LargeListColumn(pa.int64(), nullable=True)
    failed_node_reasons = qv.LargeListColumn(pa.large_string(), nullable=True)
    first_epoch_mjd_tdb = qv.Float64Column(nullable=True)
    floor = qv.Int64Column(nullable=True)
    frame_id = qv.Int64Column(nullable=True)
    from_frame = qv.LargeStringColumn(nullable=True)
    geocentric_radius_km = qv.Float64Column(nullable=True)
    got_kinds_len = qv.Int64Column(nullable=True)
    handed_in_width = qv.Int64Column(nullable=True)
    impact_epoch_mjd_tdb = qv.Float64Column(nullable=True)
    kind = qv.LargeStringColumn()
    last_distance_km = qv.Float64Column(nullable=True)
    last_epoch_mjd_tdb = qv.Float64Column(nullable=True)
    destruction_probability = qv.Float64Column(nullable=True)
    destruction_probability_upper = qv.Float64Column(nullable=True)
    leg_end_mjd_tdb = qv.Float64Column(nullable=True)
    max_separation_rad = qv.Float64Column(nullable=True)
    member_index = qv.Int64Column(nullable=True)
    members_kept = qv.Int64Column(nullable=True)
    members_removed = qv.Int64Column(nullable=True)
    method = qv.LargeStringColumn(nullable=True)
    min_correlation_eigenvalue = qv.Float64Column(nullable=True)
    n = qv.Int64Column(nullable=True)
    n_close_approaches = qv.Int64Column(nullable=True)
    n_encounter_spans = qv.Int64Column(nullable=True)
    n_events = qv.Int64Column(nullable=True)
    n_nodes = qv.Int64Column(nullable=True)
    n_perigees = qv.Int64Column(nullable=True)
    n_rows = qv.Int64Column(nullable=True)
    n_samples = qv.Int64Column(nullable=True)
    n_steps = qv.Int64Column(nullable=True)
    n_suppressed_close_approaches = qv.Int64Column(nullable=True)
    neighbour_t_ca_mjd_tdb = qv.Float64Column(nullable=True)
    nodes_delivered = qv.Int64Column(nullable=True)
    nodes_expected = qv.Int64Column(nullable=True)
    nodes_failed = qv.Int64Column(nullable=True)
    nodes_impacted = qv.Int64Column(nullable=True)
    nominal_miss_distance_km = qv.Float64Column(nullable=True)
    note = qv.LargeStringColumn(nullable=True)
    numerical_rank = qv.Int64Column(nullable=True)
    onset_epoch_mjd_tdb = qv.Float64Column(nullable=True)
    obs_code = qv.LargeStringColumn(nullable=True)
    obs_index = qv.Int64Column(nullable=True)
    orbit_id = qv.LargeStringColumn(nullable=True)
    raised_by_method = qv.LargeStringColumn(nullable=True)
    reason = qv.LargeStringColumn(nullable=True)
    refusal = qv.LargeStringColumn(nullable=True)
    refusal_axis = qv.Int64Column(nullable=True)
    refusal_detail = qv.LargeStringColumn(nullable=True)
    refusal_epoch_mjd_tdb = qv.Float64Column(nullable=True)
    refusal_epochs_mjd_tdb = qv.LargeListColumn(pa.float64(), nullable=True)
    refusal_n_components_total = qv.Int64Column(nullable=True)
    refusal_n_curvature_refused = qv.Int64Column(nullable=True)
    refusal_n_failed = qv.Int64Column(nullable=True)
    refusal_n_sky_linearization_refused = qv.Int64Column(nullable=True)
    refusal_value = qv.Float64Column(nullable=True)
    refused_leaves = qv.Int64Column(nullable=True)
    refused_weight = qv.Float64Column(nullable=True)
    residual = qv.Float64Column(nullable=True)
    resolved = qv.Int64Column(nullable=True)
    row_index = qv.Int64Column(nullable=True)
    sample_count = qv.Int64Column(nullable=True)
    samples_delivered = qv.Int64Column(nullable=True)
    samples_expected = qv.Int64Column(nullable=True)
    samples_failed = qv.Int64Column(nullable=True)
    samples_impacted = qv.Int64Column(nullable=True)
    samples_survived = qv.Int64Column(nullable=True)
    samples_with_close_approaches = qv.Int64Column(nullable=True)
    samples_with_contacts = qv.Int64Column(nullable=True)
    segment_end_mjd_tdb = qv.Float64Column(nullable=True)
    segment_start_mjd_tdb = qv.Float64Column(nullable=True)
    shift = qv.LargeListColumn(pa.float64(), nullable=True)
    sigma_t_days = qv.Float64Column(nullable=True)
    site_band_km_hi = qv.Float64Column(nullable=True)
    site_band_km_lo = qv.Float64Column(nullable=True)
    solved_width = qv.Int64Column(nullable=True)
    split_criterion = qv.Float64Column(nullable=True)
    t_ca_mjd_tdb = qv.Float64Column(nullable=True)
    t_entry_mjd_tdb = qv.Float64Column(nullable=True)
    threshold_radii = qv.Float64Column(nullable=True)
    to_frame = qv.LargeStringColumn(nullable=True)
    tolerance = qv.Float64Column(nullable=True)
    total = qv.Int64Column(nullable=True)
    total_leaves = qv.Int64Column(nullable=True)
    trajectory_declares_joint = qv.BooleanColumn(nullable=True)
    trajectory_solved_width = qv.Int64Column(nullable=True)
    unresolved = qv.Int64Column(nullable=True)
    worst_epoch_mjd_tdb = qv.Float64Column(nullable=True)
    worst_error_over_epsilon = qv.Float64Column(nullable=True)

    def for_orbit(self, orbit_id: str) -> PropagationWarnings:
        """The warnings that name ``orbit_id``, in the engine's order."""
        return self.select("orbit_id", orbit_id)

    def of_kind(self, kind: str) -> PropagationWarnings:
        """The warnings of one ``kind`` (for example ``"covariance_withheld"``)."""
        return self.select("kind", kind)


_COLUMNS: tuple[str, ...] = tuple(
    f for f in PropagationWarnings.schema.names if f not in ("kind", "message")
)


def build_propagation_warnings(warnings: list[dict[str, Any]]) -> PropagationWarnings:
    """Build a :class:`PropagationWarnings` table from the extension's list
    of per-warning dicts.

    A key a dict omits is a field the kind does not carry: it becomes a null.
    A key the table has no column for is refused by name rather than dropped.
    """
    if not warnings:
        return empty_table(PropagationWarnings)
    known = set(PropagationWarnings.schema.names)
    for w in warnings:
        extra = set(w) - known
        if extra:
            raise ValueError(
                f"the extension returned warning field(s) {sorted(extra)} that "
                "PropagationWarnings has no column for"
            )
    columns: dict[str, Any] = {}
    for field in PropagationWarnings.schema:
        values = [w.get(field.name) for w in warnings]
        columns[field.name] = pa.array(values, type=field.type)
    return PropagationWarnings.from_pyarrow(pa.table(columns, schema=PropagationWarnings.schema))
