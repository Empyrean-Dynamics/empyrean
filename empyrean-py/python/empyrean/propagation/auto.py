"""What ``UncertaintyMethod.AUTO`` chose, per orbit and per row.

``Auto`` takes no configuration: the engine decides, for each orbit, whether
the close-approach gate opened and how the second pass ran, which windows it
escalated and to which rung, and which delivered rows it condemned and climbed
to a Monte Carlo run; and for each row, which base rung it carried and what
climbed it. These flat quivr tables say so, beside the covariance each row
delivers:

* :class:`AutoDecisions`, one row per orbit that ran ``Auto``.
* :class:`AutoWindows`, one row per close-approach window of those orbits.
* :class:`AutoRowBases`, one row per delivered state row of those orbits.

A value the engine did not form is null, never zero. A run that did not use
``Auto`` has empty tables.

An impact-probability or B-plane call (:func:`empyrean.compute_impact_probabilities`,
:func:`empyrean.compute_b_planes`) delivers the same three tables, one set of
rows for each of its methods that was ``Auto``: the ``method`` column names the
method of each row (``"auto"``), and the rows of one method run in input-orbit
order. In a propagation result ``method`` is null, since the run has one method,
and ``AutoRowBases.row_index`` is the row's position in ``states``; in an impact
or B-plane result there is no ``states`` table, so it is null and the one row of
each orbit is its row.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
import quivr as qv

from empyrean._tables import empty_table
from empyrean.orbits.joint import ExpansionIndex


class AutoDecisions(qv.Table):
    """One row per input orbit that ran ``Auto``: what the engine decided."""

    orbit_id = qv.LargeStringColumn()
    orbit_index = qv.Int64Column()
    # The method whose run made the decision (``"auto"``) in an impact or B-plane
    # result; null in a propagation result.
    method = qv.LargeStringColumn(nullable=True)
    # The gate. Null on a generation seam without the close-approach ladder.
    gate_threshold = qv.Float64Column(nullable=True)
    gate_max_ip_linear = qv.Float64Column(nullable=True)
    gate_n_withheld_ip = qv.Int64Column(nullable=True)
    gate_opened = qv.BooleanColumn(nullable=True)
    # ``"not_run"``, ``"windowed"`` or ``"whole_arc"``.
    pass2 = qv.LargeStringColumn(nullable=True)
    # Why the whole arc was re-flown; null unless ``pass2`` is ``"whole_arc"``.
    whole_arc_reason = qv.LargeStringColumn(nullable=True)
    # Delivered rows the certification condemned.
    n_rows_condemned = qv.Int64Column()
    # The Monte Carlo run the condemned rows climbed to; null when none was flown.
    mc_seed = qv.UInt64Column(nullable=True)
    mc_n = qv.Int64Column(nullable=True)
    mc_n_runs = qv.Int64Column(nullable=True)
    mc_member_flights = qv.Int64Column(nullable=True)
    mc_achieved = qv.Float64Column(nullable=True)
    mc_tolerance = qv.Float64Column(nullable=True)
    mc_converged = qv.BooleanColumn(nullable=True)
    # ``"forward"``, ``"backward"`` or ``"both"``.
    mc_legs = qv.LargeStringColumn(nullable=True)


class AutoWindows(qv.Table):
    """One row per close-approach window of an ``Auto`` orbit, in epoch order."""

    orbit_id = qv.LargeStringColumn()
    orbit_index = qv.Int64Column()
    # As :attr:`AutoDecisions.method`.
    method = qv.LargeStringColumn(nullable=True)
    window_index = qv.Int64Column()
    body = qv.LargeStringColumn(nullable=True)
    start_mjd_tdb = qv.Float64Column()
    end_mjd_tdb = qv.Float64Column()
    max_ip_linear = qv.Float64Column(nullable=True)
    kappa_d = qv.Float64Column(nullable=True)
    # ``"parent_split"``, ``"ip_weighted"``, ``"no_record"`` or ``"not_computed"``.
    kappa_source = qv.LargeStringColumn()
    # The covariance kind the window's index resolved to, and the one its rows
    # delivered before certification.
    resolved = qv.LargeStringColumn()
    delivered = qv.LargeStringColumn()


class AutoRowBases(qv.Table):
    """One row per delivered state row of an ``Auto`` orbit: why it carries
    the rung it does."""

    orbit_id = qv.LargeStringColumn()
    orbit_index = qv.Int64Column()
    # As :attr:`AutoDecisions.method`.
    method = qv.LargeStringColumn(nullable=True)
    # The row's position in a propagation result's ``states`` table; null in an
    # impact or B-plane result, which has none.
    row_index = qv.Int64Column(nullable=True)
    # ``"gate_closed"``, ``"outside_every_window"``, ``"inside_window"``,
    # ``"after_split"`` or ``"seam_without_ladder"``.
    base = qv.LargeStringColumn()
    # The orbit's ``window_index`` the row lies in; null when it lies in none.
    window_index = qv.Int64Column(nullable=True)
    # What climbed the row to Monte Carlo: ``"row_verdict"``,
    # ``"component_verdict"``, ``"rows_past_possible_destruction"`` or
    # ``"destruction_probability_not_measured"``; null when the row was certified.
    climb = qv.LargeStringColumn(nullable=True)
    # For a component verdict: the component's position in the row's mixture
    # and its own index (verdict, kind and values as on a packed joint).
    climb_component = qv.Int64Column(nullable=True)
    climb_index_verdict = qv.LargeStringColumn(nullable=True)
    climb_index_kind = qv.LargeStringColumn(nullable=True)
    climb_index_first = qv.Float64Column(nullable=True)
    climb_index_second = qv.Float64Column(nullable=True)
    # For ``"rows_past_possible_destruction"``: the latest encounter past the row (MJD
    # TDB), the body encountered and the destruction probability there.
    climb_encounter_epoch_mjd_tdb = qv.Float64Column(nullable=True)
    climb_body = qv.LargeStringColumn(nullable=True)
    climb_destruction_probability = qv.Float64Column(nullable=True)
    # The bound the climb was decided on, over every perigee of a capture; equal to
    # ``climb_destruction_probability`` unless the object is captured, or an
    # encounter's target-plane covariance is stretched so far that its determinant
    # is rounding error and the bound also covers the minor axis the rounding
    # hides. Null where it is.
    climb_destruction_probability_upper = qv.Float64Column(nullable=True)

    def climb_index(self, i: int) -> ExpansionIndex | None:
        """Row ``i``'s uncertified component's index, or ``None``."""
        verdict = self.climb_index_verdict[i].as_py()
        if verdict is None:
            return None
        return ExpansionIndex(
            verdict=str(verdict),
            kind=self.climb_index_kind[i].as_py(),
            first=self.climb_index_first[i].as_py(),
            second=self.climb_index_second[i].as_py(),
        )


def _table(cls: Any, rows: list[dict[str, Any]]) -> Any:
    if not rows:
        return empty_table(cls)
    known = set(cls.schema.names)
    for r in rows:
        extra = set(r) - known
        if extra:
            raise ValueError(
                f"the extension returned Auto field(s) {sorted(extra)} that "
                f"{cls.__name__} has no column for"
            )
    columns = {f.name: pa.array([r.get(f.name) for r in rows], type=f.type) for f in cls.schema}
    return cls.from_pyarrow(pa.table(columns, schema=cls.schema))


def build_auto(
    auto: dict[str, Any],
) -> tuple[AutoDecisions, AutoWindows, AutoRowBases]:
    """Build the three tables from the extension's ``auto`` sub-dict (lists of
    per-record dicts: ``decisions``, ``windows``, ``row_bases``)."""
    return (
        _table(AutoDecisions, auto["decisions"]),
        _table(AutoWindows, auto["windows"]),
        _table(AutoRowBases, auto["row_bases"]),
    )
