"""Rows whose covariance the engine refused.

A propagated state row can be delivered while its covariance is not: the row
lies past the nominal's own surface impact, before its backward-leg egress,
past a Gaussian-mixture split one of whose captured components struck the body,
or ``Auto`` withheld it: it found the row's covariance untrustworthy and could
fly no Monte Carlo run to replace it (the engine's reason is in ``warnings``).
The engine says so per row and the other rows of the batch, and the other
orbits, are untouched. :class:`RowRefusals` carries one row per refused state
row; the covariance of that row in ``states`` is null and nothing stands in
for it. A run that refused no row has an empty table.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
import quivr as qv

from empyrean._tables import empty_table


class RowRefusals(qv.Table):
    """One row per state row whose covariance the engine refused."""

    orbit_id = qv.LargeStringColumn()
    orbit_index = qv.Int64Column()
    # The row's position in the result's ``states`` table.
    row_index = qv.Int64Column()
    # ``"past_nominal_impact"``, ``"before_nominal_egress"``,
    # ``"past_struck_component"`` or ``"auto_monte_carlo_unavailable"``.
    refusal = qv.LargeStringColumn()
    # The nominal's impact or egress epoch, the epoch of the split whose
    # component struck, or the withheld row's own epoch (MJD TDB), and the body
    # (null for ``"auto_monte_carlo_unavailable"``, which names no body).
    event_epoch_mjd_tdb = qv.Float64Column()
    body = qv.LargeStringColumn(nullable=True)
    # For ``"past_struck_component"``: the struck component's position in the
    # split and its periapsis altitude above the solid surface (km, negative
    # below it). Null for the other refusals.
    component = qv.Int64Column(nullable=True)
    periapsis_altitude_km = qv.Float64Column(nullable=True)


def build_row_refusals(rows: list[dict[str, Any]]) -> RowRefusals:
    """Build :class:`RowRefusals` from the extension's list of per-row dicts."""
    if not rows:
        return empty_table(RowRefusals)
    known = set(RowRefusals.schema.names)
    for r in rows:
        extra = set(r) - known
        if extra:
            raise ValueError(
                f"the extension returned row-refusal field(s) {sorted(extra)} that "
                "RowRefusals has no column for"
            )
    columns = {
        f.name: pa.array([r.get(f.name) for r in rows], type=f.type) for f in RowRefusals.schema
    }
    return RowRefusals.from_pyarrow(pa.table(columns, schema=RowRefusals.schema))
