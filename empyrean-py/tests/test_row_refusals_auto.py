"""A row ``Auto`` withheld is a refusal of its own, with the row's epoch and no body.

``Auto`` withholds a row when it found the row's covariance untrustworthy and could fly no
Monte Carlo run to replace it. Such a row is reachable only when a Monte Carlo run cannot be
flown, so the table is built here from the dicts the extension emits.
"""

from __future__ import annotations

from empyrean.propagation.row_refusals import RowRefusals, build_row_refusals


def test_a_row_auto_withheld_reads_back_with_no_body() -> None:
    rows = [
        {
            "orbit_id": "A",
            "orbit_index": 0,
            "row_index": 2,
            "refusal": "auto_monte_carlo_unavailable",
            "event_epoch_mjd_tdb": 60123.5,
        },
        {
            "orbit_id": "B",
            "orbit_index": 1,
            "row_index": 5,
            "refusal": "past_nominal_impact",
            "event_epoch_mjd_tdb": 60100.25,
            "body": "Earth",
        },
    ]
    table = build_row_refusals(rows)
    assert isinstance(table, RowRefusals)
    assert table.refusal.to_pylist() == ["auto_monte_carlo_unavailable", "past_nominal_impact"]
    assert table.body.to_pylist() == [None, "Earth"]
    assert table.event_epoch_mjd_tdb.to_pylist() == [60123.5, 60100.25]
    assert table.component.to_pylist() == [None, None]
