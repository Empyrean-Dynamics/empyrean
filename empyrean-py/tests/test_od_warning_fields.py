"""The fit warnings added with the final engine carry their fields by name."""

from __future__ import annotations

import dataclasses

from empyrean.od.result import ODWarning


def test_the_prior_used_untested_warning_carries_its_fields() -> None:
    w = ODWarning(
        kind="prior_used_untested",
        message="the supplied prior was used and could not be tested",
        orbit_id="o1",
        group_index=3,
        axes_without_prior=["A2", "thrust[0].x"],
    )
    assert (w.orbit_id, w.group_index, w.axes_without_prior) == ("o1", 3, ["A2", "thrust[0].x"])
    assert str(w) == w.message


def test_the_radar_missing_force_warning_says_whether_a_refine_raised_it() -> None:
    fields = {f.name for f in dataclasses.fields(ODWarning)}
    assert {"refine", "axes_without_prior", "chi2_every_row_in", "bar_every_row_in"} <= fields
    w = ODWarning(
        kind="radar_removals_could_be_missing_force",
        message="m",
        row_ids=["r1"],
        tracks=2,
        chi2_every_row_in=21.0,
        bar_every_row_in=9.2,
        refine=True,
    )
    assert w.refine is True
    assert ODWarning(kind="unrecognized", message="m").refine is None
