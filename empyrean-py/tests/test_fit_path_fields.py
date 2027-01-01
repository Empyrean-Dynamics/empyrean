"""The path a fit took, on the result and in the summary table.

The comet-like synthetic arc (``synng_marsden.psv``) runs the two-law
comparison, delivers the wider fit through the arc-truncation escalation and
keeps the other law's fit; the 1960 timing arc has no non-gravitational model,
so every value that needs one is None. A rescue or a ladder merge needs an arc
the fixtures do not hold: those two are covered by the C-layer unit tests that
fill the engine's struct and read it back through each layer.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from empyrean import (
    ArcTruncationOutcome,
    NonGravModelSource,
    NonGravModelVerdict,
    ObservationFamily,
    determine,
    read_ades,
)
from empyrean.od.result import ODConfig

FIXTURES = Path(__file__).parent.parent.parent / "empyrean-c" / "tests" / "fixtures"


@pytest.fixture(scope="module")
def marsden():
    optical, _radar = read_ades(FIXTURES / "synng_marsden.psv")
    results = determine(optical, config=ODConfig())
    return results, results.single()


@pytest.fixture(scope="module")
def timing():
    optical, _radar = read_ades(FIXTURES / "syn1960_timing.psv")
    results = determine(optical, config=ODConfig(fit_station_biases=True))
    return results, results.single()


def test_a_comet_fit_names_where_its_law_came_from(marsden):
    _results, fit = marsden
    assert fit.non_grav_model_source is NonGravModelSource.FIT_COMPARISON
    assert fit.non_grav_model_source.value == "fit_comparison"
    cmp = fit.non_grav_model_comparison
    assert cmp is not None
    assert isinstance(cmp.verdict, NonGravModelVerdict)
    assert cmp.reason is None, "a scored verdict has no reason"
    assert cmp.summed_scaled_difference is not None
    assert cmp.threshold > 0.0
    assert [f.family for f in cmp.families] == [ObservationFamily.OPTICAL]
    optical = cmp.families[0]
    assert optical.row_count == 75
    assert optical.inverse_square_chi2 > 0.0 and optical.water_ice_chi2 > 0.0


def test_a_comet_fit_reports_its_truncation_escalation(marsden):
    _results, fit = marsden
    t = fit.truncation_escalation
    assert t is not None
    assert t.triggered and t.outcome is ArcTruncationOutcome.DELIVERED
    assert t.structural_fraction > t.structural_fraction_threshold
    assert t.structural_fraction_after == 0.0, "a real zero, not an absent value"
    assert t.message is None


def test_a_comet_fit_keeps_the_other_laws_fit(marsden):
    _results, fit = marsden
    alt = fit.alternate_law_fit
    assert alt is not None
    assert alt.alternate_law_fit is None, "the alternate is never given an alternate"
    assert len(alt.observations) == len(fit.observations)
    assert fit.gn_rescues == 0, "zero is a count, not an absence"
    assert fit.ladder_merges == []


def test_a_fit_with_no_model_has_none_of_the_model_values(timing):
    _results, fit = timing
    assert fit.non_grav_model_source is None
    assert fit.non_grav_model_comparison is None
    assert fit.alternate_law_fit is None
    assert fit.truncation_escalation is not None
    assert fit.truncation_escalation.outcome is ArcTruncationOutcome.NOT_TRIGGERED
    assert fit.truncation_escalation.structural_fraction_after is None


def test_the_summary_table_carries_the_path(marsden, timing):
    row = marsden[0].summary
    assert row.non_grav_model_source.to_pylist() == ["fit_comparison"]
    assert row.non_grav_model_comparison.to_pylist() == [
        marsden[1].non_grav_model_comparison.verdict.value
    ]
    detail = json.loads(row.non_grav_model_comparison_detail.to_pylist()[0])
    assert len(detail["families"]) == 1
    assert row.gn_rescues.to_pylist() == [0]
    assert row.n_ladder_merges.to_pylist() == [0]
    assert row.truncation_escalation.to_pylist() == ["delivered"]
    assert row.alternate_law_fit.to_pylist()[0] is not None

    absent = timing[0].summary
    assert absent.non_grav_model_source.to_pylist() == [None]
    assert absent.non_grav_model_comparison.to_pylist() == [None]
    assert absent.alternate_law_fit.to_pylist() == [None]
    assert absent.truncation_escalation.to_pylist() == ["not_triggered"]
