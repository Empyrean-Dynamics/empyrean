"""A fit that warns, or whose initial-orbit window held more than one
solution, says so on the result.

The double-solution arc is the engine's own ambiguous case: three single
rows on three nights fit the true orbit and a second root equally well, and
four later rows let the whole arc settle it, so the second candidate is flown
and published as the same solution.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from empyrean import (
    AlternateSolution,
    ODWarning,
    Origin,
    OriginPolicy,
    OriginPolicyMode,
    determine,
    read_ades,
    refine,
)
from empyrean.od.determine import _build_alternate_solutions
from empyrean.od.result import IODConfig, ODConfig
from empyrean.propagation.config import UncertaintyMethod

FIXTURES = Path(__file__).parent.parent.parent / "empyrean-c" / "tests" / "fixtures"


def _fit(name: str, config: ODConfig):
    optical, _radar = read_ades(FIXTURES / name)
    results = determine(optical, config=config)
    assert len(results) == 1
    return results, results.single()


def _double_config() -> ODConfig:
    return ODConfig(
        uncertainty_method=UncertaintyMethod.AUTO,
        origin=OriginPolicy(mode=OriginPolicyMode.EXPLICIT, origin=Origin.SUN),
        iod=IODConfig(max_iod_arc_days=2.5),
    )


def test_an_auto_request_reports_its_resolution_as_a_typed_warning():
    _results, fit = _fit("433_eros.psv", ODConfig(uncertainty_method=UncertaintyMethod.AUTO))
    assert len(fit.warnings) == 1
    assert len(fit.od_warnings) == len(fit.warnings)
    w = fit.od_warnings[0]
    assert isinstance(w, ODWarning)
    assert w.kind == "auto_uncertainty_resolved_to_first_order"
    assert w.message == fit.warnings[0]
    # Fields that do not apply to the kind are None, never zero.
    assert w.count is None and w.slot is None and w.threshold is None


def test_a_fit_with_nothing_to_say_looked_for_alternates_and_found_none():
    _results, fit = _fit("433_eros.psv", ODConfig())
    assert fit.warnings == [] and fit.od_warnings == []
    # [] is "looked, found none"; None would be "did not look".
    assert fit.alternate_solutions == []


def test_the_other_solution_of_a_double_solution_arc_is_published():
    _results, fit = _fit("double_solution.psv", _double_config())
    assert fit.alternate_solutions is not None
    assert len(fit.alternate_solutions) == 1
    alt = fit.alternate_solutions[0]
    assert isinstance(alt, AlternateSolution)
    assert alt.candidate == 1
    assert alt.outcome == "same_solution"
    assert alt.distance2 is not None and 0.0 < alt.distance2 <= 1.0e-4
    assert alt.delta_chi2 is None and alt.fit is None and alt.message is None


def test_the_fit_summary_counts_what_the_fit_said():
    results, _ = _fit("double_solution.psv", _double_config())
    row = results.summary.table.to_pylist()[0]
    assert row["n_warnings"] == 1
    assert "Auto resolved to the first-order fit" in row["warnings"]
    assert row["n_alternate_solutions"] == 1


def test_a_failed_object_has_no_warning_count():
    # Two rows cannot determine an initial orbit.
    optical, _ = read_ades(FIXTURES / "double_solution.psv")
    two = optical[:2]
    results = determine(two, config=_double_config())
    row = results.summary.table.to_pylist()[0]
    assert row["status"] == "failed"
    assert row["n_warnings"] is None and row["warnings"] is None
    assert row["n_alternate_solutions"] is None


def test_refine_does_not_look_for_alternates_and_says_so():
    optical, _ = read_ades(FIXTURES / "433_eros.psv")
    fit = determine(optical).single()
    refined = refine(fit.orbit, optical)
    assert refined.alternate_solutions is None


def test_the_alternate_decoder_keeps_every_outcome_and_refuses_a_missing_fit():
    got = _build_alternate_solutions(
        [
            {"candidate": 2, "outcome": "same_solution", "distance2": 3.0e-5},
            {"candidate": 5, "outcome": "refused", "message": "m", "error": "NotCartesian"},
            {"candidate": 6, "outcome": "unrecognized"},
        ]
    )
    assert got is not None
    assert [a.outcome for a in got] == ["same_solution", "refused", "unrecognized"]
    assert got[1].message == "m" and got[1].error == "NotCartesian"
    assert math.isclose(got[0].distance2 or 0.0, 3.0e-5)
    assert _build_alternate_solutions(None) is None
    # A delivered alternate without its fit is a defect of the producer.
    with pytest.raises(KeyError):
        _build_alternate_solutions([{"candidate": 1, "outcome": "delivered", "delta_chi2": 1.0}])
