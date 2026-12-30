"""The fit's own record of how it decided: the judgement of a wider
(non-gravitational) fit, the geodesic declines, the removal schedule, the
prior outcome, the nuisance covariance and the TT minus UT1 window offsets.

The two fixtures are synthetic arcs from the distribution's own ephemeris
generator: a comet-like orbit whose truth carries a radial non-gravitational
term, and two stations observing in 1960-1961, below the Earth-orientation
floor, where UT1 comes from a model and the fit solves window offsets.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from empyrean import (
    GeodesicDecline,
    NonGravSignificanceTest,
    NuisanceColumnKind,
    NuisanceUnit,
    OffsetConditioning,
    PriorOutcome,
    determine,
    read_ades,
)
from empyrean.od.determine import _build_fit_record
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


def test_a_judged_wider_fit_reports_its_test(marsden):
    _results, fit = marsden
    s = fit.non_grav_significance
    assert s is not None, "the Marsden arc was judged"
    assert s.test is NonGravSignificanceTest.CAPPED_LIKELIHOOD_RATIO
    assert s.delivered and s.unscored is None and s.unscored_message is None
    assert s.statistic is not None and s.critical is not None and s.statistic > s.critical > 0
    assert s.coefficients == 3 and s.rows == 75
    # A value the engine did not form is None, never zero: no radar rows here.
    assert s.radar_scale is None
    assert s.coefficient_snr[0] is not None and s.coefficient_snr[0] > 10.0
    assert s.narrow_score is not None and s.wide_score is not None
    assert s.narrow_score > s.wide_score


def test_a_state_only_fit_judged_nothing(timing):
    _results, fit = timing
    assert fit.non_grav_significance is None
    assert fit.prior_outcome is PriorOutcome.UNUSED


def test_the_declines_the_schedule_and_the_prior_are_typed(marsden):
    _results, fit = marsden
    d = fit.geodesic_declines
    # The count and the last reason arrive together: a last reason exactly when
    # a trial declined. (The default fit of this arc declines none; a fit that
    # does is read in the raw C test and the synthetic reads below.)
    assert (d.count == 0) == (d.last is None)
    assert fit.rejection_schedule.kind in ("not_run", "worst_first")
    assert fit.rejection_schedule.from_pass is None
    assert fit.prior_outcome is PriorOutcome.UNUSED
    assert fit.nuisance_covariance is None and fit.tt_minus_ut1_offsets == []


def test_a_nuisance_fit_carries_its_covariance_and_offsets(timing):
    _results, fit = timing
    c = fit.nuisance_covariance
    assert c is not None
    kinds = [col.kind for col in c.columns]
    assert kinds == [
        NuisanceColumnKind.STATION_RA,
        NuisanceColumnKind.STATION_DEC,
        NuisanceColumnKind.STATION_RA,
        NuisanceColumnKind.STATION_DEC,
        NuisanceColumnKind.TT_MINUS_UT1_WINDOW,
        NuisanceColumnKind.TT_MINUS_UT1_WINDOW,
        NuisanceColumnKind.TT_MINUS_UT1_WINDOW,
    ]
    assert c.columns[0].obs_code == "675" and c.columns[0].window_index is None
    assert c.columns[0].unit is NuisanceUnit.ARCSEC
    assert c.columns[4].obs_code is None and c.columns[4].window_index is not None
    assert c.columns[4].unit is NuisanceUnit.SECONDS
    m = c.matrix()
    assert m.shape == (7, 7) and np.array_equal(m, m.T)
    assert np.all(np.diag(m) > 0)
    assert c.solved_width == 6 and c.cross().shape == (7, 6)
    offsets = fit.tt_minus_ut1_offsets
    assert len(offsets) == 3
    assert sum(o.n_rows for o in offsets) == 14
    for k, o in enumerate(offsets):
        assert o.nuisance_column == 4 + k
        assert o.window_index == c.columns[4 + k].window_index
        assert o.orbit_conditioning is OffsetConditioning.MARGINALIZED
        assert math.isclose(o.sigma_s, math.sqrt(m[4 + k, 4 + k]), rel_tol=1e-12)
        assert o.correlation_series and o.method


def test_the_tables_hold_what_the_result_holds(timing, marsden):
    results, fit = timing
    cov = results.nuisance_covariance
    assert len(cov) == 7
    assert cov.orbit_id.to_pylist() == [results.object_ids[0]] * 7
    assert cov.kind.to_pylist()[4] == "tt_minus_ut1_window"
    assert cov.window_index.to_pylist()[0] is None
    assert np.array_equal(np.array(cov.cov_row.to_pylist()), fit.nuisance_covariance.matrix())
    offs = results.tt_minus_ut1_offsets
    assert len(offs) == 3
    assert offs.sigma_s.to_pylist() == [o.sigma_s for o in fit.tt_minus_ut1_offsets]
    assert set(offs.orbit_conditioning.to_pylist()) == {"marginalized"}
    summary = results.summary
    assert summary.n_nuisance_columns.to_pylist() == [7]
    assert summary.n_tt_minus_ut1_offsets.to_pylist() == [3]
    assert summary.non_grav_significance_test.to_pylist() == [None]
    assert summary.prior_outcome.to_pylist() == ["unused"]
    # The fit that was judged says so in its row; one that solved nothing has none.
    mresults, mfit = marsden
    row = mresults.summary
    assert row.non_grav_significance_test.to_pylist() == ["capped_likelihood_ratio"]
    assert row.non_grav_significance_statistic.to_pylist() == [mfit.non_grav_significance.statistic]
    assert row.non_grav_significance_critical.to_pylist() == [mfit.non_grav_significance.critical]
    assert row.n_geodesic_declines.to_pylist() == [mfit.geodesic_declines.count]
    assert row.prior_outcome.to_pylist() == [mfit.prior_outcome.value]
    assert row.rejection_schedule.to_pylist() == [mfit.rejection_schedule.kind]
    assert len(mresults.nuisance_covariance) == 0 and len(mresults.tt_minus_ut1_offsets) == 0


def test_a_failed_object_has_no_readings():
    optical, _radar = read_ades(FIXTURES / "synng_marsden.psv")
    # Two rows cannot make an orbit: the object fails, and its row says nothing.
    results = determine(optical[:2], config=ODConfig())
    assert results.all_failed
    row = results.summary
    for col in (
        "non_grav_significance_test",
        "prior_outcome",
        "rejection_schedule",
        "n_geodesic_declines",
        "n_nuisance_columns",
        "n_tt_minus_ut1_offsets",
    ):
        assert getattr(row, col).to_pylist() == [None], col


def _record(**over):
    base = {
        "geodesic_decline_count": 0,
        "rejection_schedule": {"kind": "worst_first"},
        "prior_outcome": "unused",
        "tt_minus_ut1_offsets": [],
        "gn_rescues": 0,
        "ladder_merges": [],
    }
    base.update(over)
    return base


def test_every_decline_kind_and_schedule_reads_back():
    r = _build_fit_record(
        _record(
            geodesic_decline_count=4,
            geodesic_decline_last={
                "kind": "observation_pinned_state_without_bpc",
                "epoch_mjd_tdb": 60001.5,
                "impact_epoch_mjd_tdb": 60001.0,
                "body_naif_id": 399,
                "bpc_loaded": False,
            },
            rejection_schedule={
                "kind": "simultaneous",
                "from_pass": 2,
                "violators_before": None,
                "violators_after": None,
            },
            prior_outcome="dropped_as_inconsistent",
        )
    )
    assert r["geodesic_declines"].count == 4
    last = r["geodesic_declines"].last
    assert isinstance(last, GeodesicDecline)
    assert last.bpc_loaded is False and last.body_naif_id == 399
    assert r["rejection_schedule"].from_pass == 2
    assert r["rejection_schedule"].violators_before is None
    assert r["prior_outcome"] is PriorOutcome.DROPPED_AS_INCONSISTENT


def test_an_inconsistent_record_or_unknown_name_is_refused():
    with pytest.raises(ValueError, match="geodesic declines"):
        _build_fit_record(_record(geodesic_decline_count=3))
    with pytest.raises(ValueError):
        _build_fit_record(_record(prior_outcome="mystery"))
