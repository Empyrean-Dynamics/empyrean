"""What a fit says, through Python: the nine ADES archive columns round-trip,
a deprecated row comes back named and unselected, the verdict says why, and the
captured-object record crosses whole.

The C ABI tests (``captured_parity``, ``deprecated_rows``) prove each value equal
to core's own; the Rust wrapper test and the CLI test pin the same facts.
"""

from __future__ import annotations

from pathlib import Path

from empyrean import ODConfig, determine, read_ades

FIXTURES = Path(__file__).resolve().parents[2] / "empyrean-c" / "tests" / "fixtures"
A1_PER_CR_AREA_TO_MASS = 2.265_371_827_134_589_6e-7
# The observation id of the arc line that states the deprecation mark.
DEPRECATED_OBS_ID = "SYNWEIGHTS000000000000004"


def _arc_with_archive_columns(tmp_path: Path) -> Path:
    """The weights arc with the nine archive columns appended; row 0 states
    all of them, row 3 states a deprecation mark."""
    lines = (FIXTURES / "weights_arc.psv").read_text().splitlines()
    out = []
    for i, line in enumerate(lines):
        if i == 0:
            out.append(line)
        elif i == 1:
            out.append(f"{line}|trkMPC|precRA|precDec|uncTime|ref|disc|subFrm|subFmt|deprecated")
        elif i == 2:
            out.append(f"{line}|T0001|0.0005|0.005|0.25|2024MPEC-A01|*|ICRF_AU|XML|")
        elif i == 5:
            out.append(f"{line}|||||||||X")
        else:
            out.append(f"{line}|||||||||")
    path = tmp_path / "archive_arc.psv"
    path.write_text("\n".join(out) + "\n")
    return path


def test_the_nine_archive_columns_round_trip(tmp_path: Path) -> None:
    optical, _radar = read_ades(_arc_with_archive_columns(tmp_path))
    assert optical.trk_mpc.to_pylist()[0] == "T0001"
    assert optical.prec_ra.to_pylist()[0] == 0.0005
    assert optical.prec_dec.to_pylist()[0] == 0.005
    assert optical.unc_time.to_pylist()[0] == 0.25
    assert optical.reference.to_pylist()[0] == "2024MPEC-A01"
    assert optical.disc.to_pylist()[0] == "*"
    assert optical.sub_frm.to_pylist()[0] == "ICRF_AU"
    assert optical.sub_fmt.to_pylist()[0] == "XML"
    marks = optical.deprecated.to_pylist()
    assert marks[0] is None
    assert [m for m in marks if m is not None] == ["X"], "exactly the marked row"
    assert optical.obs_id.to_pylist()[marks.index("X")] == DEPRECATED_OBS_ID
    # An unstated column is absent, never an empty string or a zero.
    assert optical.trk_mpc.to_pylist()[1] is None
    assert optical.prec_ra.to_pylist()[1] is None
    assert optical.unc_time.to_pylist()[1] is None


def test_a_deprecated_row_comes_back_named_and_unselected(tmp_path: Path) -> None:
    optical, _radar = read_ades(_arc_with_archive_columns(tmp_path))
    batch = determine(optical, config=ODConfig())
    fit = batch["SYNWTS1"]
    res = batch.residuals
    assert len(res) == 38, "every input row is accounted for"
    reasons = res.rejection_reason.to_pylist()
    assert reasons.count("deprecated_observation") == 1
    idx = reasons.index("deprecated_observation")
    assert res.obs_id.to_pylist()[idx] == DEPRECATED_OBS_ID
    assert res.selected.to_pylist()[idx] is False
    a = fit.acceptability
    assert a.fit_acceptable == (a.residuals_acceptable and a.kept_coverage_ok)
    assert 0.0 < a.kept_coverage_value <= 1.0
    assert a.kept_coverage_threshold > 0.0
    assert (a.why_not_acceptable() is None) == a.fit_acceptable
    # The summary table carries the parts.
    s = batch.summary
    assert s.residuals_acceptable.to_pylist() == [a.residuals_acceptable]
    assert s.kept_coverage_ok.to_pylist() == [a.kept_coverage_ok]
    assert s.kept_coverage.to_pylist() == [a.kept_coverage_value]
    assert s.kept_coverage_threshold.to_pylist() == [a.kept_coverage_threshold]
    assert s.non_grav_capture.to_pylist() == ["not_bound"]


def test_a_captured_object_crosses_with_its_record() -> None:
    optical, _radar = read_ades(FIXTURES / "captured_arc.psv")
    results = determine(optical, config=ODConfig())
    fit = results["91004"]
    sel = fit.non_grav_selection
    assert sel is not None, "the record crosses"
    assert sel.capture.kind == "bound"
    assert sel.capture.body_naif_id == 399
    assert sel.capture.found in ("fit_epoch", "capture_event", "arc_end")
    assert sel.candidates[0].outcome == "kept"
    assert sel.delivered.kind == "radial"
    assert sel.test is not None
    assert sel.test.statistic >= sel.test.critical and sel.test.wald >= sel.test.critical
    joint = fit.orbit.covariance.joint(0)
    assert joint is not None
    assert (joint.width, joint.layout_present, len(joint.tri)) == (7, 1, 28), "state plus A1 alone"
    k = fit.cr_area_to_mass
    assert k is not None
    truth = 1e-9 / A1_PER_CR_AREA_TO_MASS
    assert abs(k.value - truth) < 4.0 * k.sigma, (k, truth)
    assert not [w for w in fit.od_warnings if w.kind == "capture_check_failed"]
    s = results.summary
    assert s.non_grav_capture.to_pylist() == ["bound"]
    assert s.non_grav_delivered_model.to_pylist() == ["radial"]
    assert s.cr_area_to_mass.to_pylist() == [k.value]
    assert s.cr_area_to_mass_sigma.to_pylist() == [k.sigma]


def _result_dict() -> dict:  # type: ignore[type-arg]
    """The fit-record part of a Rust result dict, as the binding builds it."""
    return {
        "non_grav_significance": None,
        "geodesic_decline_count": 0,
        "rejection_schedule": {"kind": "not_run"},
        "prior_outcome": "unused",
        "tt_minus_ut1_offsets": [],
        "gn_rescues": 0,
        "ladder_merges": [],
    }


def test_every_candidate_kind_is_decoded_with_its_fields() -> None:
    from empyrean.od.determine import _build_fit_record

    mag = {
        "h": 15.0,
        "sigma_h": 0.2,
        "min_diameter_m": 800.0,
        "max_a1": 1e-12,
        "cr_area_to_mass": 0.5,
    }
    law = {"kind": "radial", "alpha": 0.1, "r0": 2.808, "m": 2.15, "n": 5.093, "k": 4.6142}
    grav = {"kind": "gravity_only"}
    d = _result_dict()
    d["non_grav_selection"] = {
        "capture": {"kind": "failed", "failure": "propagation", "detail": "step failed"},
        "candidates": [
            {"model": law, "outcome": "kept", "fits": 3},
            {
                "model": law,
                "outcome": "refused",
                "fits": 2,
                "refusal": "statistics_disagree",
                "likelihood_ratio": 20.0,
                "wald": 5.0,
            },
            {
                "model": law,
                "outcome": "refused",
                "fits": 2,
                "refusal": "implausible_magnitude",
                "magnitude": mag,
            },
            {
                "model": law,
                "outcome": "did_not_converge",
                "fits": 1,
                "non_convergence": "not_settled",
                "refits": 6,
            },
            {"model": grav, "outcome": "not_significant", "fits": 1},
        ],
        "gravity_only_fits": 1,
        "gravity_only_refit_improved": False,
        "solves": 7,
        "delivered": grav,
    }
    d["cr_area_to_mass"] = 0.0044
    d["cr_area_to_mass_sigma"] = 0.0003
    rec = _build_fit_record(d)
    sel = rec["non_grav_selection"]
    assert sel.capture.kind == "failed" and sel.capture.failure == "propagation"
    assert sel.capture.detail == "step failed" and sel.capture.body_naif_id is None
    c = sel.candidates
    assert (c[0].outcome, c[0].model.kind, c[0].model.r0, c[0].fits) == ("kept", "radial", 2.808, 3)
    assert (c[1].refusal, c[1].likelihood_ratio, c[1].wald) == ("statistics_disagree", 20.0, 5.0)
    assert c[2].magnitude is not None and c[2].magnitude.max_a1 == 1e-12
    assert (c[3].non_convergence, c[3].refits) == ("not_settled", 6)
    assert c[4].model.kind == "gravity_only" and c[4].model.alpha is None
    assert sel.test is None and sel.delivered.kind == "gravity_only"
    assert (rec["cr_area_to_mass"].value, rec["cr_area_to_mass"].sigma) == (0.0044, 0.0003)
    d.pop("non_grav_selection")
    d.pop("cr_area_to_mass")
    d.pop("cr_area_to_mass_sigma")
    rec = _build_fit_record(d)
    assert rec["non_grav_selection"] is None and rec["cr_area_to_mass"] is None


def test_the_two_new_warnings_are_typed() -> None:
    from empyrean.od.result import ODWarning

    w = ODWarning(
        kind="arc_block_discarded",
        message="m",
        from_mjd_tdb=60000.5,
        to_mjd_tdb=60100.25,
        rows=14,
        nights=5,
        reasons=[{"reason": "chi_squared", "rows": 9}, {"reason": None, "rows": 5}],
    )
    assert (w.rows, w.nights, w.reasons[1]["reason"]) == (14, 5, None)
    w = ODWarning(kind="capture_check_failed", message="m", name="propagation", detail="d")
    assert (w.name, w.detail, w.rows) == ("propagation", "d", None)
    for kind in ("output_epoch_auto_resolved_as_mid_arc", "covariance_trust_not_judged"):
        w = ODWarning(kind=kind, message="m", orbit_id="o1", detail="why")
        assert (w.orbit_id, w.detail, w.name, w.rows) == ("o1", "why", None, None)
