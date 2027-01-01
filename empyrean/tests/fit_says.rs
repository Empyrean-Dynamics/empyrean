//! What a fit says, through the Rust wrapper: the nine ADES archive columns
//! round-trip, a deprecated row comes back named and unselected, the
//! acceptability verdict says why, and the captured-object record crosses
//! whole.
//!
//! The C ABI tests (`captured_parity`, `deprecated_rows`) prove each value
//! equal to core's own; the Python test and the CLI test pin the same facts.

use std::path::PathBuf;

use empyrean::{
    CandidateModel, CandidateOutcome, CaptureCheck, Context, ODConfig, ODWarningKind, Observations,
    RejectionReason,
};

/// The observation id of the arc line that states the deprecation mark.
const DEPRECATED_OBS_ID: &str = "SYNWEIGHTS000000000000004";

fn try_context() -> Option<Context> {
    let candidates = [
        std::env::var("EMPYREAN_DATA_DIR").ok().map(PathBuf::from),
        std::env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join(".empyrean/data")),
    ];
    for dir in candidates.into_iter().flatten() {
        if let Ok(ctx) = Context::from_data_dir(Some(&dir)) {
            return Some(ctx);
        }
    }
    None
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../empyrean-c/tests/fixtures")
        .join(name)
}

/// The weights arc with the nine archive columns appended; row 0 states all
/// of them, row 3 states a deprecation mark.
fn arc_with_archive_columns() -> String {
    let text = std::fs::read_to_string(fixture("weights_arc.psv")).expect("read the arc");
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if i == 0 {
            out.push(line.to_string());
        } else if i == 1 {
            out.push(format!(
                "{line}|trkMPC|precRA|precDec|uncTime|ref|disc|subFrm|subFmt|deprecated"
            ));
        } else if i == 2 {
            out.push(format!(
                "{line}|T0001|0.0005|0.005|0.25|2024MPEC-A01|*|ICRF_AU|XML|"
            ));
        } else if i == 5 {
            out.push(format!("{line}|||||||||X"));
        } else {
            out.push(format!("{line}|||||||||"));
        }
    }
    out.join("\n") + "\n"
}

/// The nine columns a row states survive the reader, the marshaling to the
/// engine and back; an unstated column stays absent (never an empty string
/// or a zero).
#[test]
fn the_nine_archive_columns_round_trip() {
    let ctx = try_context().expect("a data directory");
    let obs = ctx
        .read_ades(&arc_with_archive_columns())
        .expect("read the arc");
    let rows: Vec<_> = obs.iter().collect();
    let r = &rows[0];
    assert_eq!(r.trk_mpc.as_deref(), Some("T0001"));
    assert_eq!(r.prec_ra, Some(0.0005));
    assert_eq!(r.prec_dec, Some(0.005));
    assert_eq!(r.unc_time, Some(0.25));
    assert_eq!(r.reference.as_deref(), Some("2024MPEC-A01"));
    assert_eq!(r.disc.as_deref(), Some("*"));
    assert_eq!(r.sub_frm.as_deref(), Some("ICRF_AU"));
    assert_eq!(r.sub_fmt.as_deref(), Some("XML"));
    assert_eq!(r.deprecated, None);
    let marked: Vec<_> = rows.iter().filter(|r| r.deprecated.is_some()).collect();
    assert_eq!(marked.len(), 1, "exactly the marked row");
    assert_eq!(marked[0].deprecated.as_deref(), Some("X"));
    assert_eq!(marked[0].obs_id.as_deref(), Some(DEPRECATED_OBS_ID));
    assert_eq!(rows[1].trk_mpc, None);
    assert_eq!(rows[1].prec_ra, None);
    assert_eq!(rows[1].unc_time, None);

    // Through the wrapper's own marshaling and back.
    let again = Observations::from_array(&rows).expect("marshal the rows");
    let back: Vec<_> = again.iter().collect();
    assert_eq!(back.len(), rows.len());
    // (`rms_*` states NaN when the row states none, and NaN never equals
    // itself, so the rows are compared on the columns this test is about.)
    for (i, (b, r)) in back.iter().zip(&rows).enumerate() {
        assert_eq!(b.obs_id, r.obs_id, "row {i}");
        assert_eq!(b.trk_mpc, r.trk_mpc, "row {i} trkMPC");
        assert_eq!(b.prec_ra, r.prec_ra, "row {i} precRA");
        assert_eq!(b.prec_dec, r.prec_dec, "row {i} precDec");
        assert_eq!(b.unc_time, r.unc_time, "row {i} uncTime");
        assert_eq!(b.reference, r.reference, "row {i} ref");
        assert_eq!(b.disc, r.disc, "row {i} disc");
        assert_eq!(b.sub_frm, r.sub_frm, "row {i} subFrm");
        assert_eq!(b.sub_fmt, r.sub_fmt, "row {i} subFmt");
        assert_eq!(b.deprecated, r.deprecated, "row {i} deprecated");
    }
}

/// A deprecated row comes back as a named, unselected row; every other row
/// is fitted. The verdict's parts are consistent and say why.
#[test]
fn a_deprecated_row_comes_back_named_and_unselected() {
    let ctx = try_context().expect("a data directory");
    let obs = ctx
        .read_ades(&arc_with_archive_columns())
        .expect("read the arc");
    let results = ctx
        .determine(&obs, None, &ODConfig::default())
        .expect("determine call");
    let fit = results
        .iter()
        .next()
        .expect("one object")
        .outcome
        .clone()
        .expect("the arc fits");
    assert_eq!(fit.residuals.len(), 38, "every input row is accounted for");
    let dep = fit
        .residuals
        .iter()
        .find(|r| r.obs_id == DEPRECATED_OBS_ID)
        .expect("the deprecated row is delivered");
    assert_eq!(dep.rejection_reason, RejectionReason::DeprecatedObservation);
    assert!(!dep.selected, "a deprecated row is never selected");
    assert_eq!(
        fit.residuals
            .iter()
            .filter(|r| r.rejection_reason == RejectionReason::DeprecatedObservation)
            .count(),
        1
    );
    let a = &fit.acceptability;
    assert_eq!(
        a.fit_acceptable,
        a.residuals_acceptable && a.kept_coverage_ok
    );
    assert!(a.kept_coverage_value > 0.0 && a.kept_coverage_value <= 1.0);
    assert!(a.kept_coverage_threshold > 0.0);
    assert_eq!(a.why_not_acceptable().is_none(), a.fit_acceptable);
}

/// The captured-object record crosses whole for a synthetic object bound to
/// the Earth under a radial force: the capture check, the kept candidate,
/// the radial test and the area-to-mass.
#[test]
fn a_captured_object_crosses_with_its_record() {
    let ctx = try_context().expect("a data directory");
    let obs = ctx
        .read_ades(fixture("captured_arc.psv").to_str().expect("UTF-8 path"))
        .expect("read the arc");
    let results = ctx
        .determine(&obs, None, &ODConfig::default())
        .expect("determine call");
    let fit = results
        .iter()
        .next()
        .expect("one object")
        .outcome
        .clone()
        .expect("the arc fits");
    let sel = fit.non_grav_selection.as_ref().expect("the record crosses");
    match &sel.capture {
        CaptureCheck::Bound { body_naif_id, .. } => assert_eq!(*body_naif_id, 399),
        other => panic!("bound to the Earth, got {other:?}"),
    }
    assert!(!sel.candidates.is_empty());
    assert_eq!(sel.candidates[0].outcome, CandidateOutcome::Kept);
    assert!(matches!(sel.delivered, CandidateModel::Radial(_)));
    let t = sel.test.as_ref().expect("the test is published");
    assert!(t.statistic >= t.critical && t.wald >= t.critical);
    let k = fit.cr_area_to_mass.expect("the area-to-mass is published");
    assert!(k.value > 0.0 && k.sigma > 0.0);
    assert!(
        !fit.od_warnings
            .iter()
            .any(|w| matches!(w.kind, ODWarningKind::CaptureCheckFailed { .. })),
        "the check was made"
    );

    // The fit arrives as a 7-wide joint with the A1 axis alone (layout bit 0),
    // and the joint survives every orbit file that carries a joint: the
    // triangle comes back bit for bit; CSV holds it in its `cov_tri` column beside
    // the 6x6 columns.
    let joint = fit.orbit.covariance.as_ref().expect("a joint");
    assert_eq!(joint.width, 7, "state plus A1");
    assert_eq!(joint.layout.present, 1, "A1 alone is axis-table bit 0");
    assert_eq!(joint.tri.len(), 28);
    let batch = empyrean::OrbitBatch::new(
        vec![fit.orbit.clone()],
        vec!["91004".to_string()],
        vec![Some("91004".to_string())],
    )
    .expect("a one-orbit batch");
    let dir = std::env::temp_dir().join(format!("empyrean-fit-says-joint-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    type Write = Box<dyn Fn(&std::path::Path, &empyrean::OrbitBatch) -> empyrean::Result<()>>;
    type Read = Box<dyn Fn(&std::path::Path) -> empyrean::Result<empyrean::OrbitBatch>>;
    let formats: Vec<(&str, Write, Read)> = vec![
        (
            "orbits.parquet",
            Box::new(|p, b| empyrean::write_orbits_parquet(p, b)),
            Box::new(|p| empyrean::read_orbits_parquet(p)),
        ),
        (
            "orbits.json",
            Box::new(|p, b| empyrean::write_orbits_json(p, b)),
            Box::new(|p| empyrean::read_orbits_json(p)),
        ),
        (
            "orbits.csv",
            Box::new(|p, b| empyrean::write_orbits_csv(p, b)),
            Box::new(|p| empyrean::read_orbits_csv(p)),
        ),
    ];
    for (name, write, read) in formats {
        let path = dir.join(name);
        write(&path, &batch).unwrap_or_else(|e| panic!("{name}: {e}"));
        let back = read(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        let j = back.orbits[0]
            .covariance
            .as_ref()
            .expect("the joint survives");
        assert_eq!((j.width, j.layout.present), (7, 1), "{name}");
        for (i, (g, w)) in j.tri.iter().zip(&joint.tri).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "{name}: triangle entry {i}");
        }
    }
}
