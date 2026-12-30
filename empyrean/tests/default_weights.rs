//! The default weighting through the Rust wrapper: one arc, every row's
//! weight bit for bit as core's default gives it.
//!
//! The arc (`empyrean-c/tests/fixtures/weights_arc.psv`) holds a night of
//! twelve CCD rows at one station, a second one, a night of eight rows with
//! two `UNK` rows, and four rows of a station with one photographic, one CMOS
//! and two CCD rows. The expected values are the ones the C ABI test
//! `weights_parity` proves equal to core's own weights, computed live there;
//! this test, the Python test and the CLI test pin the same values, so the four
//! channels agree on every row.

use std::path::PathBuf;

use empyrean::{Context, ODConfig, SigmaSource, TypeReading};

/// `(sigma_ra_used bits, sigma_dec_used bits, sigma source, scale bits,
/// type reading)` per row, in arc order. Source 0 is the row's own stated σ, 1 the preset; reading 1 is
/// `UnknownAsPhotographic`, 0 is none.
const WEIGHTS: [(u64, u64, u8, u64, u8); 38] = [
    (
        0x400400000000157b,
        0x40040000000006cb,
        1,
        0x3ff0000000000000,
        1,
    ),
    (
        0x4004000000001584,
        0x40040000000006cb,
        1,
        0x3ff0000000000000,
        1,
    ),
    (
        0x3ff3988e14097926,
        0x3ff3988e14093ce7,
        1,
        0x3ff3988e1409212e,
        0,
    ),
    (
        0x3ff3988e14097949,
        0x3ff3988e14093ce7,
        1,
        0x3ff3988e1409212e,
        0,
    ),
    (
        0x3ff3988e1409796a,
        0x3ff3988e14093ce7,
        1,
        0x3ff3988e1409212e,
        0,
    ),
    (
        0x3ff3988e1409798e,
        0x3ff3988e14093ce7,
        1,
        0x3ff3988e1409212e,
        0,
    ),
    (
        0x3ff3988e140979af,
        0x3ff3988e14093ce7,
        1,
        0x3ff3988e1409212e,
        0,
    ),
    (
        0x3ff3988e140979d1,
        0x3ff3988e14093ce7,
        1,
        0x3ff3988e1409212e,
        0,
    ),
    (
        0x3ffbb67ae85890f6,
        0x3ffbb67ae8585fac,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589100,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589109,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589114,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae858911d,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589126,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589130,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae858913b,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589144,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae858914e,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589157,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589162,
        0x3ffbb67ae8585fab,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589726,
        0x3ffbb67ae8585f3f,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589733,
        0x3ffbb67ae8585f3f,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589741,
        0x3ffbb67ae8585f3f,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae858974d,
        0x3ffbb67ae8585f3e,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589759,
        0x3ffbb67ae8585f3e,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589765,
        0x3ffbb67ae8585f3e,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589772,
        0x3ffbb67ae8585f3d,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae858977d,
        0x3ffbb67ae8585f3d,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589789,
        0x3ffbb67ae8585f3c,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae8589796,
        0x3ffbb67ae8585f3c,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae85897a3,
        0x3ffbb67ae8585f3c,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x3ffbb67ae85897af,
        0x3ffbb67ae8585f3c,
        1,
        0x3ffbb67ae8584caa,
        0,
    ),
    (
        0x4004000000001bf5,
        0x400400000000061a,
        1,
        0x3ff0000000000000,
        0,
    ),
    (
        0x3f847ae162ce53f2,
        0x3f847ae14db6f014,
        0,
        0x3ff0000000000000,
        0,
    ),
    (
        0x3ff0000000008bf4,
        0x3ff0000000001e80,
        1,
        0x3ff0000000000000,
        0,
    ),
    (
        0x3ff8000000005c9b,
        0x3ff800000000149b,
        1,
        0x3ff0000000000000,
        0,
    ),
    (
        0x3ff0000000008c26,
        0x3ff0000000001e7e,
        1,
        0x3ff0000000000000,
        0,
    ),
    (
        0x3ff0000000008c53,
        0x3ff0000000001e7d,
        1,
        0x3ff0000000000000,
        0,
    ),
];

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

fn arc_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../empyrean-c/tests/fixtures/weights_arc.psv")
}

#[test]
fn a_default_fit_weights_each_row_as_core_does() {
    let Some(ctx) = try_context() else {
        panic!("cannot run: no ephemeris data directory");
    };
    let obs = ctx
        .read_ades(arc_path().to_str().expect("UTF-8 path"))
        .expect("read the weights arc");
    let results = ctx
        .determine(&obs, None, &ODConfig::default())
        .expect("determine call");
    let entry = results.iter().next().expect("one object");
    let fit = entry.outcome.clone().expect("the arc fits");
    assert_eq!(fit.residuals.len(), WEIGHTS.len());
    for (i, (r, w)) in fit.residuals.iter().zip(WEIGHTS.iter()).enumerate() {
        let source = match r.sigma_source {
            SigmaSource::Reported => 0u8,
            SigmaSource::Preset => 1u8,
            other => panic!("row {i}: source {other:?}"),
        };
        let reading = match r.type_reading {
            None => 0u8,
            Some(TypeReading::UnknownAsPhotographic) => 1,
            Some(other) => panic!("row {i}: reading {other:?}"),
        };
        let got = (
            r.sigma_ra_used_arcsec.to_bits(),
            r.sigma_dec_used_arcsec.to_bits(),
            source,
            r.sigma_scale_applied.to_bits(),
            reading,
        );
        assert_eq!(got, *w, "row {i} ({}) weight differs", r.obs_id);
    }
}

/// The default keeps a Webb row's stated σ; the paper alone, named
/// explicitly, weights it at its satellite floor of 1.5 arcsec.
#[test]
fn the_default_keeps_a_stated_webb_sigma_and_the_paper_alone_does_not() {
    let Some(ctx) = try_context() else {
        panic!("cannot run: no ephemeris data directory");
    };
    let obs = ctx
        .read_ades(arc_path().to_str().expect("UTF-8 path"))
        .expect("read the weights arc");
    let webb = |cfg: &ODConfig| {
        let results = ctx.determine(&obs, None, cfg).expect("determine call");
        let fit = results
            .iter()
            .next()
            .expect("one object")
            .outcome
            .clone()
            .expect("the arc fits");
        fit.residuals
            .iter()
            .filter(|r| r.obs_id.starts_with("SYNWEBB"))
            .map(|r| {
                (
                    r.obs_id.clone(),
                    r.sigma_ra_used_arcsec,
                    r.sigma_dec_used_arcsec,
                )
            })
            .collect::<Vec<_>>()
    };
    let default = webb(&ODConfig::default());
    assert_eq!(default.len(), 2);
    let stated = default.iter().find(|r| r.0.ends_with('1')).unwrap();
    for v in [stated.1, stated.2] {
        assert!((v - 0.010).abs() < 1e-8, "the stated σ is kept, got {v}");
    }
    let mut paper = ODConfig::default();
    paper.weighting.preset = empyrean::WeightingPreset::VFCC2017;
    let paper = webb(&paper);
    assert_eq!(paper.len(), 2);
    for r in &paper {
        for v in [r.1, r.2] {
            assert!(
                (v - 1.5).abs() < 1e-6,
                "{}: the satellite floor, got {v}",
                r.0
            );
        }
    }
}

/// The arc with every row's `mode` replaced, written to a temporary file.
fn arc_with_mode(mode: &str, tag: &str) -> PathBuf {
    let text = std::fs::read_to_string(arc_path()).expect("read the arc");
    let rewritten: Vec<String> = text
        .lines()
        .enumerate()
        .map(|(i, line)| {
            if i < 2 {
                return line.to_string();
            }
            let mut cols: Vec<&str> = line.split('|').collect();
            cols[5] = mode;
            cols.join("|")
        })
        .collect();
    let path = std::env::temp_dir().join(format!(
        "empyrean-weights-arc-{tag}-{}.psv",
        std::process::id()
    ));
    std::fs::write(&path, rewritten.join("\n") + "\n").expect("write the arc");
    path
}

fn refusal(mode: &str, tag: &str) -> empyrean::DetermineFailure {
    let ctx = try_context().expect("a data directory");
    let obs = ctx
        .read_ades(arc_with_mode(mode, tag).to_str().expect("UTF-8 path"))
        .expect("read the arc");
    let results = ctx
        .determine(&obs, None, &ODConfig::default())
        .expect("determine call");
    results
        .iter()
        .next()
        .expect("one object")
        .outcome
        .clone()
        .expect_err("a row of unknown type refuses the object")
}

/// A row with no observation type is refused by name: the failure carries the
/// row, its observation id, its station and its mode. Mutation: drop a field
/// from the FFI decode and this goes red.
#[test]
fn a_row_with_no_type_is_refused_with_its_fields() {
    let failure = refusal("", "none");
    assert_eq!(
        failure.od_error,
        Some(empyrean::ODError::ObservationTypeRefused)
    );
    match failure.od_detail.expect("typed fields") {
        empyrean::OdErrorDetail::NoObservationType {
            row,
            obs_id,
            obs_code,
            mode,
        } => {
            assert_eq!(row, 0);
            assert_eq!(obs_id.as_deref(), Some("SYNWEIGHTS000000000000001"));
            assert_eq!(obs_code, "006");
            assert_eq!(mode, None);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_row_of_a_type_the_paper_lacks_is_refused_with_its_mode() {
    let failure = refusal("BOGUS", "bogus");
    match failure.od_detail.expect("typed fields") {
        empyrean::OdErrorDetail::TypeNotInPaper {
            row,
            obs_id,
            obs_code,
            mode,
        } => {
            assert_eq!(row, 0);
            assert_eq!(obs_id.as_deref(), Some("SYNWEIGHTS000000000000001"));
            assert_eq!(obs_code, "006");
            assert_eq!(mode, "BOGUS");
        }
        other => panic!("{other:?}"),
    }
}

/// A nightly layer of the caller's takes the place of the preset's, in scope:
/// the two photographic-read rows of the eight-row night are untouched by the
/// preset's own law (CCD-class rows only) and inflated by a layer of
/// every-row scope. Mutation: drop `scope` at the C boundary, or keep the
/// preset's layer beside the caller's, and this goes red.
#[test]
fn a_caller_nightly_layer_replaces_the_presets_in_scope() {
    let ctx = try_context().expect("a data directory");
    let obs = ctx
        .read_ades(arc_path().to_str().expect("UTF-8 path"))
        .expect("read the weights arc");
    let scales = |cfg: &ODConfig| -> Vec<f64> {
        let results = ctx.determine(&obs, None, cfg).expect("determine call");
        let fit = results
            .iter()
            .next()
            .expect("one object")
            .outcome
            .clone()
            .expect("the arc fits");
        fit.residuals
            .iter()
            .take(2)
            .map(|r| r.sigma_scale_applied)
            .collect()
    };
    assert_eq!(scales(&ODConfig::default()), vec![1.0, 1.0]);
    let mut every = ODConfig::default();
    every
        .weighting
        .additional_layers
        .push(empyrean::WeightingLayer::NightlyDeweighting {
            max_gap_days: 0.5,
            scope: empyrean::NightlyScope::EveryRow,
            scheme: empyrean::NightlyScheme::VFCC2017,
        });
    let inflated = scales(&every);
    assert!(
        inflated.iter().all(|s| *s > 1.0),
        "every-row scope reaches the UNK rows: {inflated:?}"
    );
}
