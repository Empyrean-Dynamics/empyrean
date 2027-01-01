//! ADES `rmsTime` and `precTime` through `empyrean determine`.
//!
//! The command reads both columns from the PSV it is given, hands them to the
//! engine, and writes the five time columns of each residual row; the orbit
//! it writes is the library's fit of the same file, and it moves when the
//! columns are stated. A stated value that is not positive is refused, the
//! message naming the row.
//!
//! The arc is the weights arc with the two columns appended by the test (see
//! `empyrean/tests/timing_inputs.rs`). Needs the registered kernel set
//! (`EMPYREAN_DATA_DIR`) and a `libempyrean` next to the binary; it fails,
//! loudly, without them.

mod common;

use common::*;
use empyrean::{Context, ODConfig};

fn weights_arc() -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../empyrean-c/tests/fixtures/weights_arc.psv");
    std::fs::read_to_string(path).expect("read the weights arc")
}

fn timing_arc(first: (&str, &str)) -> String {
    let mut out = Vec::new();
    for (i, line) in weights_arc().lines().enumerate() {
        out.push(match i {
            0 => line.to_string(),
            1 => format!("{line}|rmsTime|precTime"),
            2 => format!("{line}|{}|{}", first.0, first.1),
            _ => {
                let k = i - 2;
                let rms = if k % 2 == 0 { "30" } else { "" };
                let prec = if k % 3 == 0 { "1000" } else { "" };
                format!("{line}|{rms}|{prec}")
            }
        });
    }
    out.join("\n") + "\n"
}

/// `empyrean determine` over `text`, JSON out: the output and its directory.
fn determine(tag: &str, text: &str) -> (std::process::Output, std::path::PathBuf) {
    let dir = tmp_dir(&format!("timing_{tag}"));
    let psv = dir.join("arc.psv");
    std::fs::write(&psv, text).expect("write the arc");
    let out = dir.join("out");
    let o = run_cli(&[
        "determine",
        &s(&psv),
        "--out-dir",
        &s(&out),
        "--format",
        "json",
    ]);
    (o, out)
}

fn fitted(out: &std::path::Path) -> [f64; 6] {
    let batch = empyrean::read_orbits_json(out.join("fitted_orbits.json")).expect("fitted orbits");
    batch.orbits[0].state.elements
}

#[test]
fn determine_reads_both_columns_writes_them_and_agrees_with_the_library() {
    let (o, out) = determine("timed", &timing_arc(("0.5", "10")));
    ok(&o);
    let (p, plain_out) = determine("plain", &weights_arc());
    ok(&p);

    let rows: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("residuals.json")).unwrap())
            .expect("residuals.json");
    let rows = rows.as_array().expect("an array of rows");
    assert_eq!(rows[0]["rms_time_s"].as_f64(), Some(0.5));
    assert_eq!(rows[0]["stamp_resolution_s"].as_f64(), Some(10.0 * 0.0864));
    assert!(rows[1]["rms_time_s"].is_null(), "a row that states none");
    for key in [
        "sigma_ra_pre_timing_arcsec",
        "sigma_dec_pre_timing_arcsec",
        "sigma_radar_pre_timing",
    ] {
        assert!(rows[0].get(key).is_some(), "{key}");
    }

    // The command's orbit is the library's fit of the same file.
    let ctx = Context::from_data_dir(Some(&data_dir())).expect("the kernel set loads");
    let obs = ctx
        .read_ades(out.parent().unwrap().join("arc.psv").to_str().unwrap())
        .expect("read");
    let lib = ctx
        .determine(&obs, None, &ODConfig::default())
        .expect("determine");
    let lib = lib
        .iter()
        .next()
        .unwrap()
        .outcome
        .clone()
        .expect("delivered");
    let (cli, plain) = (fitted(&out), fitted(&plain_out));
    let d = largest_difference(&cli, &lib.orbit.state.elements);
    assert!(d <= 1e-13, "the command and the library fit apart by {d}");
    let moved = (0..3)
        .map(|k| (cli[k] - plain[k]).abs())
        .fold(0.0, f64::max);
    assert!(
        moved > 1e-9,
        "the stated time errors move the fit by {moved} au"
    );
}

#[test]
fn a_time_error_that_is_not_positive_is_refused_naming_the_row() {
    for (tag, first, needle) in [
        ("rms0", ("0", ""), "reported rmsTime must be > 0"),
        ("precneg", ("", "-2"), "reported precTime must be > 0"),
    ] {
        let (o, _) = determine(tag, &timing_arc(first));
        let text = stderr(&o);
        assert!(!o.status.success(), "{tag} must not deliver:\n{text}");
        assert!(text.contains("observation row 0"), "{text}");
        assert!(text.contains(needle), "{text}");
    }
}
