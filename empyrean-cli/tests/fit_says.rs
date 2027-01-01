//! What `empyrean determine` says about a fit: the nine archive columns, a
//! deprecated row named in `residuals.csv`, the verdict's parts and the
//! captured-object record in `fit_summary.csv` and on screen. The same arcs
//! as the wrapper test of the same name.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn resolve_data_dir() -> PathBuf {
    let candidates = [
        std::env::var("EMPYREAN_DATA_DIR").ok().map(PathBuf::from),
        std::env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join(".empyrean/data")),
    ];
    candidates
        .into_iter()
        .flatten()
        .find(|d| d.join("de440.bsp").exists())
        .expect("cannot run: no data dir with de440.bsp")
}

fn run_cli(args: &[&str]) -> Output {
    let bin = env!("CARGO_BIN_EXE_empyrean");
    let dylib_dir = Path::new(bin).parent().unwrap();
    Command::new(bin)
        .args(args)
        .env("DYLD_LIBRARY_PATH", dylib_dir)
        .env("LD_LIBRARY_PATH", dylib_dir)
        .output()
        .expect("spawn empyrean CLI")
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../empyrean-c/tests/fixtures")
        .join(name)
}

fn determine(arc: &Path, tag: &str, format: &str) -> (Output, PathBuf) {
    let dir = std::env::temp_dir().join(format!("empyrean-fit-says-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = run_cli(&[
        "--data-dir",
        &resolve_data_dir().display().to_string(),
        "determine",
        &arc.display().to_string(),
        "--out-dir",
        &dir.display().to_string(),
        "--format",
        format,
    ]);
    (out, dir)
}

fn csv_rows(path: &Path) -> Vec<BTreeMap<String, String>> {
    let mut rdr =
        csv::Reader::from_path(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let header: Vec<String> = rdr.headers().unwrap().iter().map(String::from).collect();
    rdr.records()
        .map(|r| {
            let r = r.unwrap();
            header
                .iter()
                .cloned()
                .zip(r.iter().map(String::from))
                .collect()
        })
        .collect()
}

/// The weights arc with the nine archive columns appended; row 3 states a
/// deprecation mark.
fn arc_with_deprecated_row() -> PathBuf {
    let text = std::fs::read_to_string(fixture("weights_arc.psv")).expect("read the arc");
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        out.push(match i {
            0 => line.to_string(),
            1 => format!("{line}|trkMPC|precRA|precDec|uncTime|ref|disc|subFrm|subFmt|deprecated"),
            5 => format!("{line}|||||||||X"),
            _ => format!("{line}|||||||||"),
        });
    }
    let path = std::env::temp_dir().join(format!(
        "empyrean-deprecated-arc-{}.psv",
        std::process::id()
    ));
    std::fs::write(&path, out.join("\n") + "\n").unwrap();
    path
}

/// A deprecated row is named in `residuals.csv` and unselected; the verdict's
/// parts are in `fit_summary.csv` and agree.
#[test]
fn a_deprecated_row_is_named_in_the_residuals_file() {
    let (out, dir) = determine(&arc_with_deprecated_row(), "deprecated", "csv");
    assert!(
        out.status.success(),
        "determine failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rows = csv_rows(&dir.join("residuals.csv"));
    assert_eq!(rows.len(), 38);
    let named: Vec<_> = rows
        .iter()
        .filter(|r| r["rejection_reason"] == "deprecated_observation")
        .collect();
    assert_eq!(named.len(), 1, "exactly the marked row");
    assert_eq!(named[0]["selected"], "false");
    let s = &csv_rows(&dir.join("fit_summary.csv"))[0];
    let b = |k: &str| s[k] == "true";
    assert_eq!(
        b("fit_acceptable"),
        b("residuals_acceptable") && b("kept_coverage_ok")
    );
    let cov: f64 = s["kept_coverage"].parse().unwrap();
    assert!(cov > 0.0 && cov <= 1.0);
    assert!(s["kept_coverage_threshold"].parse::<f64>().unwrap() > 0.0);
    assert_eq!(
        s["non_grav_capture"], "not_bound",
        "a heliocentric arc is checked for capture and found not bound"
    );
}

/// A captured object's record reaches the summary file and the screen.
#[test]
fn a_captured_object_reaches_the_summary_and_the_screen() {
    let (out, dir) = determine(&fixture("captured_arc.psv"), "captured", "parquet");
    let stderr = String::from_utf8_lossy(&out.stderr);
    // The fit arrives as a 7-wide joint (A1 alone): parquet carries it whole,
    // so the run succeeds. CSV has no column for it and refuses it by name.
    assert!(out.status.success(), "{stderr}");
    assert!(dir.join("fitted_orbits.parquet").exists(), "{stderr}");
    let s = &csv_rows(&dir.join("fit_summary.csv"))[0];
    assert_eq!(s["non_grav_capture"], "bound", "{stderr}");
    assert_eq!(s["non_grav_delivered_model"], "radial");
    let k: f64 = s["cr_area_to_mass"].parse().unwrap();
    let sigma: f64 = s["cr_area_to_mass_sigma"].parse().unwrap();
    // The object was built with A1 = 1e-9 au/d^2: C_R A/m = A1 / 2.2654e-7.
    let truth = 1e-9 / 2.265_371_827_134_589_6e-7;
    assert!(
        (k - truth).abs() < 4.0 * sigma,
        "{k} +/- {sigma} against {truth}"
    );
    assert!(
        stderr.contains("captured-object model: capture bound; delivered radial"),
        "{stderr}"
    );
}
