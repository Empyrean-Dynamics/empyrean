//! `empyrean determine` says when a fit warns: on screen under the table,
//! and in `fit_summary` as a count, the messages and the number of other
//! solutions the initial orbit's window held.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`) and a
//! `libempyrean` next to the binary; fails loudly without them.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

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

fn determine(method: &str) -> (String, String) {
    let data = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR").expect("EMPYREAN_DATA_DIR must name the kernel set"),
    );
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../empyrean-c/tests/fixtures/double_solution.psv");
    let tmp = tempfile::tempdir().expect("scratch dir");
    let out = run_cli(&[
        "--data-dir",
        data.to_str().unwrap(),
        "determine",
        fixture.to_str().unwrap(),
        "--uncertainty-method",
        method,
        "--out-dir",
        tmp.path().to_str().unwrap(),
        "--format",
        "csv",
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "determine failed:\n{stderr}");
    let csv = std::fs::read_to_string(tmp.path().join("fit_summary.csv")).expect("fit_summary.csv");
    (stderr, csv)
}

/// A column of the one-row summary, by header name.
fn cell(csv: &str, column: &str) -> String {
    let mut lines = csv.lines();
    let header: Vec<&str> = lines.next().expect("header").split(',').collect();
    let row = lines.next().expect("one data row");
    // The warnings column holds text with no comma in it; split plainly.
    let cells: Vec<&str> = row.split(',').collect();
    let i = header
        .iter()
        .position(|h| *h == column)
        .unwrap_or_else(|| panic!("no column {column} in {header:?}"));
    cells[i].to_string()
}

#[test]
fn an_auto_fit_warns_on_screen_and_in_the_summary() {
    let (stderr, csv) = determine("auto");
    assert!(
        stderr.contains("warning: double: uncertainty_method Auto resolved to the first-order fit"),
        "the warning is on screen:\n{stderr}"
    );
    assert_eq!(cell(&csv, "n_warnings"), "1", "{csv}");
    assert!(
        cell(&csv, "warnings").contains("Auto resolved to the first-order fit"),
        "{csv}"
    );
    // The command's default window holds the whole arc: one solution, found
    // and counted, not absent.
    assert_eq!(cell(&csv, "n_alternate_solutions"), "0", "{csv}");
}

#[test]
fn a_fit_with_nothing_to_say_prints_no_warning_and_counts_zero() {
    let (stderr, csv) = determine("first-order");
    assert!(!stderr.contains("warning:"), "{stderr}");
    assert_eq!(cell(&csv, "n_warnings"), "0", "{csv}");
    assert_eq!(cell(&csv, "warnings"), "", "{csv}");
}
