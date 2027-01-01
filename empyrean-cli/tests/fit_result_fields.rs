//! `empyrean determine` writes the fit's own record of how it decided: the
//! nuisance covariance and the TT minus UT1 window offsets as tables beside
//! `fit_summary`, whose own columns say what was judged and declined.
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

/// Run determine on a fixture; return (stderr, output directory).
fn determine(fixture: &str, extra: &[&str]) -> (String, tempfile::TempDir) {
    let data = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR").expect("EMPYREAN_DATA_DIR must name the kernel set"),
    );
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../empyrean-c/tests/fixtures")
        .join(fixture);
    let tmp = tempfile::tempdir().expect("scratch dir");
    let mut args = vec![
        "--data-dir",
        data.to_str().unwrap(),
        "determine",
        fixture.to_str().unwrap(),
        "--out-dir",
        tmp.path().to_str().unwrap(),
        "--format",
        "parquet",
    ];
    args.extend_from_slice(extra);
    let out = run_cli(&args);
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "determine failed:\n{stderr}");
    (stderr, tmp)
}

fn csv(dir: &Path, name: &str) -> (Vec<String>, Vec<Vec<String>>) {
    let mut rdr = csv::Reader::from_path(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let head = rdr.headers().unwrap().iter().map(str::to_string).collect();
    let rows = rdr
        .records()
        .map(|r| r.unwrap().iter().map(str::to_string).collect())
        .collect();
    (head, rows)
}

fn col(head: &[String], name: &str) -> usize {
    head.iter()
        .position(|h| h == name)
        .unwrap_or_else(|| panic!("no column {name} in {head:?}"))
}

#[test]
fn a_nuisance_fit_writes_its_covariance_and_its_offsets() {
    let (stderr, tmp) = determine("syn1960_timing.psv", &["--fit-station-biases"]);
    let (head, rows) = csv(tmp.path(), "nuisance_covariance.csv");
    assert_eq!(rows.len(), 7, "seven nuisance parameters");
    let kinds: Vec<&str> = rows
        .iter()
        .map(|r| r[col(&head, "kind")].as_str())
        .collect();
    assert_eq!(
        kinds
            .iter()
            .filter(|k| **k == "tt_minus_ut1_window")
            .count(),
        3
    );
    assert_eq!(
        kinds.iter().filter(|k| k.starts_with("station_")).count(),
        4
    );
    let cov: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| serde_json::from_str(&r[col(&head, "cov_row")]).unwrap())
        .collect();
    for (i, row) in cov.iter().enumerate() {
        assert_eq!(row.len(), 7);
        for (j, v) in row.iter().enumerate() {
            assert_eq!(*v, cov[j][i], "symmetry at ({i}, {j})");
        }
    }

    let (head, offsets) = csv(tmp.path(), "tt_minus_ut1_offsets.csv");
    assert_eq!(offsets.len(), 3);
    for (k, row) in offsets.iter().enumerate() {
        let sigma: f64 = row[col(&head, "sigma_s")].parse().unwrap();
        assert!((sigma - cov[4 + k][4 + k].sqrt()).abs() < 1e-12);
        assert_eq!(row[col(&head, "orbit_conditioning")], "marginalized");
    }
    // The parquet siblings exist beside the CSV.
    assert!(tmp.path().join("nuisance_covariance.parquet").is_file());
    assert!(tmp.path().join("tt_minus_ut1_offsets.parquet").is_file());
    // And the run says it on screen.
    assert!(stderr.contains("TT-UT1 window"), "stderr:\n{stderr}");

    let (head, summary) = csv(tmp.path(), "fit_summary.csv");
    assert_eq!(summary[0][col(&head, "n_nuisance_columns")], "7");
    assert_eq!(summary[0][col(&head, "n_tt_minus_ut1_offsets")], "3");
    assert_eq!(summary[0][col(&head, "non_grav_significance_test")], "");
    assert_eq!(summary[0][col(&head, "prior_outcome")], "unused");
    // No non-gravitational model: its path columns are blank, never a word.
    assert_eq!(summary[0][col(&head, "non_grav_model_source")], "");
    assert_eq!(summary[0][col(&head, "non_grav_model_comparison")], "");
    assert_eq!(summary[0][col(&head, "alternate_law_fit")], "");
    assert_eq!(summary[0][col(&head, "gn_rescues")], "0");
    assert_eq!(summary[0][col(&head, "n_ladder_merges")], "0");
    assert_eq!(
        summary[0][col(&head, "truncation_escalation")],
        "not_triggered"
    );
}

#[test]
fn a_judged_wider_fit_is_named_in_the_summary_and_on_screen() {
    let (stderr, tmp) = determine("synng_marsden.psv", &[]);
    let (head, summary) = csv(tmp.path(), "fit_summary.csv");
    let row = &summary[0];
    assert_eq!(
        row[col(&head, "non_grav_significance_test")],
        "capped_likelihood_ratio"
    );
    let stat: f64 = row[col(&head, "non_grav_significance_statistic")]
        .parse()
        .unwrap();
    let crit: f64 = row[col(&head, "non_grav_significance_critical")]
        .parse()
        .unwrap();
    assert!(stat > crit && crit > 0.0);
    // The path the fit took.
    assert_eq!(row[col(&head, "non_grav_model_source")], "fit_comparison");
    assert!(!row[col(&head, "non_grav_model_comparison")].is_empty());
    assert!(row[col(&head, "non_grav_model_comparison_detail")].contains("families"));
    assert_eq!(row[col(&head, "truncation_escalation")], "delivered");
    assert!(row[col(&head, "alternate_law_fit")].contains("reduced_chi2"));
    // A count is a number, never blank, on a delivered object.
    let _declines: u64 = row[col(&head, "n_geodesic_declines")].parse().unwrap();
    assert_eq!(row[col(&head, "n_nuisance_columns")], "0");
    assert!(
        stderr.contains("Wider fit: capped_likelihood_ratio"),
        "stderr:\n{stderr}"
    );
    // A fit with no nuisance parameter still writes the tables, with no rows.
    let (_, rows) = csv(tmp.path(), "nuisance_covariance.csv");
    assert!(rows.is_empty());
    let (_, rows) = csv(tmp.path(), "tt_minus_ut1_offsets.csv");
    assert!(rows.is_empty());
}
