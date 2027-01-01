//! `empyrean propagate` reports the engine's typed warnings and writes them
//! beside the states (end-to-end).
//!
//! Runs the real `empyrean` binary on an Apophis-like orbit carrying a loose
//! covariance through the 2029 Earth encounter under Monte Carlo: some draws
//! impact before the end of the arc, so the row covariance is conditioned on
//! survival and the engine says so. The warning must reach stderr and
//! `warnings.json` with its kind, its orbit and its typed numbers, in every
//! output format, and a run with nothing to report writes
//! an empty list rather than leaving a stale file.
//!
//! A run under `--uncertainty-method auto` also prints the engine's decision
//! and writes `auto.json`: the gate, the close-approach windows, and why each
//! delivered row carries its rung. Any other method writes the same file with
//! empty lists, so a reused directory never keeps an earlier decision.
//!
//! Needs the registered data (`EMPYREAN_DATA_DIR`) and a `libempyrean`
//! matching this source tree. A missing one fails the test.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use empyrean::{CoordinateState, Epoch, Frame, Orbit, OrbitBatch, Origin};

fn data_dir() -> PathBuf {
    let dir = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR")
            .expect("EMPYREAN_DATA_DIR must name the registered data"),
    );
    assert!(
        dir.join("de440.bsp").exists(),
        "no de440.bsp in {}",
        dir.display()
    );
    dir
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

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "empyrean_cli_propagation_warnings_{}_{}",
        std::process::id(),
        tag
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir tmp");
    dir
}

/// 99942 Apophis, heliocentric ecliptic Cartesian at MJD 61000 TDB, with a
/// covariance loose enough that draws impact the Earth at the 2029
/// encounter.
fn write_orbit(dir: &Path, pos_var: f64, vel_var: f64) -> PathBuf {
    let mut cov = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        cov[i][i] = pos_var;
        cov[i + 3][i + 3] = vel_var;
    }
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(61000.0),
        [
            -0.078_526_491_490_690_46,
            -0.819_748_051_902_064_6,
            0.041_893_951_532_339_09,
            0.019_875_102_496_888_46,
            0.001_322_088_445_361_402,
            0.000_399_496_044_422_352_2,
        ],
        Frame::EclipticJ2000,
        Origin::SUN,
    )
    .with_covariance(cov);
    let orbit = Orbit::new(state)
        .with_orbit_id("cli-apophis")
        .with_object_id("cli-apophis");
    let batch = OrbitBatch::new(
        vec![orbit],
        vec!["cli-apophis".to_string()],
        vec![Some("cli-apophis".to_string())],
    )
    .expect("batch");
    let path = dir.join("orbits.json");
    empyrean::write_orbits_json(&path, &batch).expect("write orbits json");
    path
}

fn propagate(input: &Path, out: &Path, format: &str, method: &str) -> Output {
    run_cli(&[
        "--data-dir",
        &data_dir().display().to_string(),
        "propagate",
        "--input",
        &input.display().to_string(),
        "--epoch",
        "62400.0",
        "--scale",
        "tdb",
        "--uncertainty-method",
        method,
        "--out-dir",
        &out.display().to_string(),
        "--format",
        format,
    ])
}

#[test]
fn a_warning_reaches_stderr_and_the_warnings_file() {
    for format in ["json", "csv", "parquet"] {
        let dir = tmp_dir(&format!("warn_{format}"));
        let input = write_orbit(&dir, 1.0e-10, 1.0e-16);
        let out = dir.join("out");
        let result = propagate(&input, &out, format, "monte-carlo");
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            result.status.success(),
            "propagate failed ({format})\nstderr:\n{stderr}"
        );
        let file = out.join("warnings.json");
        assert!(
            file.exists(),
            "warnings.json written for {format}\n{stderr}"
        );
        let body = std::fs::read_to_string(&file).expect("read warnings.json");
        assert!(
            body.contains("\"kind\": \"monte_carlo_conditioned_on_survival\""),
            "{format}: the typed kind is in the file\n{body}"
        );
        assert!(
            body.contains("\"orbit_id\": \"cli-apophis\""),
            "{format}: the orbit is named\n{body}"
        );
        assert!(
            body.contains("\"message\": \""),
            "{format}: the engine's message is kept\n{body}"
        );
        assert!(
            stderr.contains("[monte_carlo_conditioned_on_survival] cli-apophis:"),
            "{format}: the warning is printed on stderr\n{stderr}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn a_run_with_nothing_to_report_writes_an_empty_list_over_a_stale_file() {
    for format in ["parquet", "csv", "json"] {
        let dir = tmp_dir(&format!("clean_{format}"));
        let input = write_orbit(&dir, 1.0e-18, 1.0e-24);
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(out.join("warnings.json"), "[{\"kind\": \"stale\"}]").unwrap();
        let result = propagate(&input, &out, format, "first-order");
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            result.status.success(),
            "propagate failed ({format})\nstderr:\n{stderr}"
        );
        let body = std::fs::read_to_string(out.join("warnings.json")).expect("read warnings.json");
        assert_eq!(
            body.trim(),
            "[\n]",
            "{format}: an empty list, not the stale file: {body}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// `--uncertainty-method auto` through the 2029 flyby: the decision is on
/// stderr and in `auto.json`, with the window, the climb and the row's base.
#[test]
fn auto_prints_its_decision_and_writes_auto_json() {
    let dir = tmp_dir("auto_loose");
    let input = write_orbit(&dir, 1.0e-10, 1.0e-16);
    let out = dir.join("out");
    let result = propagate(&input, &out, "json", "auto");
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        result.status.success(),
        "propagate failed\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("Auto, cli-apophis: gate opened"),
        "the decision is printed\n{stderr}"
    );
    assert!(stderr.contains("rows climbed to Monte Carlo"), "{stderr}");
    let body = std::fs::read_to_string(out.join("auto.json")).expect("auto.json written");
    for needle in [
        "\"orbit_id\": \"cli-apophis\"",
        "\"gate_opened\": true",
        "\"pass2\": \"windowed\"",
        "\"n_rows_condemned\": 1",
        "\"mc_converged\": true",
        "\"body\": \"Earth\"",
        "\"kappa_source\": \"ip_weighted\"",
        "\"base\": \"outside_every_window\"",
        "\"climb\": \"rows_past_possible_destruction\"",
        "\"climb_body\": \"Earth\"",
        "\"climb_destruction_probability\":",
        "\"climb_destruction_probability_upper\":",
        "\"row_index\": 0",
    ] {
        assert!(body.contains(needle), "auto.json lacks {needle}\n{body}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A method other than `auto` writes empty lists over a stale decision.
#[test]
fn a_run_without_auto_writes_an_empty_decision_over_a_stale_one() {
    let dir = tmp_dir("auto_stale");
    let input = write_orbit(&dir, 1.0e-18, 1.0e-24);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("auto.json"), "{\"decisions\": [{\"stale\": 1}]}").unwrap();
    let result = propagate(&input, &out, "json", "first-order");
    assert!(result.status.success());
    let body = std::fs::read_to_string(out.join("auto.json")).unwrap();
    assert!(
        body.contains("\"decisions\": []")
            && body.contains("\"windows\": []")
            && body.contains("\"row_bases\": []")
            && !body.contains("stale"),
        "{body}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
